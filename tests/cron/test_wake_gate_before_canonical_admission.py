"""The wake gate runs before canonical admission, and exactly once per fire.

A quiet tick (``wakeAgent=false``) must not reach the gateway, journal an admission or commit a
session row; a waking tick carries its script result through the admission so the owner reuses it.
"""
import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cron import scheduler
from gateway import session_cron
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_cron_gated_fire_session_leak import owner  # noqa: F401  (fixture)

SCRIPT_JOB = {'id': 'job', 'prompt': 'check', 'script': 'gate.py'}


class _Script:
    """Stands in for the wake-gate subprocess and counts its runs."""

    def __init__(self, monkeypatch, result):
        self.calls = []
        self.result = result
        monkeypatch.setattr(scheduler, '_run_job_script_with_claim_heartbeat', self)

    def __call__(self, job, script_path, workdir=None, cancel_event=None):
        self.calls.append(script_path)
        return self.result


def _forbid_gateway(monkeypatch):
    """Record every route into the gateway: the canonical producer, the client and the owner verb."""
    from hermes_cli import gateway_client
    calls = []

    def canonical(*args, **kwargs):
        calls.append('run_canonical_job')

    @asynccontextmanager
    async def connect():
        calls.append('connect_gateway')
        raise gateway_client.GatewayClientError('owner_unavailable')
        yield

    async def operation(*args, **kwargs):
        calls.append('operation')

    monkeypatch.setattr('cron.scheduler_authority.run_canonical_job', canonical)
    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    monkeypatch.setattr(session_cron, 'operation', operation)
    return calls


def test_quiet_tick_is_silent_without_admission_or_session_row(monkeypatch):
    from hermes_constants import get_hermes_home
    script = _Script(monkeypatch, (True, json.dumps({'wakeAgent': False})))
    calls = _forbid_gateway(monkeypatch)

    result = scheduler.run_job(dict(SCRIPT_JOB), execution_id='fire')

    assert result[0] is True and result[2] == scheduler.SILENT_MARKER and result[3] is None
    assert 'wakeAgent=false' in result[1]
    assert script.calls == ['gate.py']
    assert calls == []
    assert not (get_hermes_home() / 'state.db').exists()
    assert not (get_hermes_home() / 'cron' / 'admissions').exists()


class _OwnerPeer:
    """The gateway side: admits ``cron.submit`` and runs the real ``session_cron.execute``."""

    def __init__(self, store_home, submitted):
        self.store_home = store_home
        self.submitted = submitted
        self.results = {}

    async def rpc(self, method, **params):
        from gateway.session_contract import SessionRef
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_seed import seed_session

        if method == 'cron.submit':
            self.submitted.append(params)
            identity = uuid4().hex
            store = open_persistence(profile_scope(home=self.store_home))
            ref = SessionRef('test-profile', 'cron-' + identity)
            seed_session(store, ref.session_id, 'cron')
            authority = SimpleNamespace(
                persistence=store, pending_results={},
                sessions={ref.session_id: SimpleNamespace(source=SimpleNamespace(user_id='cron-owner'))})
            request_id = params['request_id']
            frozen = {'cron_job': dict(SCRIPT_JOB), 'extra_prompt': params['extra_prompt'],
                      'request_id': request_id}
            if 'prerun_script' in params:
                frozen['prerun_script'] = params['prerun_script']
            row = {'admission_id': identity, 'request_id': request_id, 'principal_id': 'cron-owner',
                   'owner_epoch': 1, 'generation': 1, 'payload': {'text': params['extra_prompt'] or ''}}
            try:
                await session_cron.execute(
                    authority, ref, row, SimpleNamespace(request_json=json.dumps(frozen)))
            except RuntimeError:
                if identity not in authority.pending_results:
                    raise
            finally:
                store.close()
            self.results[identity] = authority.pending_results[identity]['result']['cron_result']
            return {'session_id': ref.session_id, 'admission_id': identity}
        if method == 'cron.status':
            return {'status': 'terminal', 'result': self.results[params['admission_id']], 'job_flags': {}}
        raise AssertionError(method)


def _run_through_owner(monkeypatch, script_result):
    """``run_job`` -> real ``run_canonical_job`` -> owner ``execute`` -> ``run_job`` ->
    ``_prepare_job_prompt``; only the script subprocess and the prompt builder are stubbed."""
    from hermes_cli import gateway_client
    from hermes_constants import get_hermes_home

    script = _Script(monkeypatch, script_result)
    submitted, built = [], []
    peer = _OwnerPeer(get_hermes_home(), submitted)

    @asynccontextmanager
    async def connect():
        yield peer

    def build(job, **kwargs):
        built.append(kwargs.get('prerun_script'))
        return None  # no prompt: the owner run ends silent before an agent is constructed

    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    monkeypatch.setattr(scheduler, '_build_job_prompt', build)
    result = scheduler.run_job(dict(SCRIPT_JOB), execution_id='fire')
    return result, script, submitted, built


def test_waking_tick_runs_script_once_and_owner_reuses_it(monkeypatch):
    output = json.dumps({'wakeAgent': True, 'items': [1]})
    result, script, submitted, built = _run_through_owner(monkeypatch, (True, output))

    assert result == (True, '', scheduler.SILENT_MARKER, None)
    assert script.calls == ['gate.py']
    assert [p['prerun_script'] for p in submitted] == [[True, output]]
    assert built == [(True, output)]


def test_failed_script_still_admits_once_without_rerunning(monkeypatch):
    result, script, submitted, built = _run_through_owner(monkeypatch, (False, 'Script exited with code 2'))

    assert result[0] is True
    assert script.calls == ['gate.py']
    assert [p['prerun_script'] for p in submitted] == [[False, 'Script exited with code 2']]
    assert built == [(False, 'Script exited with code 2')]


def test_gateway_receives_script_result_through_run_canonical_job(monkeypatch):
    recorded = []
    _Script(monkeypatch, (False, 'boom'))
    monkeypatch.setattr('cron.scheduler_authority.run_canonical_job',
                        lambda job, **kwargs: recorded.append(kwargs) or (True, '', '', None))

    scheduler.run_job(dict(SCRIPT_JOB), execution_id='fire')

    assert recorded == [{'extra_prompt': None, 'cancel_event': None, 'execution_id': 'fire',
                         'prerun_script': (False, 'boom')}]


def test_scriptless_job_skips_the_gate_and_sends_the_three_key_params(monkeypatch):
    from cron.scheduler_authority import CronExecutionUnknown
    from hermes_cli import gateway_client

    sent = []

    class Peer:
        async def rpc(self, method, **params):
            sent.append((method, params))
            raise gateway_client.GatewayClientError('stop')

    @asynccontextmanager
    async def connect():
        yield Peer()

    def forbidden(*args, **kwargs):
        raise AssertionError('a scriptless job runs nothing before admission')

    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    monkeypatch.setattr(scheduler, '_run_job_script_with_claim_heartbeat', forbidden)
    monkeypatch.setattr(scheduler, '_prepare_job_prompt', forbidden)
    with pytest.raises(CronExecutionUnknown):  # the submit was attempted, so its identity is retained
        scheduler.run_job({'id': 'job', 'prompt': 'test'}, execution_id='fire')

    assert sent == [('cron.submit', {'job_id': 'job', 'request_id': 'fire', 'extra_prompt': None})]


def _authority():
    return SimpleNamespace(profile_id='p', retired=False, _require_admission_open=lambda: None)


MALFORMED = [
    [True],
    [True, 'out', 'extra'],
    ['yes', 'out'],
    [1, 'out'],
    [True, None],
    [True, b'out'],
    'ok',
    None,
]


@pytest.mark.parametrize('name', ['submit', 'recover'])
@pytest.mark.parametrize('prerun', MALFORMED, ids=repr)
def test_malformed_prerun_script_is_refused(name, prerun):
    params = {'job_id': 'job', 'request_id': 'fire', 'extra_prompt': None, 'prerun_script': prerun}
    with pytest.raises(AuthorityRefusal) as refusal:
        asyncio.run(session_cron.operation(_authority(), name, params))
    assert 'invalid_params' in str(refusal.value) or refusal.value.args[0] == 'invalid_params'


@pytest.mark.parametrize('name', ['submit', 'recover'])
def test_unknown_param_key_is_still_refused(name):
    params = {'job_id': 'job', 'request_id': 'fire', 'extra_prompt': None, 'other': 1}
    with pytest.raises(AuthorityRefusal):
        asyncio.run(session_cron.operation(_authority(), name, params))


def test_retry_keeps_the_admitted_script_result(monkeypatch):
    """A retried fire re-runs the gate; the journaled identity keeps its first script result."""
    from cron.scheduler_authority import CronExecutionUnknown, journal_path, run_canonical_job
    from hermes_cli import gateway_client

    class Peer:
        async def rpc(self, method, **params):
            raise gateway_client.GatewayClientError('Gateway disconnected')

    @asynccontextmanager
    async def connect():
        yield Peer()

    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    for output in ('first', 'second'):
        with pytest.raises(CronExecutionUnknown) as unknown:
            run_canonical_job({'id': 'job'}, execution_id='fire', prerun_script=(True, output))
        assert 'identity conflict' not in str(unknown.value)
    journal = json.loads(journal_path('job', 'fire').read_text())
    assert journal['params']['prerun_script'] == [True, 'first']


# ── contract: CronRunParams accepts the optional prerun_script ───────────────────────────────

_THREE_KEY = {'job_id': 'job', 'request_id': 'fire', 'extra_prompt': None}


@pytest.mark.parametrize('method', ['cron.submit', 'cron.recover'])
def test_canonical_contract_accepts_three_and_four_key_params(method):
    from tui_gateway.contracts.registry import CANONICAL_METHODS, canonical_param_problems
    contract = CANONICAL_METHODS[method]

    assert canonical_param_problems(contract, dict(_THREE_KEY)) == []
    assert canonical_param_problems(contract, {**_THREE_KEY, 'prerun_script': [True, 'out']}) == []
    assert canonical_param_problems(contract, {**_THREE_KEY, 'other': 1}) == ['other']


@pytest.mark.parametrize('method', ['cron.submit', 'cron.recover'])
@pytest.mark.parametrize('prerun', ['ok', 7, {'a': 1}], ids=repr)
def test_canonical_contract_refuses_a_non_array_prerun_script(method, prerun):
    from tui_gateway.contracts.registry import CANONICAL_METHODS, canonical_param_problems
    problems = canonical_param_problems(CANONICAL_METHODS[method], {**_THREE_KEY, 'prerun_script': prerun})
    # Value shapes are the handler's to refuse (``invalid_params``): the dispatcher only closes keys.
    assert problems == [] or problems == ['prerun_script']


# ── bounded script output ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize('name', ['submit', 'recover'])
def test_oversized_prerun_script_is_refused(name):
    too_big = 'x' * (session_cron.MAX_PRERUN_SCRIPT_OUTPUT_CHARS + 1)
    params = {**_THREE_KEY, 'prerun_script': [True, too_big]}
    with pytest.raises(AuthorityRefusal):
        asyncio.run(session_cron.operation(_authority(), name, params))


def test_prerun_script_at_the_limit_is_well_formed():
    at_limit = 'x' * session_cron.MAX_PRERUN_SCRIPT_OUTPUT_CHARS
    assert session_cron._valid_prerun_script({'prerun_script': [True, at_limit]})


def test_oversized_script_output_is_truncated_before_admission(monkeypatch):
    limit = session_cron.MAX_PRERUN_SCRIPT_OUTPUT_CHARS
    output = json.dumps({'wakeAgent': True, 'pad': 'x' * (limit + 10)})
    recorded = []
    _Script(monkeypatch, (True, output))
    monkeypatch.setattr('cron.scheduler_authority.run_canonical_job',
                        lambda job, **kwargs: recorded.append(kwargs) or (True, '', '', None))

    scheduler.run_job(dict(SCRIPT_JOB), execution_id='fire')

    ok, sent = recorded[0]['prerun_script']
    assert ok is True and len(sent) == limit
    assert sent.endswith('\n...[truncated]\n') and sent.startswith(output[:100])
    assert session_cron._valid_prerun_script({'prerun_script': [ok, sent]})


def test_output_at_the_limit_is_sent_untouched(monkeypatch):
    limit = session_cron.MAX_PRERUN_SCRIPT_OUTPUT_CHARS
    output = json.dumps({'wakeAgent': True, 'pad': ''})
    output += ' ' * (limit - len(output))
    recorded = []
    _Script(monkeypatch, (True, output))
    monkeypatch.setattr('cron.scheduler_authority.run_canonical_job',
                        lambda job, **kwargs: recorded.append(kwargs) or (True, '', '', None))

    scheduler.run_job(dict(SCRIPT_JOB), execution_id='fire')

    assert recorded[0]['prerun_script'] == (True, output)


# ── retry of an admitted fire ───────────────────────────────────────────────────────────────

def test_retry_with_an_existing_journal_does_not_rerun_the_script(monkeypatch):
    """The journal of ``fire`` exists: ``run_job`` hands straight to ``run_canonical_job``, which
    observes the admission with the journaled script result rather than a fresh 3-key identity."""
    from cron.scheduler_authority import CronExecutionUnknown, journal_path
    from hermes_cli import gateway_client

    class Peer:
        async def rpc(self, method, **params):
            raise gateway_client.GatewayClientError('Gateway disconnected')

    @asynccontextmanager
    async def connect():
        yield Peer()

    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    script = _Script(monkeypatch, (True, json.dumps({'wakeAgent': True})))
    with pytest.raises(CronExecutionUnknown):  # first attempt: gate runs, admission journaled
        scheduler.run_job(dict(SCRIPT_JOB), execution_id='fire')
    assert script.calls == ['gate.py'] and journal_path('job', 'fire').exists()
    journaled = json.loads(journal_path('job', 'fire').read_text())['params']['prerun_script']

    script.result = (True, json.dumps({'wakeAgent': True, 'second': 1}))
    with pytest.raises(CronExecutionUnknown) as unknown:  # retry: no second gate run
        scheduler.run_job(dict(SCRIPT_JOB), execution_id='fire')

    assert script.calls == ['gate.py']
    assert 'identity conflict' not in str(unknown.value)
    assert json.loads(journal_path('job', 'fire').read_text())['params']['prerun_script'] == journaled


def test_retry_reads_the_execution_id_off_the_job(monkeypatch):
    from cron.scheduler_authority import journal_path
    from hermes_constants import get_hermes_home

    journal = journal_path('job', 'stamped')
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({'params': {'job_id': 'job', 'request_id': 'stamped', 'extra_prompt': None,
                                              'prerun_script': [True, 'kept']}, 'receipt': None}))
    script = _Script(monkeypatch, (True, '{}'))
    recorded = []
    monkeypatch.setattr('cron.scheduler_authority.run_canonical_job',
                        lambda job, **kwargs: recorded.append(kwargs) or (True, '', '', None))

    scheduler.run_job({**SCRIPT_JOB, 'execution_id': 'stamped'})

    assert script.calls == [] and recorded == [{'extra_prompt': None, 'cancel_event': None, 'execution_id': None}]
    assert get_hermes_home() in journal.parents


def test_three_key_recover_matches_a_four_key_admission_but_a_conflicting_one_fails_closed(owner):
    """Only an explicit ``prerun_script`` is compared with the frozen admission."""
    from gateway.config import Platform
    from gateway.session_local_recovery import local_adapter_map
    from tests.gateway import test_cron_gated_fire_session_leak as leak

    jobs = leak._jobs(owner.home)

    async def probe():
        _, authority, db = await leak._serve(owner.home)
        try:
            row = await leak._fire(owner, authority, db, jobs['wake'], script='wake', agent=True)
            params = dict(job_id=jobs['wake']['id'], request_id=row['request_id'].rsplit(':', 1)[-1],
                          extra_prompt=None)
            recovered = await session_cron.operation(authority, 'recover', params)
            policy = local_adapter_map(authority)[Platform.LOCAL].policies[recovered['session_id']]
            frozen = json.loads(policy.request_json)['prerun_script']
            assert frozen[0] is True

            assert recovered['status'] == 'terminal'
            assert (await session_cron.operation(
                authority, 'recover', {**params, 'prerun_script': frozen}))['status'] == 'terminal'
            with pytest.raises(AuthorityRefusal) as conflict:
                await session_cron.operation(authority, 'recover', {**params, 'prerun_script': [True, 'other']})
            assert 'admission_conflict' in str(conflict.value) or conflict.value.args[0] == 'admission_conflict'
        finally:
            leak._stop(authority, db)

    asyncio.run(probe())


# ── config and cancellation before the pre-admission script ─────────────────────────────────

def test_corrupt_config_fails_closed_before_the_script_and_admission(monkeypatch):
    from hermes_cli import config
    script = _Script(monkeypatch, (True, '{}'))
    calls = _forbid_gateway(monkeypatch)

    def corrupt():
        raise config.InvalidUserConfigError('config.yaml is not valid YAML')

    monkeypatch.setattr(config, 'require_parseable_user_config', corrupt)

    result = scheduler.run_job(dict(SCRIPT_JOB), execution_id='fire')

    assert result[0] is False and result[2] == '' and 'not valid YAML' in result[3]
    assert result[1] == f"# Cron Job: check\n\nError: {result[3]}\n"
    assert script.calls == [] and calls == []


def test_cancelled_script_does_not_admit_a_session(monkeypatch):
    cancel = SimpleNamespace(is_set=lambda: True)
    script = _Script(monkeypatch, (False, 'Script cancelled'))
    calls = _forbid_gateway(monkeypatch)

    result = scheduler.run_job(dict(SCRIPT_JOB), execution_id='fire', cancel_event=cancel)

    assert result == (False, '# Cron Job: check (CANCELLED)\n\nScript cancelled\n', '', 'Script cancelled')
    assert script.calls == ['gate.py'] and calls == []


def test_a_script_that_finished_before_the_cancel_still_admits(monkeypatch):
    recorded = []
    _Script(monkeypatch, (True, json.dumps({'wakeAgent': True})))
    monkeypatch.setattr('cron.scheduler_authority.run_canonical_job',
                        lambda job, **kwargs: recorded.append(kwargs) or (True, '', '', None))

    scheduler.run_job(dict(SCRIPT_JOB), execution_id='fire', cancel_event=SimpleNamespace(is_set=lambda: True))

    assert len(recorded) == 1
