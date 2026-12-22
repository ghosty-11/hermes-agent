"""Focused unit tests for agent.redaction.pii, code_output, and multi-pass marker safety."""

import logging

import pytest

from agent.redact import (
    RedactingFormatter,
    _redact_python_repr_fields,
    _should_redact_assignment,
    redact_code_output,
    redact_credential_shapes,
    redact_sensitive_text,
)
from agent.redact_structured import redact_structured
from agent.redaction.pii import PII_KINDS, redact_pii

_PII_CASES = [
    ("iban", "iban=RO49AAAA1B31007593840000", "RO49AAAA1B31007593840000"),
    ("ro_cui", "CUI RO12345678", "RO12345678"),
    ("ro_regcom", "reg=ROONRC.J2024012345401", "ROONRC.J2024012345401"),
    ("ro_cnp", "cnp=1900101400012", "1900101400012"),
    ("phone", "tel=+40 722 123 456", "+40 722 123 456"),
    ("phone", "tel=0722 123 456", "0722 123 456"),
    ("email", "email=alice@example.invalid", "alice@example.invalid"),
    ("ro_address", "addr=Str. Aviatorilor nr. 12", "Str. Aviatorilor nr. 12"),
    ("ro_address", "Bucuresti, cod postal 010011", "010011"),
    ("ro_entity", "vendor=Acme Tech S.R.L.", "Acme Tech S.R.L."),
]


def test_pii_kinds_complete():
    assert set(PII_KINDS) == {
        "iban",
        "ro_cui",
        "ro_regcom",
        "ro_cnp",
        "phone",
        "email",
        "ro_address",
        "ro_entity",
    }


@pytest.mark.parametrize(("kind", "payload", "needle"), _PII_CASES)
def test_redact_pii_and_sensitive_text_scrub_all_eight_classes(kind, payload, needle):
    out = redact_pii(payload)
    assert needle not in out
    assert f"[REDACTED:{kind}:len=" in out
    assert redact_pii(out) == out

    via_sensitive = redact_sensitive_text(payload, force=True)
    assert needle not in via_sensitive
    assert f"[REDACTED:{kind}:len=" in via_sensitive


def test_redact_credential_shapes_stays_scoped_to_credentials():
    # Pure PII must NOT trigger credential-only classifiers (outbound_files, secret_sources).
    for payload in (
        "email=alice@example.invalid",
        "vendor=Acme Tech S.R.L.",
        "iban=RO49AAAA1B31007593840000",
        "cnp=1900101400012",
    ):
        assert redact_credential_shapes(payload, force=True) == payload


@pytest.mark.parametrize("text", ["tel=+40 722 123 456", "tel=0722 123 456", "call +4915123456789"])
def test_keep_phone_numbers_preserves_all_phone_formats(text):
    assert redact_pii(text, keep_phone_numbers=True) == text
    assert redact_sensitive_text(text, force=True, keep_phone_numbers=True) == text


@pytest.mark.parametrize(
    "text",
    [
        "git clone git@github.com:org/repo.git",
        "asset logo@retina.png",
        "font inter@400.woff2",
        "unit user@1000.service and backup@daily.timer",
        "Check CUI and CIF fields",
        "batch RO20261220 ready",
        "Use Str. helper",
        "ts=1766218936000",
        "created_at=1900101400012",
        "invalid_cnp=1900230400010",
        "delta=+10.20.30.41",
        "date=+2026-12-20",
        "val=+12345.6789",
        "bad=+1)234(5678",
        "https://git@github.com/user/repo.git",
    ],
)
def test_redact_pii_false_positive_guards(text):
    assert redact_pii(text) == text


def test_url_path_emails_and_bare_slash_comments_are_scrubbed():
    url = "https://example.com/users/alice@example.invalid/profile"
    out = redact_sensitive_text(url)
    assert "alice@example.invalid" not in out
    assert "[REDACTED:email:len=21]" in out

    comment = "//note:alice@example.invalid"
    out_c = redact_sensitive_text(comment)
    assert "alice@example.invalid" not in out_c
    assert "[REDACTED:email:len=21]" in out_c


def test_redact_code_output_midline_masks_secrets_and_preserves_code():
    secret = "synthetic_client_secret_value_0123"
    assert secret not in redact_code_output(
        f"[stderr] WARNING retry failed for secret_assignment: CLIENT_SECRET={secret}\n", force=True
    )

    # Escaped quotes, JSON-escaped quotes, literal braced password, opaque *_TOKEN.
    assert "cd1234567890" not in redact_code_output('msg="CLIENT_SECRET=ab\\"cd1234567890"\n', force=True)
    assert "cd1234567890" not in redact_code_output(
        '{"msg": "CLIENT_SECRET=\\"ab\\\\\\"cd1234567890\\""}\n', force=True
    )
    assert "P@ssw0rd!12345" not in redact_code_output("log: DB_PASSWORD={P@ssw0rd!12345}\n", force=True)
    assert "Zq8vN3pL6xR2tY9wB4m" not in redact_code_output(
        "warn: SERVICE_TOKEN=Zq8vN3pL6xR2tY9wB4m\n", force=True
    )

    for preserved in (
        "MAX_TOKENS = 100\n",
        "    API_KEY = 'fixture-value'\n",
        "print(f'API_KEY={key}')\n",
        "assert API_KEY==expected\n",
        "call(API_KEY=get_api_key())\n",
        "sql = 'WHERE AUTH_TOKEN=%s'\n",
        "GIT_COMMIT=0123456789abcdef0123456789abcdef01234567\n",
        "PATH=/usr/local/bin:/usr/bin\n",
        "MAX_TOKENS=100\n",
        "status: MAX_TOKENS=100\n",
    ):
        assert redact_code_output(preserved, force=True) == preserved


def test_multipass_redaction_preserves_length_markers():
    marker = "[REDACTED:email:len=17]"
    assert not _should_redact_assignment("email_secret", marker, check_keyword=True)
    assert _redact_python_repr_fields(f"{{'client_secret': '{marker}'}}") == f"{{'client_secret': '{marker}'}}"
    assert redact_structured({"client_secret": marker}) == {"client_secret": marker}

    fmt = RedactingFormatter("%(message)s")
    rec = logging.LogRecord("test", logging.ERROR, __file__, 1, "email=%s", ("user@example.test",), None)
    formatted = fmt.format(rec)
    assert "user@example.test" not in formatted
    assert marker in formatted
    assert "[REDAC..." not in formatted

    # A pre-existing marker under a credential-named key survives RedactingFormatter's 2 passes.
    rec_pre = logging.LogRecord("test", logging.ERROR, __file__, 1, "secret=%s", (marker,), None)
    assert fmt.format(rec_pre) == f"secret={marker}"


def test_dsn_passwords_with_bang_do_not_leak_in_outbound_or_debug_scrubbers():
    from agent.moa_loop import _redact_reference_text
    from hermes_cli.debug_redaction import redact_debug_support_text
    from plugins.platforms.a2a.security import redact_outbound

    samples = (
        ("postgres://admin:Hunter2Secret99!a@db.example.com:5432/app", "Hunter2Secret99"),
        ("https://admin:MyS3cret!Pw@api.example.com/v1", "MyS3cret"),
    )
    for text, secret in samples:
        for fn in (redact_outbound, redact_debug_support_text, _redact_reference_text):
            out = fn(text)
            assert secret not in out, f"{fn.__name__} leaked {secret!r}: {out!r}"


def test_code_output_escaped_quote_redos_is_linear_and_edge_secrets_mask():
    import time

    hostile = 'x CLIENT_SECRET=\\"' + ("\\\\" * 500) + "!\n"
    t0 = time.monotonic()
    redact_code_output(hostile, force=True)
    assert (time.monotonic() - t0) < 0.25

    multi = redact_code_output('FOO=bar CLIENT_SECRET="first second secret"\n', force=True)
    assert "first" not in multi and "second" not in multi and "secret" not in multi

    paren = redact_code_output("WARN: DB_PASSWORD=Summer2026(prod)\n", force=True)
    assert "Summer2026" not in paren

    kwarg_call = "call(API_KEY=get_api_key())\n"
    assert redact_code_output(kwarg_call, force=True) == kwarg_call


def test_compact_html_and_json_url_adjacent_emails_do_not_leak():
    from agent.redact import redact_for_egress

    html = '<a href="https://example.com">contact:alice@example.com</a>'
    js = '{"site":"https://example.com","to":"mailto:alice@example.com"}'
    for sample in (html, js):
        out = redact_for_egress(sample, urls=True)
        assert "alice@example.com" not in out


def test_stream_consumer_holds_partial_email_until_tld():
    from gateway.stream_consumer_redact import _token_may_be_secret

    assert _token_may_be_secret("Contact ", "alice@example.") is True
    assert _token_may_be_secret("Hello ", "world") is False

