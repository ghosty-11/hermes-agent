"""Clone/fresh-copy tests for hermes_cli.profiles.create_profile().

Split out of the former tests/hermes_cli/test_profiles.py module; the
profile lifecycle half lives in test_lifecycle.py and the shared
``profile_env`` fixture in conftest.py.
"""

import json
import os
import stat
import sys
import types

import hermes_yaml as yaml
import pytest

from hermes_cli import profiles
from hermes_cli.profiles import _clone_all_copytree_ignore, create_profile
from hermes_cli.config import DEFAULT_CONFIG


class TestCreateProfile:
    """Tests for create_profile()'s clone_config / clone_all / sync_imports halves."""

    def test_clone_config_copies_files(self, profile_env):
        tmp_path = profile_env
        default_home = tmp_path / ".hermes"
        # Create source config files in default profile
        (default_home / "config.yaml").write_text("model: test", encoding="utf-8")
        (default_home / ".env").write_text("KEY=val", encoding="utf-8")
        (default_home / "SOUL.md").write_text("Be helpful.", encoding="utf-8")

        profile_dir = create_profile("coder", clone_config=True, no_alias=True)

        cloned_config = yaml.safe_load((profile_dir / "config.yaml").read_text(encoding="utf-8-sig"))
        assert cloned_config["_config_version"] == DEFAULT_CONFIG["_config_version"]
        assert cloned_config["model"] == "test"
        assert (profile_dir / ".env").read_text(encoding="utf-8-sig").strip() == "KEY=val"
        assert (profile_dir / "SOUL.md").read_text(encoding="utf-8-sig") == "Be helpful."

    def test_clone_config_copies_skills_without_usage_provenance(self, profile_env):
        default_home = profile_env / ".hermes"
        skill_dir = default_home / "skills" / "source-authored"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("# Source skill\n")
        usage = default_home / "skills" / ".usage.json"
        usage.write_text(json.dumps({"source-authored": {"use_count": 41}}))

        profile_dir = create_profile("coder", clone_config=True, no_alias=True)

        assert (profile_dir / "skills" / "source-authored" / "SKILL.md").is_file()
        assert not (profile_dir / "skills" / ".usage.json").exists()

    def test_clone_all_copies_skills_without_usage_provenance(self, profile_env):
        default_home = profile_env / ".hermes"
        skill_dir = default_home / "skills" / "source-authored"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("# Source skill\n")
        (default_home / "skills" / ".usage.json").write_text(
            json.dumps({"source-authored": {"use_count": 41}})
        )
        (default_home / "skills" / ".usage.json.lock").write_text("")

        profile_dir = create_profile("coder", clone_all=True, no_alias=True)

        assert (profile_dir / "skills" / "source-authored" / "SKILL.md").is_file()
        assert not (profile_dir / "skills" / ".usage.json").exists()
        assert not (profile_dir / "skills" / ".usage.json.lock").exists()
    def test_clone_config_copies_only_the_active_memory_providers_config(self, profile_env):
        """#120115: --clone carried ``memory.provider: hindsight`` but not hindsight's own config,
        so the clone booted with memory silently unavailable. Only the ACTIVE provider's
        ``<provider>/`` dir / ``<provider>.json`` travels; another provider's leftovers stay behind."""
        tmp_path = profile_env
        default_home = tmp_path / ".hermes"
        (default_home / "config.yaml").write_text("memory:\n  provider: hindsight\n")
        (default_home / "hindsight").mkdir()
        payload = '{"mode": "local_embedded", "bank_id": "hermes", "apiKey": "hs-secret"}'
        (default_home / "hindsight" / "config.json").write_text(payload)
        (default_home / "mem0.json").write_text('{"agent_id": "hermes"}')

        profile_dir = create_profile("coder", clone_config=True, no_alias=True)

        cloned = profile_dir / "hindsight" / "config.json"
        assert cloned.read_text() == payload
        if os.name != "nt":
            assert stat.S_IMODE(cloned.stat().st_mode) == 0o600
        assert not (profile_dir / "mem0.json").exists()

    def test_clone_config_copies_source_plugins(self, profile_env):
        tmp_path = profile_env
        default_home = tmp_path / ".hermes"
        plugin_dir = default_home / "plugins" / "example-plugin"
        plugin_dir.mkdir(parents=True)
        (plugin_dir / "plugin.yaml").write_text("name: example-plugin\n")

        profile_dir = create_profile("coder", clone_config=True, no_alias=True)

        assert (
            profile_dir
            / "plugins"
            / "example-plugin"
            / "plugin.yaml"
        ).read_text() == "name: example-plugin\n"

    def test_clone_config_keeps_plugin_provenance_and_skips_install_staging(self, profile_env):
        """A catalog-installed memory provider keeps its install record in the clone, so the clone
        runs (and updates) the source's exact revision; an in-flight install staging dir stays behind."""
        plugins = profile_env / ".hermes" / "plugins"
        (plugins / "acme-memory").mkdir(parents=True)
        (plugins / "acme-memory" / "plugin.yaml").write_text("name: acme-memory\nkind: memory\n")
        (plugins / "acme-memory" / "__pycache__").mkdir()
        (plugins / ".install-abc123" / "plugin").mkdir(parents=True)
        record = '{"acme-memory": {"pinned": true, "revision": "%s", "source": "https://example.invalid/a.git"}}' % ("a" * 40)
        (plugins / ".install-metadata.json").write_text(record)
        (profile_env / ".hermes" / "config.yaml").write_text("memory:\n  provider: acme-memory\n")

        cloned = create_profile("coder", clone_config=True, no_alias=True) / "plugins"

        assert (cloned / ".install-metadata.json").read_text() == record
        assert (cloned / "acme-memory" / "plugin.yaml").is_file()
        assert not (cloned / "acme-memory" / "__pycache__").exists()
        assert not (cloned / ".install-abc123").exists()

    @pytest.mark.parametrize("provider", ["../outside", "a/b", "..", "hind sight"])
    def test_clone_config_ignores_unsafe_memory_provider_names(self, profile_env, provider):
        """A hand-edited ``memory.provider`` must never aim the copy outside the source profile."""
        tmp_path = profile_env
        default_home = tmp_path / ".hermes"
        (default_home / "config.yaml").write_text(f"memory:\n  provider: {provider!r}\n")
        (tmp_path / "outside").mkdir()
        (tmp_path / "outside" / "config.json").write_text("{}")
        (default_home / "a").mkdir()
        (default_home / "a" / "b").mkdir()
        (default_home / "a" / "b" / "config.json").write_text("{}")

        profile_dir = create_profile("coder", clone_config=True, no_alias=True)

        assert not (profile_dir / "a").exists()
        assert not (profile_dir.parent / "outside").exists()
        assert not (profile_dir / "hind sight").exists()

    def test_clone_sync_imports_carries_manifest_but_never_links_profiles(self, profile_env):
        """--sync-imports copies import-sync.json (a pointer at EXTERNAL agent trees) and nothing
        else changes: the clone still gets its own config/skills copies, never a live link."""
        default_home = profile_env / ".hermes"
        (default_home / "config.yaml").write_text("model: test", encoding="utf-8")
        manifest = {"version": 1, "agents": {"claude-code": {
            "source": str(profile_env / ".claude"), "digest": "d", "overwrite": False,
            "last_import": 1, "imported_skills": ["s1"]}}}
        (default_home / "import-sync.json").write_text(json.dumps(manifest), encoding="utf-8")

        plain = create_profile("plain", clone_config=True, no_alias=True)
        assert not (plain / "import-sync.json").exists()

        synced = create_profile("synced", clone_config=True, sync_imports=True, no_alias=True)
        assert json.loads((synced / "import-sync.json").read_text(encoding="utf-8")) == manifest
        # Editing the source afterwards does not reach the clone: still an independent island.
        (default_home / "config.yaml").write_text("model: changed", encoding="utf-8")
        assert yaml.safe_load((synced / "config.yaml").read_text(encoding="utf-8-sig"))["model"] == "test"

    @staticmethod
    def _home_with_linked_skill(profile_env):
        """Source home: ``skills/foo`` links into an ``external_dirs`` root, ``skills/local`` is physical."""
        default_home = profile_env / ".hermes"
        external = profile_env / "agents-skills"
        (external / "foo").mkdir(parents=True)
        (external / "foo" / "SKILL.md").write_text("# external foo\n", encoding="utf-8")
        (default_home / "skills" / "local").mkdir(parents=True)
        (default_home / "skills" / "local" / "SKILL.md").write_text("# local\n", encoding="utf-8")
        (default_home / "config.yaml").write_text(f"model: test\nskills:\n  external_dirs:\n    - {external}\n", encoding="utf-8")
        return default_home, external

    @pytest.mark.parametrize("clone_kwargs", [{"clone_config": True}, {"clone_all": True}])
    def test_clone_recreates_skill_junctions_and_skips_dangling_ones(self, profile_env, monkeypatch, clone_kwargs):
        """A junctioned skill stays a link (one candidate with its external original), a dangling
        junction is skipped without failing the clone. The reparse-point predicate and CreateJunction
        are Windows-only; simulate both so the copy/re-create contract runs on every host."""
        default_home, external = self._home_with_linked_skill(profile_env)
        # copytree sees plain directories (what a junction looks like to os.stat on Windows).
        (default_home / "skills" / "foo").mkdir()
        (default_home / "skills" / "foo" / "SKILL.md").write_text("# a physical copy would come from here\n", encoding="utf-8")
        (default_home / "skills" / "gone").mkdir()
        targets = {str(default_home / "skills" / "foo"): str(external / "foo"),
                   str(default_home / "skills" / "gone"): str(profile_env / "nowhere")}
        monkeypatch.setattr(profiles, "_junction_target", lambda path: targets.get(path), raising=False)

        def _create_junction(target, dst):
            if not os.path.isdir(target):
                raise OSError("target missing")  # what _winapi.CreateJunction does for a dangling junction
            os.symlink(target, dst, target_is_directory=True)
        monkeypatch.setitem(sys.modules, "_winapi", types.SimpleNamespace(CreateJunction=_create_junction))

        clone = create_profile("clone", no_alias=True, **clone_kwargs)
        foo = clone / "skills" / "foo"
        assert foo.is_symlink() and foo.resolve() == (external / "foo").resolve()
        assert (foo / "SKILL.md").read_text(encoding="utf-8-sig") == "# external foo\n"
        assert (clone / "skills" / "local" / "SKILL.md").is_file()
        assert not (clone / "skills" / "gone").exists()
        from tools.skills_tool import _collect_skill_candidates
        assert len(_collect_skill_candidates("foo", None, [clone / "skills", external])) == 1

    @pytest.mark.platforms("windows")
    def test_clone_keeps_real_ntfs_junction(self, profile_env):
        import _winapi
        default_home, external = self._home_with_linked_skill(profile_env)
        _winapi.CreateJunction(str(external / "foo"), str(default_home / "skills" / "foo"))

        clone = create_profile("clone", clone_config=True, no_alias=True)
        foo = clone / "skills" / "foo"
        assert os.lstat(foo).st_reparse_tag == profiles.stat.IO_REPARSE_TAG_MOUNT_POINT
        assert foo.resolve() == (external / "foo").resolve()
        from tools.skills_tool import _collect_skill_candidates
        assert len(_collect_skill_candidates("foo", None, [clone / "skills", external])) == 1

    def test_sync_imports_requires_a_clone_source(self, profile_env):
        with pytest.raises(ValueError, match="--sync-imports requires"):
            create_profile("lonely", sync_imports=True, no_alias=True)

    def test_clone_all_does_not_copy_cron_jobs(self, profile_env):
        # Cron jobs are scheduled work bound to the source profile + origin channel; a clone
        # that inherits jobs.json fires every job twice (two gateways, same job ids).
        default_home = profile_env / ".hermes"
        (default_home / "config.yaml").write_text("model: test", encoding="utf-8")
        (default_home / "cron").mkdir()
        (default_home / "cron" / "jobs.json").write_text(json.dumps({"jobs": [{"id": "abc123def456"}]}), encoding="utf-8")
        (default_home / "cron" / "output").mkdir()

        profile_dir = create_profile("coder", clone_all=True, no_alias=True)

        assert (profile_dir / "cron").is_dir()
        assert not any((profile_dir / "cron").iterdir())
        assert yaml.safe_load((profile_dir / "config.yaml").read_text(encoding="utf-8-sig"))["model"] == "test"

    def test_clone_all_does_not_carry_the_sources_backend_migration(self, profile_env):
        """The migration record and its backups name the source home's files and units: a clone that
        inherited them would restore or roll back the source from the clone."""
        default_home = profile_env / ".hermes"
        (default_home / "config.yaml").write_text("model: test", encoding="utf-8")
        (default_home / "backend_migration.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
        (default_home / "backend_migration").mkdir()
        (default_home / "backend_migration" / "env.bak").write_text("KEY=value\n", encoding="utf-8")

        profile_dir = create_profile("coder", clone_all=True, no_alias=True)

        assert not (profile_dir / "backend_migration.json").exists()
        assert not (profile_dir / "backend_migration").exists()
        assert (profile_dir / "config.yaml").exists()

    def test_clone_all_does_not_inherit_the_source_screen_or_browser_process_artifacts(self, profile_env):
        """A clone keeps browser data, never the source's screen or Chromium runtime files."""
        default_home = profile_env / ".hermes"
        (default_home / "config.yaml").write_text("model: test", encoding="utf-8")
        bd = default_home / "bot-desktop"
        browser_profile = bd / "browser-profile"
        (browser_profile / "Default").mkdir(parents=True)
        (browser_profile / "Default" / "Cookies").write_text("jar", encoding="utf-8")
        (bd / "launcher.pid").write_text("4242 1.5", encoding="utf-8")
        (bd / "env").write_text("DISPLAY=:21\nXAUTHORITY=/x\n", encoding="utf-8")
        (bd / "lease.json").write_text(json.dumps({"holder": "human", "viewer_id": "v", "epoch": 3}), encoding="utf-8")
        process_markers = ("DevToolsActivePort", "SingletonLock", "SingletonCookie", "SingletonSocket")
        for process_marker in process_markers:
            (browser_profile / process_marker).write_text("source-process", encoding="utf-8")

        profile_dir = create_profile("coder", clone_all=True, no_alias=True)
        cloned_browser = profile_dir / "bot-desktop" / "browser-profile"

        for runtime_file in ("launcher.pid", "env", "lease.json"):
            assert not (profile_dir / "bot-desktop" / runtime_file).exists(), runtime_file
        for process_marker in process_markers:
            assert not (cloned_browser / process_marker).exists(), process_marker
        assert (cloned_browser / "Default" / "Cookies").read_text(encoding="utf-8-sig") == "jar"

    @pytest.mark.platforms("linux")
    def test_clone_all_does_not_attach_to_the_source_profiles_live_browser(self, profile_env):
        """Copied Chromium markers must not route the clone through the source profile's CDP port."""
        import http.server
        import threading
        from tools.browser_launcher import running_instance

        default_home = profile_env / ".hermes"
        (default_home / "config.yaml").write_text("model: test", encoding="utf-8")
        browser_profile = default_home / "bot-desktop" / "browser-profile"
        browser_profile.mkdir(parents=True)

        class _Version(http.server.BaseHTTPRequestHandler):  # a live DevTools /json/version answer
            def do_GET(self):
                body = b'{"webSocketDebuggerUrl": "ws://127.0.0.1/devtools/browser/source"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Version)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            port = server.server_address[1]
            (browser_profile / "DevToolsActivePort").write_text(f"{port}\n/devtools/browser/source\n", encoding="utf-8")
            (browser_profile / "SingletonLock").symlink_to(f"host-{os.getpid()}")
            assert running_instance(str(browser_profile))[0] == port

            profile_dir = create_profile("coder", clone_all=True, no_alias=True)
            cloned_browser = profile_dir / "bot-desktop" / "browser-profile"

            assert running_instance(str(cloned_browser)) is None
            assert running_instance(str(browser_profile))[0] == port
        finally:
            server.shutdown()
            server.server_close()

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="special files need a POSIX filesystem")
    def test_clone_all_skips_special_files(self, profile_env):
        # A live source profile holds special files copytree cannot copy (e.g. a suffixless
        # browser control socket); one of them must not abort the whole clone.
        default_home = profile_env / ".hermes"
        (default_home / "config.yaml").write_text("model: test", encoding="utf-8")
        browser_dir = default_home / "home" / ".agent-browser"
        browser_dir.mkdir(parents=True)
        (browser_dir / "state.json").write_text("{}", encoding="utf-8")
        os.mkfifo(browser_dir / "control")

        profile_dir = create_profile("coder", clone_all=True, no_alias=True)

        assert (profile_dir / "home" / ".agent-browser" / "state.json").is_file()
        assert not (profile_dir / "home" / ".agent-browser" / "control").exists()

    def test_clone_from_named_profile(self, profile_env):
        """Clone config from a named (non-default) profile."""
        # Create source profile with config
        source_dir = create_profile("source", no_alias=True)
        (source_dir / "config.yaml").write_text("model: cloned", encoding="utf-8")
        (source_dir / ".env").write_text("SECRET=yes", encoding="utf-8")

        target_dir = create_profile(
            "target", clone_from="source", clone_config=True, no_alias=True,
        )
        cloned_config = yaml.safe_load((target_dir / "config.yaml").read_text(encoding="utf-8-sig"))
        assert cloned_config["_config_version"] == DEFAULT_CONFIG["_config_version"]
        assert cloned_config["model"] == "cloned"
        assert (target_dir / ".env").read_text(encoding="utf-8-sig").strip() == "SECRET=yes"

# ===================================================================
# TestCloneAllExcludesRuntimeTrees
# ===================================================================

class TestCloneAllExcludesRuntimeTrees:
    """``--clone-all`` from the default profile must not copy the machine-scoped
    runtime trees the local-models flow puts under ``~/.hermes``: ``models/``
    (GGUF weights, tens of GB), ``runtimes/`` (llama.cpp binaries) and ``node/``
    (managed Node). ``backup.py`` already excludes exactly these; the clone-all
    ignore list had not followed.
    """

    RUNTIME_TREES = ("models", "runtimes", "node")

    def _seed(self, home):
        (home / "models").mkdir(); (home / "models" / "big.gguf").write_bytes(b"\0" * 64)
        (home / "runtimes" / "llamacpp" / "bin").mkdir(parents=True)
        (home / "runtimes" / "llamacpp" / "bin" / "llama-server").write_text("bin", encoding="utf-8")
        (home / "node" / "bin").mkdir(parents=True)
        (home / "node" / "bin" / "node").write_text("bin", encoding="utf-8")
        (home / "skills" / "greet").mkdir(parents=True)
        (home / "skills" / "greet" / "SKILL.md").write_text("# greet\n", encoding="utf-8")
        (home / "config.yaml").write_text("model: test\n", encoding="utf-8")

    def test_ignore_drops_runtime_trees_only_at_the_default_root(self, profile_env):
        default_home = profile_env / ".hermes"
        self._seed(default_home)
        # a skill that happens to carry a nested models/ dir is user data
        (default_home / "skills" / "greet" / "models").mkdir()
        ignore = _clone_all_copytree_ignore(default_home)

        at_root = ignore(str(default_home), ["models", "runtimes", "node", "skills", "config.yaml"])
        nested = ignore(str(default_home / "skills" / "greet"), ["models", "SKILL.md"])

        assert set(at_root) == set(self.RUNTIME_TREES)
        assert not nested

        # Gated on the default profile: a named profile that really has a
        # models/ dir of its own must not have it dropped when used as source.
        source = create_profile("source", no_alias=True)
        for tree in self.RUNTIME_TREES:
            (source / tree).mkdir()
        assert not _clone_all_copytree_ignore(source)(str(source), [*self.RUNTIME_TREES, "SOUL.md"])


    def test_clone_all_from_default_skips_runtime_trees_but_keeps_the_rest(self, profile_env):
        default_home = profile_env / ".hermes"
        self._seed(default_home)

        clone = create_profile("clone", clone_all=True, no_alias=True)

        for name in self.RUNTIME_TREES:
            assert not (clone / name).exists(), name
        assert (clone / "skills" / "greet" / "SKILL.md").is_file()
        assert (clone / "config.yaml").is_file()
