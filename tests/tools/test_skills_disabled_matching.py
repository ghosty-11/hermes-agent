"""Parity tests for skill disable matching across skills_list, skill_view, and build_skills_system_prompt."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

import tools.skills_tool as skills_tool_module
from agent import prompt_builder
from agent.skill_utils import TIER_LOCAL
from tools.skills_tool import _is_skill_disabled, find_all_skills, skill_view, skills_list


def _write_skill(skills_root: Path, rel_dir: str, frontmatter_name: str, description: str = "Test skill") -> Path:
    skill_dir = skills_root / rel_dir
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        f"---\nname: {frontmatter_name}\ndescription: {description}\n---\n\n# {frontmatter_name}\n\nBody text.\n",
        encoding="utf-8",
    )
    return skill_md


def _configure_hermes_home(tmp_path: Path, monkeypatch, disabled: list[str] | str, platform_disabled: dict | None = None):
    from hermes_yaml import safe_dump

    hermes_home = tmp_path / "hermes"
    skills_dir = hermes_home / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)
    skills_cfg: dict = {"disabled": disabled}
    if platform_disabled is not None:
        skills_cfg["platform_disabled"] = platform_disabled
    config = {"skills": skills_cfg}
    (hermes_home / "config.yaml").write_text(safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_PLATFORM", raising=False)
    monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    skills_tool_module._SKILLS_CACHE.clear()
    prompt_builder._SKILLS_PROMPT_CACHE.clear()
    return hermes_home, skills_dir, config


class TestDisabledMatchingParity:
    @pytest.mark.parametrize(
        "rel_dir,frontmatter_name,disabled_entry,lookup_name",
        [
            ("alias-dir", "real-frontmatter", "real-frontmatter", "real-frontmatter"),
            ("alias-dir", "real-frontmatter", "real-frontmatter", "alias-dir"),
            ("alias-dir", "real-frontmatter", "alias-dir", "real-frontmatter"),
            ("alias-dir", "real-frontmatter", "alias-dir", "alias-dir"),
            ("cat/nested-dir", "nested-frontmatter", "nested-dir", "nested-frontmatter"),
            ("cat/nested-dir", "nested-frontmatter", "nested-dir", "nested-dir"),
            ("cat/nested-dir", "nested-frontmatter", "nested-dir", "cat/nested-dir"),
            ("cat/nested-dir", "nested-frontmatter", "nested-frontmatter", "nested-dir"),
            ("cat/nested-dir", "nested-frontmatter", "nested-frontmatter", "nested-frontmatter"),
        ],
    )
    def test_disable_by_dir_or_frontmatter_matches_all_three_paths(
        self, tmp_path, monkeypatch, rel_dir, frontmatter_name, disabled_entry, lookup_name
    ):
        _hermes_home, skills_dir, config = _configure_hermes_home(tmp_path, monkeypatch, [disabled_entry])
        _write_skill(skills_dir, rel_dir, frontmatter_name, "Disjoint dir and frontmatter names")
        _write_skill(skills_dir, "keep-me", "keep-me", "Should stay enabled")

        with (
            patch("tools.skills_tool.SKILLS_DIR", skills_dir),
            patch("tools.skills_tool.skill_search_dirs", return_value=([(TIER_LOCAL, skills_dir)], skills_dir)),
            patch("agent.skill_utils.get_skills_dir", return_value=skills_dir),
            patch("agent.skill_utils.get_skill_search_roots", return_value=[(TIER_LOCAL, skills_dir)]),
            patch("hermes_cli.config.load_config", side_effect=lambda: config),
        ):
            skills_tool_module._SKILLS_CACHE.clear()
            listed = json.loads(skills_list())
            listed_names = {s["name"] for s in listed["skills"]}
            found_names = {s["name"] for s in find_all_skills()}
            viewed = json.loads(skill_view(lookup_name))
            prompt = prompt_builder.build_skills_system_prompt(skills_dir_override=skills_dir)

        assert frontmatter_name not in listed_names
        assert frontmatter_name not in found_names
        assert "keep-me" in listed_names
        assert viewed["success"] is False
        assert "disabled" in viewed["error"].lower()
        assert frontmatter_name not in prompt
        assert Path(rel_dir).name not in prompt
        assert "keep-me" in prompt

    @pytest.mark.parametrize(
        "disabled_entry,lookup_name",
        [
            ("ALIAS-DIR", "real-frontmatter"),
            ("Alias-Dir", "alias-dir"),
            ("REAL-FRONTMATTER", "real-frontmatter"),
            ("Real-Frontmatter", "alias-dir"),
        ],
    )
    def test_case_normalized_disabled_matching_in_skills_tool(
        self, tmp_path, monkeypatch, disabled_entry, lookup_name
    ):
        _hermes_home, skills_dir, config = _configure_hermes_home(tmp_path, monkeypatch, [disabled_entry])
        _write_skill(skills_dir, "cat/alias-dir", "real-frontmatter", "Case variance test")
        _write_skill(skills_dir, "keep-me", "keep-me", "Should stay enabled")

        with (
            patch("tools.skills_tool.SKILLS_DIR", skills_dir),
            patch("tools.skills_tool.skill_search_dirs", return_value=([(TIER_LOCAL, skills_dir)], skills_dir)),
            patch("hermes_cli.config.load_config", side_effect=lambda: config),
        ):
            skills_tool_module._SKILLS_CACHE.clear()
            listed = json.loads(skills_list())
            listed_names = {s["name"] for s in listed["skills"]}
            viewed = json.loads(skill_view(lookup_name))

        assert "real-frontmatter" not in listed_names
        assert "keep-me" in listed_names
        assert viewed["success"] is False
        assert "disabled" in viewed["error"].lower()

    def test_is_skill_disabled_normalizes_case_and_json_string_lists(self, tmp_path, monkeypatch):
        _hermes_home, _skills_dir, config = _configure_hermes_home(
            tmp_path,
            monkeypatch,
            '["Alpha-Skill"]',
            platform_disabled={"discord": '["Beta-Skill"]'},
        )
        with patch("hermes_cli.config.load_config", side_effect=lambda: config):
            assert _is_skill_disabled("alpha-skill") is True
            assert _is_skill_disabled("ALPHA-SKILL") is True
            assert _is_skill_disabled("beta-skill", platform="discord") is True
            assert _is_skill_disabled("beta-skill", platform="cli") is False
            assert _is_skill_disabled("other-skill", "alpha-skill") is True
            assert _is_skill_disabled("alpha") is False

    @pytest.mark.parametrize("disabled_entry", ["legacy-stem", "legacy-frontmatter", "LEGACY-STEM"])
    def test_flat_legacy_skill_disabled_by_stem_or_frontmatter(self, tmp_path, monkeypatch, disabled_entry):
        _hermes_home, skills_dir, config = _configure_hermes_home(tmp_path, monkeypatch, [disabled_entry])
        flat_md = skills_dir / "legacy-stem.md"
        flat_md.write_text(
            "---\nname: legacy-frontmatter\ndescription: Flat skill\n---\n\nBody.\n",
            encoding="utf-8",
        )
        with (
            patch("tools.skills_tool.SKILLS_DIR", skills_dir),
            patch("tools.skills_tool.skill_search_dirs", return_value=([(TIER_LOCAL, skills_dir)], skills_dir)),
            patch("hermes_cli.config.load_config", side_effect=lambda: config),
        ):
            viewed = json.loads(skill_view("legacy-stem"))
        assert viewed["success"] is False
        assert "disabled" in viewed["error"].lower()

    @pytest.mark.parametrize("disabled_entry", ["nameless-flat", "NAMELESS-FLAT"])
    def test_nameless_flat_legacy_skill_uses_stem_not_parent_dir(self, tmp_path, monkeypatch, disabled_entry):
        _hermes_home, skills_dir, config = _configure_hermes_home(tmp_path, monkeypatch, [disabled_entry])
        flat_md = skills_dir / "nameless-flat.md"
        flat_md.write_text(
            "---\ndescription: Flat skill with no frontmatter name\n---\n\nBody.\n",
            encoding="utf-8",
        )
        with (
            patch("tools.skills_tool.SKILLS_DIR", skills_dir),
            patch("tools.skills_tool.skill_search_dirs", return_value=([(TIER_LOCAL, skills_dir)], skills_dir)),
            patch("hermes_cli.config.load_config", side_effect=lambda: config),
        ):
            viewed = json.loads(skill_view("nameless-flat"))
        assert viewed["success"] is False
        assert "nameless-flat" in viewed["error"].lower()
        assert "skills" not in viewed["error"].lower().split("is disabled")[0]

    def test_platform_disabled_blocks_listing_and_viewing_only_on_matching_platform(self, tmp_path, monkeypatch):
        _hermes_home, skills_dir, config = _configure_hermes_home(
            tmp_path,
            monkeypatch,
            [],
            platform_disabled={"discord": ["ALIAS-DIR"]},
        )
        _write_skill(skills_dir, "cat/alias-dir", "real-frontmatter", "Platform-scoped skill")
        with (
            patch("tools.skills_tool.SKILLS_DIR", skills_dir),
            patch("tools.skills_tool.skill_search_dirs", return_value=([(TIER_LOCAL, skills_dir)], skills_dir)),
            patch("hermes_cli.config.load_config", side_effect=lambda: config),
        ):
            monkeypatch.setenv("HERMES_PLATFORM", "discord")
            skills_tool_module._SKILLS_CACHE.clear()
            discord_list = json.loads(skills_list())
            discord_view = json.loads(skill_view("real-frontmatter"))

            monkeypatch.setenv("HERMES_PLATFORM", "cli")
            skills_tool_module._SKILLS_CACHE.clear()
            cli_list = json.loads(skills_list())
            cli_view = json.loads(skill_view("real-frontmatter"))

        assert "real-frontmatter" not in {s["name"] for s in discord_list["skills"]}
        assert discord_view["success"] is False
        assert "disabled" in discord_view["error"].lower()
        assert "real-frontmatter" in {s["name"] for s in cli_list["skills"]}
        assert cli_view["success"] is True
