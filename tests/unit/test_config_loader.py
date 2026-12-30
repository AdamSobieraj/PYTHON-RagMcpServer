"""Unit tests for the pure profiled config loader (no I/O beyond tmp files, no env)."""

import json
from pathlib import Path

import pytest

from rag_mcp_server.config_loader import (
    ConfigError,
    ProfiledConfig,
    apply_typed_overrides,
    deep_merge,
    env_overrides_to_dict,
    load_config,
    resolve_profile,
)

DEFAULT_CONFIG = {
    "app": {"name": "RAG MCP Server", "env": "default"},
    "vector_db": {"collection_name": "iso20022_remote_70b", "dimension": 768},
    "retrieval": {"strategy": "dense", "default_top_k": 10, "hybrid_prefetch_limit": 50},
    "metrics": {"storage": "file", "file_path": "rag_metrics.jsonl"},
    "s3": {"bucket": None, "region": "eu-north-1", "input_path": "business"},
}


def _write_config_dir(
    tmp_path: Path,
    *,
    default: dict[str, object] = DEFAULT_CONFIG,
    profiles: dict[str, dict[str, object]] | None = None,
) -> Path:
    (tmp_path / "default.json").write_text(json.dumps(default), encoding="utf-8")
    for name, data in (profiles or {}).items():
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    return tmp_path


class TestResolveProfile:
    def test_explicit_wins(self) -> None:
        assert resolve_profile("dev", "staging") == "dev"

    def test_env_profile_used_when_no_explicit(self) -> None:
        assert resolve_profile(None, "staging") == "staging"

    def test_default_fallback(self) -> None:
        assert resolve_profile(None, None) == "default"

    def test_blank_values_ignored(self) -> None:
        assert resolve_profile("  ", "dev") == "dev"


class TestDeepMerge:
    def test_override_wins_and_base_preserved(self) -> None:
        base = {"a": {"x": 1, "y": 2}, "b": 3}
        override = {"a": {"y": 99}, "c": 4}
        assert deep_merge(base, override) == {"a": {"x": 1, "y": 99}, "b": 3, "c": 4}

    def test_inputs_not_mutated(self) -> None:
        base: dict[str, object] = {"a": {"x": 1}}
        override: dict[str, object] = {"a": {"y": 2}}
        deep_merge(base, override)
        assert base == {"a": {"x": 1}}
        assert override == {"a": {"y": 2}}

    def test_scalar_replaces_dict(self) -> None:
        assert deep_merge({"a": {"x": 1}}, {"a": 5}) == {"a": 5}


class TestEnvOverridesToDict:
    def test_maps_nested_keys_lowercase(self) -> None:
        env = {
            "APP__METRICS__STORAGE": "postgres",
            "APP__RETRIEVAL__DEFAULT_TOP_K": "25",
            "UNRELATED": "1",
        }
        assert env_overrides_to_dict(env) == {
            "metrics": {"storage": "postgres"},
            "retrieval": {"default_top_k": "25"},
        }

    def test_malformed_entries_are_skipped(self) -> None:
        env = {
            "APP__ONLYONE": "x",  # no section/key pair
            "APP__": "y",  # empty after prefix
            "APP___": "z",  # empty section
        }
        assert env_overrides_to_dict(env) == {}


class TestApplyTypedOverrides:
    def test_coerces_int(self) -> None:
        base: dict[str, object] = {"retrieval": {"default_top_k": 10}}
        assert apply_typed_overrides(base, {"retrieval": {"default_top_k": "25"}}) == {
            "retrieval": {"default_top_k": 25}
        }

    def test_coerces_float_and_bool(self) -> None:
        base: dict[str, object] = {"a": 1.5, "b": True}
        assert apply_typed_overrides(base, {"a": "2.5", "b": "off"}) == {"a": 2.5, "b": False}

    def test_coerces_bool_true_case_insensitive(self) -> None:
        base: dict[str, object] = {"b": False}
        assert apply_typed_overrides(base, {"b": "true"}) == {"b": True}
        assert apply_typed_overrides(base, {"b": " ON "}) == {"b": True}

    def test_bad_bool_raises(self) -> None:
        with pytest.raises(ConfigError, match="boolean"):
            apply_typed_overrides({"b": True}, {"b": "maybe"})

    def test_bad_float_raises(self) -> None:
        with pytest.raises(ConfigError, match="float"):
            apply_typed_overrides({"a": 1.5}, {"a": "not-a-number"})

    def test_bad_int_raises(self) -> None:
        with pytest.raises(ConfigError):
            apply_typed_overrides({"a": 1}, {"a": "not-a-number"})

    def test_new_key_passes_through(self) -> None:
        assert apply_typed_overrides({}, {"a": "x"}) == {"a": "x"}


class TestLoadConfig:
    def test_default_profile_loads(self, tmp_path: Path) -> None:
        config = load_config(_write_config_dir(tmp_path))
        assert config.profile == "default"
        assert config.get("app.name") == "RAG MCP Server"
        assert config.get_int("retrieval.default_top_k", 0) == 10

    def test_profile_deep_merged_over_default(self, tmp_path: Path) -> None:
        _write_config_dir(
            tmp_path,
            profiles={"dev": {"vector_db": {"collection_name": "iso20022_business"}}},
        )
        config = load_config(tmp_path, profile="dev")
        assert config.profile == "dev"
        assert config.get("vector_db.collection_name") == "iso20022_business"
        # untouched keys survive the merge
        assert config.get("vector_db.dimension") == 768

    def test_missing_profile_falls_back_to_base(self, tmp_path: Path) -> None:
        config = load_config(_write_config_dir(tmp_path), profile="does-not-exist")
        assert config.profile == "does-not-exist"
        assert config.get("vector_db.collection_name") == "iso20022_remote_70b"

    def test_missing_default_json_fails_fast(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="default.json"):
            load_config(tmp_path)

    def test_invalid_json_fails_fast(self, tmp_path: Path) -> None:
        _write_config_dir(tmp_path)
        (tmp_path / "default.json").write_text("{not json", encoding="utf-8")
        with pytest.raises(ConfigError, match="Invalid JSON"):
            load_config(tmp_path)

    def test_non_object_json_fails_fast(self, tmp_path: Path) -> None:
        (tmp_path / "default.json").write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ConfigError, match="JSON object"):
            load_config(tmp_path)

    def test_schema_violation_fails_fast(self, tmp_path: Path) -> None:
        bad = json.loads(json.dumps(DEFAULT_CONFIG))
        bad["app"] = {"name": 123}  # name must be str
        _write_config_dir(tmp_path, default=bad)
        with pytest.raises(ConfigError, match="Invalid profiled configuration"):
            load_config(tmp_path)

    def test_unknown_key_fails_fast(self, tmp_path: Path) -> None:
        bad = json.loads(json.dumps(DEFAULT_CONFIG))
        bad["totally_unknown"] = {}
        _write_config_dir(tmp_path, default=bad)
        with pytest.raises(ConfigError, match="Invalid profiled configuration"):
            load_config(tmp_path)

    def test_env_overrides_applied_with_typing(self, tmp_path: Path) -> None:
        config = load_config(
            _write_config_dir(tmp_path),
            env_overrides={
                "APP__METRICS__STORAGE": "postgres",
                "APP__RETRIEVAL__DEFAULT_TOP_K": "25",
            },
        )
        assert config.get("metrics.storage") == "postgres"
        assert config.get_int("retrieval.default_top_k", 0) == 25

    def test_env_override_bad_value_fails_fast(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError):
            load_config(
                _write_config_dir(tmp_path),
                env_overrides={"APP__RETRIEVAL__DEFAULT_TOP_K": "lots"},
            )

    def test_runtime_config_has_highest_precedence(self, tmp_path: Path) -> None:
        config_dir = _write_config_dir(
            tmp_path,
            profiles={"dev": {"metrics": {"storage": "postgres"}}},
        )
        runtime = tmp_path / "runtime.json"
        runtime.write_text(json.dumps({"metrics": {"file_path": "mounted.jsonl"}}), encoding="utf-8")
        config = load_config(
            config_dir,
            profile="dev",
            env_overrides={"APP__METRICS__STORAGE": "file"},
            runtime_config_path=runtime,
        )
        assert config.get("metrics.file_path") == "mounted.jsonl"
        assert config.source_paths[-1] == runtime

    def test_runtime_config_missing_is_ignored(self, tmp_path: Path) -> None:
        config = load_config(
            _write_config_dir(tmp_path),
            runtime_config_path=tmp_path / "not-mounted.json",
        )
        assert config.get("metrics.file_path") == "rag_metrics.jsonl"

    def test_source_paths_recorded(self, tmp_path: Path) -> None:
        config_dir = _write_config_dir(tmp_path, profiles={"dev": {}})
        config = load_config(config_dir, profile="dev")
        assert config.source_paths[0].name == "default.json"
        assert config.source_paths[1].name == "dev.json"


class TestProfiledConfigAccess:
    def _config(self) -> ProfiledConfig:
        return ProfiledConfig(
            data={
                "s": "text",
                "i": 7,
                "f": 1.5,
                "b": True,
                "nested": {"v": "x"},
            },
            profile="test",
            source_paths=[],
        )

    def test_get_with_default_on_missing_path(self) -> None:
        assert self._config().get("missing", "fallback") == "fallback"
        assert self._config().get("missing.deep.path", 0) == 0

    def test_get_str(self) -> None:
        assert self._config().get_str("s", "") == "text"
        assert self._config().get_str("i", "fallback") == "fallback"  # wrong type

    def test_get_int_rejects_bool(self) -> None:
        assert self._config().get_int("i", 0) == 7
        assert self._config().get_int("b", -1) == -1  # bool is not an int here

    def test_get_float(self) -> None:
        assert self._config().get_float("f", 0.0) == 1.5
        assert self._config().get_float("i", -1.0) == 7  # int is a valid float
        assert self._config().get_float("b", -1.0) == -1.0  # bool is not

    def test_get_bool(self) -> None:
        assert self._config().get_bool("b", False) is True
        assert self._config().get_bool("s", True) is True  # wrong type -> default

    def test_as_dict_is_a_copy(self) -> None:
        config = self._config()
        snapshot = config.as_dict()
        nested = snapshot["nested"]
        assert isinstance(nested, dict)
        nested["v"] = "tampered"
        assert config.get("nested.v") == "x"

    def test_repr_shows_profile(self) -> None:
        assert "test" in repr(self._config())
