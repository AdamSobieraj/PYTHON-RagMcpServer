"""Profiled application configuration loader (pure logic).

Mechanics (CLAUDE.md "Configuration"):

- Profiles: ``config/default.json`` (holds **every** key) +
  ``config/<profile>.json`` (only the differing keys, deep-merged).
- Precedence (low -> high):
    default < profile < env overrides (``APP__SECTION__KEY``)
    < mounted runtime config (JSON file, e.g. a Kubernetes ConfigMap mount).
- The loader is pure logic: it only reads files. It never touches
  ``os.environ`` itself -- the caller (see ``config.py``) resolves the
  profile name and collects the override variables and injects them here.
- Failures degrade, never crash silently:
    * missing profile file       -> warning + base config only
    * missing default.json       -> ConfigError (fail fast)
    * invalid JSON / schema      -> ConfigError (fail fast, clear message)

Access is via dot notation with typed getters:
    config.get("retrieval.strategy")
    config.get_int("retrieval.default_top_k", 10)
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path

import structlog
from pydantic import ValidationError

from rag_mcp_server.schemas.config import ProfiledConfigSchema

logger = structlog.get_logger()

DEFAULT_PROFILE = "default"
DEFAULT_FILENAME = "default.json"
ENV_OVERRIDE_PREFIX = "APP__"
SECTION_SEPARATOR = "__"

_TRUTHY = ("1", "true", "yes", "on", "t", "y")
_FALSY = ("0", "false", "no", "off", "f", "n")


class ConfigError(ValueError):
    """Raised when the configuration is invalid (fail fast, never degrade silently)."""


def deep_merge(base: dict[str, object], override: Mapping[str, object]) -> dict[str, object]:
    """Return a new dict with ``override`` deep-merged over ``base`` (inputs untouched)."""
    merged: dict[str, object] = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(value, Mapping) and isinstance(current, dict):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def resolve_profile(explicit: str | None, env_profile: str | None) -> str:
    """Profile precedence: explicit argument > APP_PROFILE (env) > 'default'."""
    for candidate in (explicit, env_profile):
        if candidate and candidate.strip():
            return candidate.strip()
    return DEFAULT_PROFILE


def _coerce_override(current: object, raw: object) -> object:
    """Coerce a string override to the type of the base value it replaces."""
    if isinstance(raw, str) and not isinstance(current, str):
        if isinstance(current, bool):
            lowered = raw.strip().lower()
            if lowered in _TRUTHY:
                return True
            if lowered in _FALSY:
                return False
            raise ConfigError(f"Cannot interpret {raw!r} as a boolean override")
        if isinstance(current, int):
            try:
                return int(raw)
            except ValueError as exc:
                raise ConfigError(f"Cannot interpret {raw!r} as an integer override") from exc
        if isinstance(current, float):
            try:
                return float(raw)
            except ValueError as exc:
                raise ConfigError(f"Cannot interpret {raw!r} as a float override") from exc
    return raw


def apply_typed_overrides(base: dict[str, object], overrides: Mapping[str, object]) -> dict[str, object]:
    """Merge ``overrides`` into ``base``, coercing leaves to the base keys' types."""
    merged: dict[str, object] = dict(base)
    for key, value in overrides.items():
        current = merged.get(key)
        if isinstance(value, Mapping) and isinstance(current, dict):
            merged[key] = apply_typed_overrides(current, value)
        else:
            merged[key] = _coerce_override(current, value)
    return merged


def env_overrides_to_dict(env: Mapping[str, str]) -> dict[str, object]:
    """Map ``APP__SECTION__KEY`` variables to a nested dict (lowercased keys)."""
    overrides: dict[str, object] = {}
    for name, value in env.items():
        if not name.startswith(ENV_OVERRIDE_PREFIX):
            continue
        parts = name[len(ENV_OVERRIDE_PREFIX) :].lower().split(SECTION_SEPARATOR)
        if len(parts) < 2 or not all(parts):
            logger.warning("Ignoring malformed configuration override variable", name=name)
            continue
        target = overrides
        for part in parts[:-1]:
            child = target.get(part)
            if not isinstance(child, dict):
                child = {}
                target[part] = child
            target = child
        target[parts[-1]] = value
    return overrides


def _load_json_object(path: Path) -> dict[str, object]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in config file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Config file {path} must contain a JSON object at the top level")
    return raw


class ProfiledConfig:
    """Validated, merged configuration with dot-notation access."""

    def __init__(self, *, data: dict[str, object], profile: str, source_paths: list[Path]) -> None:
        self._data = data
        self.profile = profile
        self.source_paths = source_paths

    def get(self, key: str, default: object = None) -> object:
        """Get a value by dot path, e.g. ``get("retrieval.strategy")``."""
        node: object = self._data
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def get_str(self, key: str, default: str) -> str:
        value = self.get(key)
        return value if isinstance(value, str) else default

    def get_int(self, key: str, default: int) -> int:
        value = self.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) else default

    def get_float(self, key: str, default: float) -> float:
        value = self.get(key)
        if isinstance(value, bool):
            return default
        return value if isinstance(value, (int, float)) else default

    def get_bool(self, key: str, default: bool) -> bool:
        value = self.get(key)
        return value if isinstance(value, bool) else default

    def as_dict(self) -> dict[str, object]:
        """Deep copy of the merged configuration dict."""
        return copy.deepcopy(self._data)

    def __repr__(self) -> str:
        sources = ", ".join(str(path) for path in self.source_paths)
        return f"ProfiledConfig(profile={self.profile!r}, sources=[{sources}])"


def load_config(
    config_dir: str | Path,
    *,
    profile: str | None = None,
    env_profile: str | None = None,
    env_overrides: Mapping[str, str] | None = None,
    runtime_config_path: str | Path | None = None,
) -> ProfiledConfig:
    """Load and validate the merged configuration for a profile.

    Raises:
        ConfigError: if default.json is missing/invalid, any config file is
            malformed, or the merged result violates the config schema.
    """
    root = Path(config_dir)
    resolved = resolve_profile(profile, env_profile)

    default_file = root / DEFAULT_FILENAME
    if not default_file.is_file():
        raise ConfigError(f"Base config file not found: {default_file} (config/default.json is required)")
    merged = _load_json_object(default_file)
    sources = [default_file]

    if resolved != DEFAULT_PROFILE:
        profile_file = root / f"{resolved}.json"
        if profile_file.is_file():
            merged = deep_merge(merged, _load_json_object(profile_file))
            sources.append(profile_file)
        else:
            logger.warning("Profile file not found -- falling back to base config only", profile_file=str(profile_file))

    if env_overrides:
        overrides = env_overrides_to_dict(env_overrides)
        if overrides:
            merged = apply_typed_overrides(merged, overrides)

    if runtime_config_path is not None:
        runtime_file = Path(runtime_config_path)
        if runtime_file.is_file():
            merged = deep_merge(merged, _load_json_object(runtime_file))
            sources.append(runtime_file)

    try:
        validated = ProfiledConfigSchema.model_validate(merged)
    except ValidationError as exc:
        raise ConfigError(f"Invalid profiled configuration (profile={resolved!r}):\n{exc}") from exc

    return ProfiledConfig(data=validated.model_dump(), profile=resolved, source_paths=sources)
