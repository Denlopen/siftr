"""Load and validate config/default.yaml (or a user override)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from siftr.atomic import atomic_write_text

# siftr/config.py -> siftr/ (package dir) -> repo root -> config/default.yaml
_PACKAGED_DEFAULT = Path(__file__).resolve().parent.parent / "config" / "default.yaml"
_USER_CONFIG = Path("~/.config/siftr/config.yaml").expanduser()

_VALID_BACKENDS = {"rules", "ollama"}


class ConfigError(Exception):
    """Raised when a config file is missing a required key or has an invalid value."""


_DEFAULT_TIMEOUT_SECONDS = 30
_DEFAULT_MAX_CONCURRENCY = 2


@dataclass
class Config:
    watch_dirs: list[Path]
    ignore_patterns: list[str]
    taxonomy: dict[str, str]
    custom_rules: list[tuple[str, str]]
    confidence_threshold: float
    classifier_backend: str
    classifier_model: str
    classifier_timeout_seconds: float
    classifier_vision_model: str | None
    classifier_max_concurrency: int
    classifier_suggest_filenames_text: bool
    classifier_suggest_filenames_vision: bool
    classifier_flag_handwriting: bool


def load_config(path: Path | None = None) -> Config:
    if path is None:
        # A user override at ~/.config/siftr/config.yaml always wins; the
        # packaged default.yaml only applies if they've never customized it.
        path = _USER_CONFIG if _USER_CONFIG.exists() else _PACKAGED_DEFAULT

    if not path.exists():
        raise ConfigError(f"no config file found at {path}")

    return _parse(load_raw(path), source=path)


def load_raw(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_raw(path: Path, raw: dict) -> None:
    """Atomic write (see siftr/atomic.py) so a crash mid-write can never
    leave a half-written config on disk, plus a timestamped backup of
    whatever was there before - the same by-hand safety net this project
    has been using all night, just automatic now."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _write_backup(path)
        _prune_backups(path)

    # sort_keys=False preserves category/section order instead of
    # alphabetizing them; a huge width keeps each long hint string on one
    # line instead of PyYAML folding it across several.
    atomic_write_text(
        path,
        yaml.safe_dump(raw, default_flow_style=False, sort_keys=False, allow_unicode=True, width=1_000_000),
    )


# Enough to walk back a bad editing session, few enough that the config
# directory doesn't silently accumulate one file per edit forever.
_BACKUPS_TO_KEEP = 10


def _write_backup(path: Path) -> None:
    # Second precision alone collides: the GUI's taxonomy and rules panels
    # can easily write twice within one second, and the second write would
    # then overwrite the backup of the first - losing exactly the state
    # someone would want back.
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    backup = path.with_name(f"{path.name}.bak-{stamp}")
    suffix = 1
    while backup.exists():
        backup = path.with_name(f"{path.name}.bak-{stamp}-{suffix}")
        suffix += 1
    shutil.copy2(path, backup)


def _prune_backups(path: Path) -> None:
    backups = sorted(path.parent.glob(f"{path.name}.bak-*"))
    for stale in backups[:-_BACKUPS_TO_KEEP]:
        try:
            stale.unlink()
        except OSError:
            continue  # someone else's to worry about - never fail a save over it


def _resolve_for_edit(path: Path | None) -> tuple[dict, Path]:
    """Load the raw config dict to mutate, and the path any edit should be
    saved to. An explicit path is used as-is (and must already exist - we
    won't invent a whole new config out of thin air). With no explicit
    path: edit the user's existing override if there is one, otherwise
    bootstrap one by copying the packaged default - editing config/default.
    yaml itself, which ships in the repo, would be a bug, not a feature."""
    if path is not None:
        if not path.exists():
            raise ConfigError(f"no config file found at {path}")
        return load_raw(path), path

    if _USER_CONFIG.exists():
        return load_raw(_USER_CONFIG), _USER_CONFIG

    if not _PACKAGED_DEFAULT.exists():
        raise ConfigError(f"no config file found at {_PACKAGED_DEFAULT}")
    return load_raw(_PACKAGED_DEFAULT), _USER_CONFIG


def _validate_category_name(category: str) -> str:
    category = category.strip()
    if Path(category).is_absolute():
        raise ConfigError(f"category must be a relative path, got {category!r}")

    category = category.strip("/")
    if not category:
        raise ConfigError("category must not be empty")
    if ".." in Path(category).parts:
        raise ConfigError(f"category must not contain '..', got {category!r}")
    return category


def add_category(category: str, hint: str, path: Path | None = None) -> Path:
    category = _validate_category_name(category)
    hint = hint.strip()
    if not hint:
        raise ConfigError("hint must not be empty")

    raw, target = _resolve_for_edit(path)
    taxonomy = dict(raw.get("taxonomy") or {})
    if category in taxonomy:
        raise ConfigError(f"category {category!r} already exists - use `taxonomy edit` to change its hint")

    taxonomy[category] = hint
    raw["taxonomy"] = taxonomy
    _parse(raw, source=target)  # validate the whole config before writing anything
    save_raw(target, raw)
    return target


def edit_category(category: str, hint: str, path: Path | None = None) -> Path:
    hint = hint.strip()
    if not hint:
        raise ConfigError("hint must not be empty")

    raw, target = _resolve_for_edit(path)
    taxonomy = dict(raw.get("taxonomy") or {})
    if category not in taxonomy:
        raise ConfigError(f"no such category {category!r} - use `taxonomy add` to create it")

    taxonomy[category] = hint
    raw["taxonomy"] = taxonomy
    _parse(raw, source=target)
    save_raw(target, raw)
    return target


def remove_category(category: str, path: Path | None = None) -> Path:
    raw, target = _resolve_for_edit(path)
    taxonomy = dict(raw.get("taxonomy") or {})
    if category not in taxonomy:
        raise ConfigError(f"no such category {category!r}")
    if len(taxonomy) == 1:
        raise ConfigError("cannot remove the last remaining category - taxonomy must not be empty")

    del taxonomy[category]
    raw["taxonomy"] = taxonomy
    _parse(raw, source=target)
    save_raw(target, raw)
    return target


def _find_rule_index(rules: list[dict], pattern: str) -> int | None:
    for i, rule in enumerate(rules):
        if rule.get("pattern") == pattern:
            return i
    return None


def add_rule(pattern: str, category: str, path: Path | None = None) -> Path:
    pattern = pattern.strip()
    if not pattern:
        raise ConfigError("pattern must not be empty")
    category = _validate_category_name(category)

    raw, target = _resolve_for_edit(path)
    rules = list(raw.get("custom_rules") or [])
    if _find_rule_index(rules, pattern) is not None:
        raise ConfigError(f"a rule for pattern {pattern!r} already exists - use `rules edit` to change its category")

    rules.append({"pattern": pattern, "category": category})
    raw["custom_rules"] = rules
    _parse(raw, source=target)  # validate the whole config before writing anything
    save_raw(target, raw)
    return target


def edit_rule(pattern: str, category: str, path: Path | None = None) -> Path:
    category = _validate_category_name(category)

    raw, target = _resolve_for_edit(path)
    rules = list(raw.get("custom_rules") or [])
    index = _find_rule_index(rules, pattern)
    if index is None:
        raise ConfigError(f"no rule for pattern {pattern!r} - use `rules add` to create it")

    rules[index] = {"pattern": pattern, "category": category}
    raw["custom_rules"] = rules
    _parse(raw, source=target)
    save_raw(target, raw)
    return target


def remove_rule(pattern: str, path: Path | None = None) -> Path:
    raw, target = _resolve_for_edit(path)
    rules = list(raw.get("custom_rules") or [])
    index = _find_rule_index(rules, pattern)
    if index is None:
        raise ConfigError(f"no rule for pattern {pattern!r}")

    del rules[index]
    raw["custom_rules"] = rules
    _parse(raw, source=target)
    save_raw(target, raw)
    return target


def _parse(raw: dict, source: Path) -> Config:
    watch_dirs = _require(raw, "watch_dirs", source)
    if not isinstance(watch_dirs, list) or not watch_dirs:
        raise ConfigError(f"{source}: watch_dirs must be a non-empty list")

    taxonomy = _require(raw, "taxonomy", source)
    if not isinstance(taxonomy, dict) or not taxonomy:
        raise ConfigError(f"{source}: taxonomy must be a non-empty mapping")

    custom_rules = _parse_custom_rules(raw.get("custom_rules", []), source)

    confidence_threshold = raw.get("confidence_threshold", 0.6)
    if not isinstance(confidence_threshold, (int, float)) or not 0.0 <= confidence_threshold <= 1.0:
        raise ConfigError(
            f"{source}: confidence_threshold must be a number between 0 and 1, got {confidence_threshold!r}"
        )

    classifier = raw.get("classifier") or {}
    backend = classifier.get("backend", "rules")
    if backend not in _VALID_BACKENDS:
        raise ConfigError(f"{source}: classifier.backend must be one of {_VALID_BACKENDS}, got {backend!r}")

    model = classifier.get("model", "llama3.2")
    if backend == "ollama" and not model:
        raise ConfigError(f"{source}: classifier.model must be set when classifier.backend is 'ollama'")

    timeout_seconds = classifier.get("timeout_seconds", _DEFAULT_TIMEOUT_SECONDS)
    if not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
        raise ConfigError(f"{source}: classifier.timeout_seconds must be a positive number, got {timeout_seconds!r}")

    # Optional and unset by default: scanned/text-less PDFs just get no
    # extra signal (same as today) unless a vision-capable model is named.
    vision_model = classifier.get("vision_model") or None

    max_concurrency = classifier.get("max_concurrency", _DEFAULT_MAX_CONCURRENCY)
    if not isinstance(max_concurrency, int) or max_concurrency < 1:
        raise ConfigError(
            f"{source}: classifier.max_concurrency must be a positive integer, got {max_concurrency!r}"
        )

    # Opt-in and off by default: renaming is a bigger change to a file than
    # filing it away, so it shouldn't happen just because someone turned on
    # the ollama backend. Split into text/vision flags because vision-derived
    # renames (read off pixels, sometimes handwriting) are meaningfully less
    # reliable than text-derived ones (read off real extracted text) - a
    # user may want one without the other.
    suggest_filenames_text = classifier.get("suggest_filenames_text", False)
    if not isinstance(suggest_filenames_text, bool):
        raise ConfigError(
            f"{source}: classifier.suggest_filenames_text must be true or false, got {suggest_filenames_text!r}"
        )

    suggest_filenames_vision = classifier.get("suggest_filenames_vision", False)
    if not isinstance(suggest_filenames_vision, bool):
        raise ConfigError(
            f"{source}: classifier.suggest_filenames_vision must be true or false, got {suggest_filenames_vision!r}"
        )

    # Opt-in and off by default, vision-only: when the vision model sees
    # actual handwriting (not printed/typed text), route the file to a
    # fixed review folder instead of trusting a category or filename read
    # off it - handwriting is where a confidently wrong guess is most
    # likely (see the suggest_filenames_vision note above).
    flag_handwriting = classifier.get("flag_handwriting", False)
    if not isinstance(flag_handwriting, bool):
        raise ConfigError(f"{source}: classifier.flag_handwriting must be true or false, got {flag_handwriting!r}")

    return Config(
        watch_dirs=[Path(d) for d in watch_dirs],
        ignore_patterns=list(raw.get("ignore_patterns", [])),
        taxonomy=dict(taxonomy),
        custom_rules=custom_rules,
        confidence_threshold=float(confidence_threshold),
        classifier_backend=backend,
        classifier_model=model,
        classifier_timeout_seconds=float(timeout_seconds),
        classifier_vision_model=vision_model,
        classifier_max_concurrency=max_concurrency,
        classifier_suggest_filenames_text=suggest_filenames_text,
        classifier_suggest_filenames_vision=suggest_filenames_vision,
        classifier_flag_handwriting=flag_handwriting,
    )


def _parse_custom_rules(raw_rules, source: Path) -> list[tuple[str, str]]:
    # Deliberately does NOT check that each category already exists in the
    # taxonomy - RuleBasedClassifier's hardcoded extension rules don't get
    # that check either (it's a runtime "Unsorted, category not configured"
    # result, not a load-time error - see CustomRuleClassifier), so a custom
    # rule can be defined before its category is added to the taxonomy
    # without this failing to load the whole config over it.
    if not isinstance(raw_rules, list):
        raise ConfigError(f"{source}: custom_rules must be a list")

    rules: list[tuple[str, str]] = []
    for i, rule in enumerate(raw_rules):
        if not isinstance(rule, dict):
            raise ConfigError(f"{source}: custom_rules[{i}] must be a mapping with 'pattern' and 'category'")
        pattern = rule.get("pattern")
        category = rule.get("category")
        if not isinstance(pattern, str) or not pattern.strip():
            raise ConfigError(f"{source}: custom_rules[{i}].pattern must be a non-empty string")
        if not isinstance(category, str) or not category.strip():
            raise ConfigError(f"{source}: custom_rules[{i}].category must be a non-empty string")
        rules.append((pattern, category))
    return rules


def _require(raw: dict, key: str, source: Path):
    if key not in raw:
        raise ConfigError(f"{source}: missing required key {key!r}")
    return raw[key]
