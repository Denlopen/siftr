from pathlib import Path

import pytest

import siftr.config as config_module
from siftr.config import ConfigError, load_config

MINIMAL_YAML = """
watch_dirs:
  - ~/Downloads
taxonomy:
  Images/Photos: "photos"
"""


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content)
    return path


def test_loads_a_minimal_valid_config(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    config = load_config(path)

    assert config.watch_dirs == [Path("~/Downloads")]
    assert config.taxonomy == {"Images/Photos": "photos"}
    assert config.confidence_threshold == 0.6  # default
    assert config.classifier_backend == "rules"  # default
    assert config.classifier_model == "llama3.2"  # default
    assert config.classifier_timeout_seconds == 30  # default
    assert config.classifier_vision_model is None  # default
    assert config.classifier_max_concurrency == 2  # default
    assert config.classifier_suggest_filenames_text is False  # default
    assert config.classifier_suggest_filenames_vision is False  # default
    assert config.classifier_flag_handwriting is False  # default
    assert config.ignore_patterns == []  # default


def test_explicit_values_override_defaults(tmp_path: Path):
    path = _write(
        tmp_path,
        "config.yaml",
        MINIMAL_YAML
        + """
ignore_patterns: ["*.tmp"]
confidence_threshold: 0.8
classifier:
  backend: ollama
  model: qwen2.5
  timeout_seconds: 90
  vision_model: llama3.2-vision
  max_concurrency: 8
  suggest_filenames_text: true
  suggest_filenames_vision: true
  flag_handwriting: true
""",
    )

    config = load_config(path)

    assert config.ignore_patterns == ["*.tmp"]
    assert config.confidence_threshold == 0.8
    assert config.classifier_backend == "ollama"
    assert config.classifier_model == "qwen2.5"
    assert config.classifier_timeout_seconds == 90
    assert config.classifier_vision_model == "llama3.2-vision"
    assert config.classifier_max_concurrency == 8
    assert config.classifier_suggest_filenames_text is True
    assert config.classifier_suggest_filenames_vision is True
    assert config.classifier_flag_handwriting is True


def test_missing_config_file_raises(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_missing_watch_dirs_raises(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", 'taxonomy:\n  Images/Photos: "photos"\n')

    with pytest.raises(ConfigError, match="watch_dirs"):
        load_config(path)


def test_empty_taxonomy_raises(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", "watch_dirs:\n  - ~/Downloads\ntaxonomy: {}\n")

    with pytest.raises(ConfigError, match="taxonomy"):
        load_config(path)


def test_out_of_range_confidence_threshold_raises(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "confidence_threshold: 1.5\n")

    with pytest.raises(ConfigError, match="confidence_threshold"):
        load_config(path)


def test_unknown_classifier_backend_raises(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "classifier:\n  backend: magic\n")

    with pytest.raises(ConfigError, match="backend"):
        load_config(path)


def test_ollama_backend_with_blank_model_raises(tmp_path: Path):
    path = _write(
        tmp_path, "config.yaml", MINIMAL_YAML + 'classifier:\n  backend: ollama\n  model: ""\n'
    )

    with pytest.raises(ConfigError, match="classifier.model"):
        load_config(path)


def test_ollama_backend_with_default_model_does_not_raise(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "classifier:\n  backend: ollama\n")

    config = load_config(path)

    assert config.classifier_model == "llama3.2"


def test_non_positive_timeout_raises(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "classifier:\n  timeout_seconds: 0\n")

    with pytest.raises(ConfigError, match="timeout_seconds"):
        load_config(path)


def test_non_numeric_timeout_raises(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "classifier:\n  timeout_seconds: soon\n")

    with pytest.raises(ConfigError, match="timeout_seconds"):
        load_config(path)


def test_blank_vision_model_is_treated_as_unset(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + 'classifier:\n  vision_model: ""\n')

    config = load_config(path)

    assert config.classifier_vision_model is None


def test_zero_max_concurrency_raises(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "classifier:\n  max_concurrency: 0\n")

    with pytest.raises(ConfigError, match="max_concurrency"):
        load_config(path)


def test_negative_max_concurrency_raises(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "classifier:\n  max_concurrency: -1\n")

    with pytest.raises(ConfigError, match="max_concurrency"):
        load_config(path)


def test_non_integer_max_concurrency_raises(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "classifier:\n  max_concurrency: 2.5\n")

    with pytest.raises(ConfigError, match="max_concurrency"):
        load_config(path)


def test_non_boolean_suggest_filenames_text_raises(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + 'classifier:\n  suggest_filenames_text: "yes"\n')

    with pytest.raises(ConfigError, match="suggest_filenames_text"):
        load_config(path)


def test_non_boolean_suggest_filenames_vision_raises(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + 'classifier:\n  suggest_filenames_vision: "yes"\n')

    with pytest.raises(ConfigError, match="suggest_filenames_vision"):
        load_config(path)


def test_non_boolean_flag_handwriting_raises(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + 'classifier:\n  flag_handwriting: "yes"\n')

    with pytest.raises(ConfigError, match="flag_handwriting"):
        load_config(path)


def test_packaged_default_yaml_itself_loads_successfully():
    """Regression test tying config.py's schema to the real default.yaml -
    if someone edits config/default.yaml and breaks the schema, this fails."""
    config = load_config(config_module._PACKAGED_DEFAULT)

    assert config.watch_dirs
    assert config.taxonomy
    assert config.classifier_backend == "rules"


def test_user_config_takes_priority_over_packaged_default(tmp_path: Path, monkeypatch):
    user_config = _write(tmp_path, "user.yaml", MINIMAL_YAML + "confidence_threshold: 0.9\n")
    default_config = _write(tmp_path, "default.yaml", MINIMAL_YAML + "confidence_threshold: 0.1\n")
    monkeypatch.setattr(config_module, "_USER_CONFIG", user_config)
    monkeypatch.setattr(config_module, "_PACKAGED_DEFAULT", default_config)

    config = load_config()

    assert config.confidence_threshold == 0.9


def test_falls_back_to_packaged_default_when_no_user_config(tmp_path: Path, monkeypatch):
    default_config = _write(tmp_path, "default.yaml", MINIMAL_YAML + "confidence_threshold: 0.1\n")
    monkeypatch.setattr(config_module, "_USER_CONFIG", tmp_path / "does_not_exist.yaml")
    monkeypatch.setattr(config_module, "_PACKAGED_DEFAULT", default_config)

    config = load_config()

    assert config.confidence_threshold == 0.1


# --- add/edit/remove_category (advance-mode taxonomy editing) -------------


def test_add_category_writes_a_new_category(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    target = config_module.add_category("Documents/Contracts", "signed agreements", path)

    assert target == path
    assert load_config(path).taxonomy["Documents/Contracts"] == "signed agreements"
    assert load_config(path).taxonomy["Images/Photos"] == "photos"  # untouched


def test_add_category_rejects_a_duplicate(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    with pytest.raises(ConfigError, match="already exists"):
        config_module.add_category("Images/Photos", "new hint", path)


def test_add_category_rejects_an_empty_hint(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    with pytest.raises(ConfigError, match="hint must not be empty"):
        config_module.add_category("Documents/Contracts", "   ", path)


def test_add_category_rejects_an_absolute_category(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    with pytest.raises(ConfigError, match="relative path"):
        config_module.add_category("/etc/passwd", "hint", path)


def test_add_category_rejects_a_dotdot_category(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    with pytest.raises(ConfigError, match="must not contain"):
        config_module.add_category("../../etc", "hint", path)


def test_add_category_makes_a_backup_of_the_old_config(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    config_module.add_category("Documents/Contracts", "signed agreements", path)

    backups = list(tmp_path.glob("config.yaml.bak-*"))
    assert len(backups) == 1
    assert "Documents/Contracts" not in backups[0].read_text()  # backup is the pre-edit content


def test_edit_category_replaces_the_hint(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    config_module.edit_category("Images/Photos", "actual camera photos only", path)

    assert load_config(path).taxonomy["Images/Photos"] == "actual camera photos only"


def test_edit_category_rejects_an_unknown_category(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    with pytest.raises(ConfigError, match="no such category"):
        config_module.edit_category("Documents/Contracts", "hint", path)


def test_remove_category_deletes_it(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "  Documents/Forms: \"forms\"\n")

    config_module.remove_category("Documents/Forms", path)

    assert "Documents/Forms" not in load_config(path).taxonomy
    assert "Images/Photos" in load_config(path).taxonomy


def test_remove_category_rejects_an_unknown_category(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    with pytest.raises(ConfigError, match="no such category"):
        config_module.remove_category("Documents/Contracts", path)


def test_remove_category_refuses_to_empty_the_taxonomy(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)  # only one category

    with pytest.raises(ConfigError, match="last remaining category"):
        config_module.remove_category("Images/Photos", path)

    assert "Images/Photos" in load_config(path).taxonomy  # untouched


def test_edit_with_no_explicit_path_bootstraps_a_user_config_from_the_packaged_default(
    tmp_path: Path, monkeypatch
):
    default_config = _write(tmp_path, "default.yaml", MINIMAL_YAML)
    user_config = tmp_path / "user.yaml"  # does not exist yet
    monkeypatch.setattr(config_module, "_USER_CONFIG", user_config)
    monkeypatch.setattr(config_module, "_PACKAGED_DEFAULT", default_config)

    target = config_module.add_category("Documents/Contracts", "signed agreements", None)

    assert target == user_config
    assert user_config.exists()
    assert load_config(user_config).taxonomy["Documents/Contracts"] == "signed agreements"
    # the packaged default itself is never touched
    assert "Documents/Contracts" not in default_config.read_text()


def test_edit_with_no_explicit_path_reuses_an_existing_user_config(tmp_path: Path, monkeypatch):
    default_config = _write(tmp_path, "default.yaml", MINIMAL_YAML + "confidence_threshold: 0.1\n")
    user_config = _write(tmp_path, "user.yaml", MINIMAL_YAML + "confidence_threshold: 0.9\n")
    monkeypatch.setattr(config_module, "_USER_CONFIG", user_config)
    monkeypatch.setattr(config_module, "_PACKAGED_DEFAULT", default_config)

    target = config_module.add_category("Documents/Contracts", "signed agreements", None)

    assert target == user_config
    assert load_config(user_config).taxonomy["Documents/Contracts"] == "signed agreements"
    assert load_config(user_config).confidence_threshold == 0.9  # user's own value, not the default's


def test_edit_with_an_explicit_nonexistent_path_raises(tmp_path: Path):
    with pytest.raises(ConfigError, match="no config file found"):
        config_module.add_category("Documents/Contracts", "hint", tmp_path / "missing.yaml")


# --- custom_rules parsing (user filename rules, ahead of the LLM) ---------


def test_custom_rules_default_to_empty_when_absent(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    assert load_config(path).custom_rules == []


def test_custom_rules_are_parsed_in_order(tmp_path: Path):
    path = _write(
        tmp_path, "config.yaml",
        MINIMAL_YAML + "custom_rules:\n  - pattern: '*.ics'\n    category: Calendar\n  - pattern: '*.eml'\n    category: Mail\n",
    )

    assert load_config(path).custom_rules == [("*.ics", "Calendar"), ("*.eml", "Mail")]


def test_custom_rules_must_be_a_list(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "custom_rules: not-a-list\n")

    with pytest.raises(ConfigError, match="custom_rules must be a list"):
        load_config(path)


def test_custom_rule_entry_must_be_a_mapping(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "custom_rules:\n  - just-a-string\n")

    with pytest.raises(ConfigError, match="must be a mapping"):
        load_config(path)


def test_custom_rule_missing_pattern_is_rejected(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "custom_rules:\n  - category: Calendar\n")

    with pytest.raises(ConfigError, match="pattern must be a non-empty string"):
        load_config(path)


def test_custom_rule_missing_category_is_rejected(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "custom_rules:\n  - pattern: '*.ics'\n")

    with pytest.raises(ConfigError, match="category must be a non-empty string"):
        load_config(path)


def test_custom_rule_category_need_not_exist_in_the_taxonomy_yet(tmp_path: Path):
    # mirrors RuleBasedClassifier's own extension rules: a category mismatch
    # is a runtime "Unsorted" result (see CustomRuleClassifier), not a
    # config-load-time error - so this must load successfully
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "custom_rules:\n  - pattern: '*.ics'\n    category: Calendar\n")

    config = load_config(path)

    assert config.custom_rules == [("*.ics", "Calendar")]
    assert "Calendar" not in config.taxonomy


# --- add/edit/remove_rule (advance-mode custom-rule editing) --------------


def test_add_rule_writes_a_new_rule(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    target = config_module.add_rule("*.ics", "Calendar", path)

    assert target == path
    assert load_config(path).custom_rules == [("*.ics", "Calendar")]


def test_add_rule_appends_after_existing_rules(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "custom_rules:\n  - pattern: '*.eml'\n    category: Mail\n")

    config_module.add_rule("*.ics", "Calendar", path)

    assert load_config(path).custom_rules == [("*.eml", "Mail"), ("*.ics", "Calendar")]


def test_add_rule_rejects_a_duplicate_pattern(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "custom_rules:\n  - pattern: '*.ics'\n    category: Calendar\n")

    with pytest.raises(ConfigError, match="already exists"):
        config_module.add_rule("*.ics", "Work Calendar", path)


def test_add_rule_rejects_an_empty_pattern(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    with pytest.raises(ConfigError, match="pattern must not be empty"):
        config_module.add_rule("   ", "Calendar", path)


def test_edit_rule_replaces_the_category(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML + "custom_rules:\n  - pattern: '*.ics'\n    category: Calendar\n")

    config_module.edit_rule("*.ics", "Work Calendar", path)

    assert load_config(path).custom_rules == [("*.ics", "Work Calendar")]


def test_edit_rule_rejects_an_unknown_pattern(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    with pytest.raises(ConfigError, match="no rule for pattern"):
        config_module.edit_rule("*.ics", "Calendar", path)


def test_remove_rule_deletes_it(tmp_path: Path):
    path = _write(
        tmp_path, "config.yaml",
        MINIMAL_YAML + "custom_rules:\n  - pattern: '*.ics'\n    category: Calendar\n  - pattern: '*.eml'\n    category: Mail\n",
    )

    config_module.remove_rule("*.ics", path)

    assert load_config(path).custom_rules == [("*.eml", "Mail")]


def test_remove_rule_rejects_an_unknown_pattern(tmp_path: Path):
    path = _write(tmp_path, "config.yaml", MINIMAL_YAML)

    with pytest.raises(ConfigError, match="no rule for pattern"):
        config_module.remove_rule("*.ics", path)
