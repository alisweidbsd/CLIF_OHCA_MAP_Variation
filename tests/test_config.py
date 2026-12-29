"""Study settings: defaults are the original analysis's definitions; bad values stop early with a clear message."""

import json
import warnings

import pytest

from utils.config import ENV_CONFIG_PATH, OUTPUT_PARTS, PROJECT_ROOT, load_config


def test_defaults_are_the_study_definitions(make_cfg):
    cfg = make_cfg()
    assert (cfg.window_hours, cfg.hypotension_threshold_mmhg, cfg.map_range_mmhg) == (72, 65, (20, 180))
    assert cfg.map_exclude_name_regex == r"\bVENT" and cfg.nee_max_carry_forward_h is None
    assert cfg.landmark_hours == (24, 72) and cfg.cox_horizon_days == 30 and cfg.horizon_h == 720
    assert cfg.min_events_per_term == 10
    assert cfg.file_prefix == "TEST" and not cfg.is_synthetic
    assert (cfg.severity_lookback_h, cfg.burden_pattern_threshold_pct) == (1, 10)
    assert cfg.sensitivity_thresholds_mmhg == (75, 85) and cfg.sensitivity_carry_forward_h == 12
    # Time zero = ED arrival (user decision 2026-12-11, as in the temperature study).
    assert (cfg.time_zero_rule, cfg.time_zero_vital_lookback_min, cfg.max_ed_to_icu_h) == ("ed_or_first_vital", 60, 24)
    assert cfg.time_zero_label == "ED arrival"


def test_the_v1_time_zero_can_be_reproduced(make_cfg):
    cfg = make_cfg(time_zero_rule="icu_admission", max_ed_to_icu_h=None, severity_lookback_h=6)
    assert cfg.time_zero_label == "ICU admission" and cfg.max_ed_to_icu_h is None


def test_template_loads_and_matches_the_defaults(tmp_path):
    raw = json.loads((PROJECT_ROOT / "config" / "config_template.json").read_text(encoding="utf-8"))
    raw = {k: v for k, v in raw.items() if not k.startswith("_")} | {"data_directory": str(tmp_path)}
    path = tmp_path / "c.json"
    path.write_text(json.dumps(raw | {"site_name": "TPL"}))
    cfg = load_config(path)
    assert cfg.landmark_hours == (24, 72) and cfg.nee_max_carry_forward_h is None
    assert (cfg.time_zero_rule, cfg.max_ed_to_icu_h, cfg.severity_lookback_h) == ("ed_or_first_vital", 24, 1)


def test_synthetic_runs_are_labelled_and_kept_apart(make_cfg):
    cfg = make_cfg(cohort_mode="synthetic_standin", final_dir=None, intermediate_dir=None)
    assert cfg.file_prefix == "SYNTHETIC"
    assert cfg.final_root == PROJECT_ROOT / "output" / "synthetic_demo" / "final"


def test_parts_write_to_their_own_subfolders(make_cfg, tmp_path):
    cfg = make_cfg()
    for part, folder in OUTPUT_PARTS.items():
        assert cfg.for_part(part).final_dir == tmp_path / "final" / folder
    with pytest.raises(ValueError):
        cfg.for_part("99")


@pytest.mark.parametrize("bad", [
    {"site_name": "SITE A"}, {"site_name": "SITE_A"}, {"site_name": "Site-A"}, {"cohort_mode": "icd"},
    {"window_hours": 48}, {"landmark_hours": [0, 72]}, {"landmark_hours": [96]}, {"site_name": "SITE"},
    {"nee_max_carry_forward_h": -1}, {"map_range_mmhg": [70, 180]}, {"map_exclude_name_regex": "("},
    {"cox_horizon_days": 2}, {"timezone": "Mars/Base"},
    {"severity_lookback_h": -1}, {"severity_lookback_h": 30}, {"burden_pattern_threshold_pct": 120},
    {"sensitivity_thresholds_mmhg": [65, 75]}, {"sensitivity_thresholds_mmhg": [200]},
    {"sensitivity_carry_forward_h": 0},
    {"time_zero_rule": "hospital_admission"}, {"time_zero_vital_lookback_min": -5},
    {"max_ed_to_icu_h": None}, {"max_ed_to_icu_h": 0}, {"max_ed_to_icu_h": 96},
    {"landmark_hours": [12, 72]},          # a landmark before every patient has reached the ICU
])
def test_bad_settings_stop_early(make_cfg, bad):
    with pytest.raises(Exception):
        make_cfg(**bad)


def test_the_patient_level_folder_is_never_inside_the_shared_one(make_cfg, tmp_path):   # PHI audit INFO
    with pytest.raises(ValueError, match="separate folders"):
        make_cfg(intermediate_dir=str(tmp_path / "final" / "inter"))
    with pytest.raises(ValueError, match="separate folders"):
        make_cfg(final_dir=str(tmp_path / "inter" / "final"))


def test_mixed_timestamp_storage_is_refused_unless_the_site_allows_it(make_cfg):
    assert make_cfg().allow_mixed_timestamp_storage is False
    assert make_cfg(allow_mixed_timestamp_storage=True).allow_mixed_timestamp_storage is True
    assert make_cfg(allow_mixed_timestamp_storage="yes").allow_mixed_timestamp_storage is False   # only true


def test_each_table_is_protected_by_itself_unless_the_site_asks_for_more(make_cfg):   # user decision 2026-12-28
    assert make_cfg().protect_across_tables is False
    strict = make_cfg(protect_across_tables=True)
    assert strict.protect_across_tables is True
    assert strict.public_settings()["protect_across_tables"] is True      # in the run manifest, where D2 reads it
    for unclear in ("true", "yes", 1, None):                              # a privacy setting never quietly means false
        with pytest.raises(ValueError, match="protect_across_tables must be true or false"):
            make_cfg(protect_across_tables=unclear)


def test_env_var_selects_another_config_file(make_cfg, tmp_path, monkeypatch):
    make_cfg(site_name="ENVSITE")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(tmp_path / "config.json"))
    assert load_config().site_name == "ENVSITE"


def test_shared_settings_hold_no_paths(make_cfg, tmp_path):
    text = json.dumps(make_cfg().public_settings())
    assert str(tmp_path) not in text and "data_directory" not in text


def _write(tmp_path, text):
    path = tmp_path / "c.json"
    path.write_text(text)
    return path


def _template(tmp_path, **changes):
    raw = json.loads((PROJECT_ROOT / "config" / "config_template.json").read_text(encoding="utf-8"))
    raw = {k: v for k, v in raw.items() if not k.startswith("_")} | {"data_directory": str(tmp_path), "site_name": "TPL"}
    return raw | changes


def test_a_mistyped_setting_is_reported_not_silently_ignored(tmp_path):   # buddy test 2026-12-12
    path = _write(tmp_path, json.dumps(_template(tmp_path, landmark_hour=[24, 48])))
    with pytest.warns(UserWarning, match="landmark_hour"):
        load_config(path)


def test_a_retired_setting_still_loads_quietly(tmp_path):   # km_grid_hours: 05b is no longer a Kaplan-Meier grid
    path = _write(tmp_path, json.dumps(_template(tmp_path, km_grid_hours=12)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert load_config(path).site_name == "TPL"


def test_config_errors_name_the_file_and_the_fix(tmp_path):   # buddy test 2026-12-12: no raw tracebacks
    with pytest.raises(ValueError, match="not valid JSON"):
        load_config(_write(tmp_path, '{"site_name": "TPL",}'))
    raw = _template(tmp_path)
    del raw["timezone"]
    with pytest.raises(ValueError, match="lacks the required setting"):
        load_config(_write(tmp_path, json.dumps(raw)))
    with pytest.raises(ValueError, match="wrong type"):
        load_config(_write(tmp_path, json.dumps(_template(tmp_path, cox_horizon_days="thirty"))))


def test_the_template_placeholder_site_name_is_refused(tmp_path):   # buddy test 2026-12-12
    for placeholder in ("SITE", "site", "Site"):
        with pytest.raises(ValueError, match="placeholder"):
            load_config(_write(tmp_path, json.dumps(_template(tmp_path, site_name=placeholder))))


@pytest.mark.parametrize("name", ["SITEA", "sitea", "SiteA", "hosp2", "H2"])
def test_a_site_name_may_use_any_letter_case(tmp_path, name):
    assert load_config(_write(tmp_path, json.dumps(_template(tmp_path, site_name=name)))).site_name == name


def test_the_audit_and_pooling_read_files_of_a_site_name_in_any_case():
    import importlib.util

    from utils import pooling
    spec = importlib.util.spec_from_file_location("d2", PROJECT_ROOT / "code" / "D2_disclosure_audit.py")
    d2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d2)
    for name in ("SITEA_01b_cohort_funnel.csv", "siteA_01b_cohort_funnel.csv", "hosp2_D1c_pressor_records_by_unit.csv"):
        prefix = name.split("_")[0]
        assert d2._CODE.match(name) and d2._PREFIX.match(name).group(1) == prefix
        assert pooling.CODE.match(name)["prefix"] == prefix
