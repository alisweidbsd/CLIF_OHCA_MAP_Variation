"""Load config/config.json and decide where outputs go.

Two output areas exist on purpose:
  * intermediate  - patient-level working files passed between notebooks.
                    Local only; never shared, never committed (output/intermediate_phi/).
  * final         - aggregate tables/figures with every count 0 or >= 11. This is the only
                    folder a site sends back (output/final_no_phi/), one subfolder per part:
                        00-07_main_study/   notebooks 00-07
                        D1_data_quality/    code/D1_data_quality_checks.py

Synthetic runs write to output/synthetic_demo/ with a SYNTHETIC_ prefix so a
development result can never be mistaken for (or mixed with) study output.

Test and sensitivity runs can point at another config file with the environment variable
VASO_CONFIG_PATH, and pass settings on top of it through load_config(overrides=...) or
VASO_CONFIG_OVERRIDES (JSON), including their own output folders, so they never overwrite the
main outputs. The standard pipeline sets neither.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import dataclass, fields, replace
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"
ENV_CONFIG_PATH = "VASO_CONFIG_PATH"            # optional: read this config file instead
ENV_CONFIG_OVERRIDES = "VASO_CONFIG_OVERRIDES"  # optional: JSON of settings that replace the file's

# Shared output subfolders, one per part of the analysis (see the module docstring).
OUTPUT_PARTS = {
    "main": "00-07_main_study",
    "D1": "D1_data_quality",
}

COHORT_MODES = ("ohca_icd", "synthetic_standin")
# Time zero (user decision 2026-12-11, as in the temperature study): ED arrival = the first ADT in_dttm with
# location_category 'ed', or the first physiologic vital sign charted up to time_zero_vital_lookback_min
# minutes before it, whichever is first. "adt_ed" = the ADT time only; "icu_admission" = the v1 definition
# (first ADT in_dttm with location_category 'icu').
TIME_ZERO_RULES = ("ed_or_first_vital", "adt_ed", "icu_admission")
# Cohort step 2 (user request 2026-12-12; default decided 2026-12-12 after 08d at the first site): "present_on_admission"
# (default) = only arrest codes flagged present on admission (poa_present 1 / Y), as in the temperature study, so
# arrests after the inpatient admission are not counted as OHCA; "any" = any cardiac-arrest code (the rule before
# 2026-12-12; a sensitivity analysis only).
ARREST_POA_RULES = ("any", "present_on_admission")
# Settings of earlier kit versions that are no longer used: accepted (old config files still load) and ignored.
RETIRED_KEYS = {"km_grid_hours": "05b is the outcome-status table since 2026-12-12 (no Kaplan-Meier grid)"}
PLACEHOLDER_SITE_NAMES = ("SITE",)   # the template's value: a site must set its own code


@dataclass(frozen=True)
class StudyConfig:
    site_name: str
    data_directory: Path
    timezone: str
    cohort_mode: str
    # --- Study definitions (as run in the original analysis of 2026-11-05; change only with the PI) ---------------
    window_hours: int = 72                  # MAP / NEE window after time zero
    hypotension_threshold_mmhg: float = 65  # hypotension = hourly mean MAP below this
    map_range_mmhg: tuple[float, float] = (20, 180)   # plausible MAP (measured and derived)
    # `map` records whose vital_name matches this (case-insensitive) are not blood pressure
    # (original data: ventilator mean AIRWAY pressure charted as "map"). Site-specific; see D1a.
    map_exclude_name_regex: str = r"\bVENT"
    # Longest time a charted vasopressor rate is carried forward without a new record (hours).
    # None = no limit (as run in the original analysis; open PI question C).
    nee_max_carry_forward_h: float | None = None
    max_plausible_stay_days: int = 365      # longer recorded stays are timestamp errors (05a)
    # --- Time zero (user decision 2026-12-11; see TIME_ZERO_RULES) ------------------------------------------------
    time_zero_rule: str = "ed_or_first_vital"
    time_zero_vital_lookback_min: float = 60
    # Cohort step: first ICU admission at most this many hours after ED arrival (and not before it), as in the
    # temperature study. None = no such step (only allowed with time_zero_rule "icu_admission").
    max_ed_to_icu_h: float | None = 24
    arrest_poa_rule: str = "present_on_admission"   # cohort step 2: see ARREST_POA_RULES
    # --- Landmark Cox models (notebook 07; user decision 2026-12-10) ------------------------------
    landmark_hours: tuple[int, ...] = (24, 72)
    cox_horizon_days: int = 30
    min_events_per_term: int = 10
    # --- Severity, hemodynamic course and two-window Cox models (notebooks 08-09; PI meeting 2026-12-11) ---
    # Day-1 window for labs, GCS, ventilation and SOFA: from this many hours BEFORE time zero to 24 h after it
    # (1 h: a lab drawn at the door before the ED registration time). Day 2 = 24-48 h after time zero.
    severity_lookback_h: float = 1
    # Early-to-late patterns (09c, 09g): "higher burden" = more than this % of the observed hours with MAP
    # below the threshold. Descriptive cut-off only (not an established clinical one); the Cox models use the
    # continuous burden. Fix it before the multicenter analysis.
    burden_pattern_threshold_pct: float = 10
    # Sensitivity analyses of the two-window Cox models (09e): other hypotension thresholds (mmHg), and a cap
    # (hours) on carrying a charted vasopressor rate forward (open PI question C).
    sensitivity_thresholds_mmhg: tuple[float, ...] = (75, 85)
    sensitivity_carry_forward_h: float = 12
    # Notebook 00 stops when the study's timestamp columns are stored differently (some with a time
    # zone, some without). true = the site has checked each column and the mix is right.
    allow_mixed_timestamp_storage: bool = False
    # Small cells: False = each shared table is protected by itself (user decision 2026-12-28), so a count of 1-10 can
    # often be worked out by combining tables; True = all shared tables together, for a site whose rules ask for it.
    protect_across_tables: bool = False
    # Output folders for test / sensitivity runs; None = the standard folders under output/.
    final_dir_override: Path | None = None
    intermediate_dir_override: Path | None = None
    # Which part of the analysis is writing (a key of OUTPUT_PARTS); see for_part().
    output_part: str = "main"

    @property
    def is_synthetic(self) -> bool:
        return self.cohort_mode == "synthetic_standin"

    @property
    def file_prefix(self) -> str:
        # Shared files are named {SITE}_NNx_descriptor; synthetic runs use SYNTHETIC.
        return "SYNTHETIC" if self.is_synthetic else self.site_name

    @property
    def intermediate_path(self) -> Path:
        """The patient-level folder (not created; see intermediate_dir)."""
        if self.intermediate_dir_override is not None:
            return self.intermediate_dir_override
        sub = "synthetic_demo/intermediate" if self.is_synthetic else "intermediate_phi"
        return PROJECT_ROOT / "output" / sub

    @property
    def intermediate_dir(self) -> Path:
        path = self.intermediate_path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def final_root(self) -> Path:
        """The one folder a site sends back (aggregate files only), holding one subfolder per part."""
        if self.final_dir_override is not None:
            return self.final_dir_override
        sub = "synthetic_demo/final" if self.is_synthetic else "final_no_phi"
        return PROJECT_ROOT / "output" / sub

    @property
    def final_dir(self) -> Path:
        """Where this part writes its shared files: final_root / OUTPUT_PARTS[output_part]."""
        path = self.final_root / OUTPUT_PARTS[self.output_part]
        path.mkdir(parents=True, exist_ok=True)
        return path

    def for_part(self, part: str) -> "StudyConfig":
        """Same settings, shared files written to another part's subfolder (e.g. "D1")."""
        if part not in OUTPUT_PARTS:
            raise ValueError(f"unknown output part {part!r}; expected one of {list(OUTPUT_PARTS)}")
        return replace(self, output_part=part)

    @property
    def time_zero_label(self) -> str:
        """Plain-language time zero for figure axes and footnotes."""
        return "ICU admission" if self.time_zero_rule == "icu_admission" else "ED arrival"

    @property
    def horizon_h(self) -> int:
        return 24 * self.cox_horizon_days

    def public_settings(self) -> dict:
        """Settings safe to write into shared outputs (no file paths)."""
        return {
            "site_name": self.site_name,
            "cohort_mode": self.cohort_mode,
            "timezone": self.timezone,
            "window_hours": self.window_hours,
            "hypotension_threshold_mmhg": self.hypotension_threshold_mmhg,
            "map_range_mmhg": list(self.map_range_mmhg),
            "map_exclude_name_regex": self.map_exclude_name_regex,
            "nee_max_carry_forward_h": self.nee_max_carry_forward_h,
            "max_plausible_stay_days": self.max_plausible_stay_days,
            "time_zero_rule": self.time_zero_rule,
            "time_zero_vital_lookback_min": self.time_zero_vital_lookback_min,
            "max_ed_to_icu_h": self.max_ed_to_icu_h,
            "arrest_poa_rule": self.arrest_poa_rule,
            "landmark_hours": list(self.landmark_hours),
            "cox_horizon_days": self.cox_horizon_days,
            "min_events_per_term": self.min_events_per_term,
            "severity_lookback_h": self.severity_lookback_h,
            "burden_pattern_threshold_pct": self.burden_pattern_threshold_pct,
            "sensitivity_thresholds_mmhg": list(self.sensitivity_thresholds_mmhg),
            "sensitivity_carry_forward_h": self.sensitivity_carry_forward_h,
            "allow_mixed_timestamp_storage": self.allow_mixed_timestamp_storage,
            "protect_across_tables": self.protect_across_tables,
        }


def _project_path(value) -> Path | None:
    """Folder setting: absolute, ~-relative, or relative to the project root."""
    if value in (None, ""):
        return None
    p = Path(value).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def config_path() -> Path:
    """The config file load_config() reads by default: $VASO_CONFIG_PATH if set, else config/config.json."""
    return Path(os.environ.get(ENV_CONFIG_PATH) or CONFIG_PATH)


def load_config(path: Path | str | None = None, overrides: dict | None = None) -> StudyConfig:
    """Read the study settings.

    path:      config file; default $VASO_CONFIG_PATH if set, else config/config.json.
    overrides: settings that replace the file's values (test / sensitivity runs only). Settings in
               $VASO_CONFIG_OVERRIDES (JSON) are applied first, then these. Extra keys understood
               here: final_dir, intermediate_dir.
    """
    path = Path(path) if path else config_path()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy config/config_template.json to config/config.json "
            "and fill in your site's values."
        )
    try:
        text = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON (line {e.lineno}, column {e.colno}: {e.msg}). Compare it with "
                         "config/config_template.json: every key and text value in double quotes, a comma after "
                         "every value but the last, no comma before the closing brace.") from None
    raw = {k: v for k, v in text.items() if not k.startswith("_")}
    raw.update(json.loads(os.environ.get(ENV_CONFIG_OVERRIDES) or "{}"))
    raw.update(overrides or {})
    known = {f.name for f in fields(StudyConfig)} - {"final_dir_override", "intermediate_dir_override", "output_part"}
    unknown = sorted(set(raw) - known - {"final_dir", "intermediate_dir"} - set(RETIRED_KEYS))
    if unknown:   # a typo would otherwise silently leave the default in place
        warnings.warn(f"{path}: setting(s) {unknown} are not kit settings and are ignored. Check the spelling "
                      "against config/config_template.json.", UserWarning, stacklevel=2)
    missing = [k for k in ("site_name", "data_directory", "timezone", "cohort_mode") if k not in raw]
    if missing:
        raise ValueError(f"{path} lacks the required setting(s) {missing}: copy them from config/config_template.json.")
    try:
        cfg = _build(raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{path}: a setting has a value of the wrong type ({e}). Compare it with "
                         "config/config_template.json (numbers without quotes, lists in [ ]).") from None
    _check(cfg)
    return cfg


def _build(raw: dict) -> StudyConfig:
    cap = raw.get("nee_max_carry_forward_h")
    ed_icu = raw.get("max_ed_to_icu_h", 24)
    across = raw.get("protect_across_tables", False)
    if not isinstance(across, bool):      # "true" in quotes must not quietly mean false: it is a privacy setting
        raise ValueError(f"protect_across_tables must be true or false, without quotes, got {across!r}")
    return StudyConfig(
        site_name=str(raw["site_name"]).strip(),
        data_directory=Path(raw["data_directory"]).expanduser(),
        timezone=raw["timezone"],
        cohort_mode=raw["cohort_mode"],
        window_hours=int(raw.get("window_hours", 72)),
        hypotension_threshold_mmhg=float(raw.get("hypotension_threshold_mmhg", 65)),
        map_range_mmhg=tuple(float(v) for v in raw.get("map_range_mmhg", (20, 180))),
        map_exclude_name_regex=str(raw.get("map_exclude_name_regex", r"\bVENT")),
        nee_max_carry_forward_h=None if cap in (None, "") else float(cap),
        max_plausible_stay_days=int(raw.get("max_plausible_stay_days", 365)),
        time_zero_rule=str(raw.get("time_zero_rule", "ed_or_first_vital")),
        time_zero_vital_lookback_min=float(raw.get("time_zero_vital_lookback_min", 60)),
        max_ed_to_icu_h=None if ed_icu in (None, "") else float(ed_icu),
        arrest_poa_rule=str(raw.get("arrest_poa_rule", "present_on_admission")),
        landmark_hours=tuple(int(h) for h in raw.get("landmark_hours", (24, 72))),
        cox_horizon_days=int(raw.get("cox_horizon_days", 30)),
        min_events_per_term=int(raw.get("min_events_per_term", 10)),
        severity_lookback_h=float(raw.get("severity_lookback_h", 1)),
        burden_pattern_threshold_pct=float(raw.get("burden_pattern_threshold_pct", 10)),
        sensitivity_thresholds_mmhg=tuple(float(v) for v in raw.get("sensitivity_thresholds_mmhg", (75, 85))),
        sensitivity_carry_forward_h=float(raw.get("sensitivity_carry_forward_h", 12)),
        allow_mixed_timestamp_storage=raw.get("allow_mixed_timestamp_storage", False) is True,
        protect_across_tables=across,
        final_dir_override=_project_path(raw.get("final_dir")),
        intermediate_dir_override=_project_path(raw.get("intermediate_dir")),
    )


def _check(cfg: StudyConfig) -> None:
    """Fail early with a clear message rather than deep inside a notebook."""
    if cfg.site_name.upper() in PLACEHOLDER_SITE_NAMES and cfg.cohort_mode != "synthetic_standin":
        raise ValueError(f"site_name is still the template's placeholder {cfg.site_name!r}: set your site's own code "
                         "(letters in any case and digits, e.g. 'SITEA', 'SiteA' or 'hosp2'). The coordinating "
                         "center tells sites apart by it.")
    if not re.fullmatch(r"[A-Za-z0-9]+", cfg.site_name):
        # The audit (D2) and the coordinating center find shared files by this prefix: <SITE>_<code>_..., so it
        # holds letters (any case) and digits only: an underscore would split it, a space or symbol breaks file names.
        raise ValueError(f"site_name must be letters (any case) and digits only, with no spaces, underscores or "
                         f"other symbols (e.g. 'SITEA', 'SiteA', 'hosp2'), got {cfg.site_name!r}.")
    if cfg.cohort_mode not in COHORT_MODES:
        raise ValueError(f"cohort_mode must be one of {COHORT_MODES}, got {cfg.cohort_mode!r}.")
    if not cfg.data_directory.is_dir():
        raise FileNotFoundError(f"data_directory does not exist: {cfg.data_directory}")
    ZoneInfo(cfg.timezone)  # raises if the zone name is invalid
    if cfg.window_hours != 72:
        raise ValueError("window_hours must be 72 (study definition; the figures and landmarks assume it).")
    lo, hi = cfg.map_range_mmhg
    if not 0 <= lo < cfg.hypotension_threshold_mmhg < hi:
        raise ValueError("map_range_mmhg must be [lower, upper] around hypotension_threshold_mmhg.")
    re.compile(cfg.map_exclude_name_regex)   # raises if the pattern is not a valid regular expression
    if cfg.nee_max_carry_forward_h is not None and not cfg.nee_max_carry_forward_h > 0:
        raise ValueError("nee_max_carry_forward_h must be a positive number of hours, or null (no limit).")
    if cfg.time_zero_rule not in TIME_ZERO_RULES:
        raise ValueError(f"time_zero_rule must be one of {TIME_ZERO_RULES}, got {cfg.time_zero_rule!r}.")
    if cfg.arrest_poa_rule not in ARREST_POA_RULES:
        raise ValueError(f"arrest_poa_rule must be one of {ARREST_POA_RULES}, got {cfg.arrest_poa_rule!r}.")
    if not 0 <= cfg.time_zero_vital_lookback_min <= 240:
        raise ValueError("time_zero_vital_lookback_min must be 0-240 minutes.")
    if cfg.max_ed_to_icu_h is None:
        if cfg.time_zero_rule != "icu_admission":
            raise ValueError("max_ed_to_icu_h must be set when time zero is ED arrival (the landmarks assume "
                             "every patient is in the ICU by then); null is allowed only with time_zero_rule "
                             "'icu_admission'.")
    elif not 0 < cfg.max_ed_to_icu_h <= 72:
        raise ValueError("max_ed_to_icu_h must be 1-72 hours, or null.")
    if not cfg.landmark_hours or any(not 0 < h <= cfg.window_hours for h in cfg.landmark_hours):
        raise ValueError(f"landmark_hours must lie in 1-{cfg.window_hours} h (exposures are measured "
                         "over 0 to the landmark, within the MAP / NEE window).")
    if (cfg.time_zero_rule != "icu_admission" and cfg.max_ed_to_icu_h is not None
            and min(cfg.landmark_hours) < cfg.max_ed_to_icu_h):
        raise ValueError("landmark_hours must not be earlier than max_ed_to_icu_h: with time zero at ED arrival, "
                         "a patient followed from a landmark must already have reached the ICU (cohort entry).")
    if cfg.horizon_h <= max(cfg.landmark_hours):
        raise ValueError("cox_horizon_days must end after the last landmark.")
    if not 0 <= cfg.severity_lookback_h <= 24:
        raise ValueError("severity_lookback_h must be 0-24 hours (the day-1 window starts this long before time zero).")
    if not 0 < cfg.burden_pattern_threshold_pct < 100:
        raise ValueError("burden_pattern_threshold_pct must lie between 0 and 100 (% of observed hours).")
    if any(not lo < t < hi or t == cfg.hypotension_threshold_mmhg for t in cfg.sensitivity_thresholds_mmhg):
        raise ValueError("sensitivity_thresholds_mmhg must lie inside map_range_mmhg and differ from "
                         "hypotension_threshold_mmhg.")
    if not cfg.sensitivity_carry_forward_h > 0:
        raise ValueError("sensitivity_carry_forward_h must be a positive number of hours.")
    # The patient-level folder must never sit inside (or contain) the folder a site sends back.
    inter, final = cfg.intermediate_path.resolve(), cfg.final_root.resolve()
    if inter.is_relative_to(final) or final.is_relative_to(inter):
        raise ValueError("intermediate_dir and final_dir must be separate folders, neither inside the other: "
                         "the intermediate folder holds patient-level files and final_dir is shared.")
