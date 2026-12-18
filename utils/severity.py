"""Severity on arrival and on day 2 (notebook 08): labs, GCS, invasive ventilation and SOFA.

Added after the PI meeting of 2026-12-11. Every window is relative to time zero = ED arrival (notebook 01,
01d; user decision 2026-12-11), as everywhere in the kit:
  * day 1 ("on arrival") = from `severity_lookback_h` (1) hour BEFORE time zero to 24 h after it, so a lab
    drawn at the door before the registration time still counts (v1: 6 h before ICU admission);
  * day 2 ("24 hours after") = 24 to 48 h after time zero.

Values (per encounter, all CLIF tables read through utils.clif_io, so linked hospitalizations count as
one encounter, IDs are text and times are UTC):
  * labs: the FIRST value in the day-1 window of each lab in LABS (time = lab_collect_dttm when filled,
    else lab_result_dttm), plus the HIGHEST lactate in the window. Values outside clifpy's plausible
    ranges (clifpy/schemas/outlier_config.yaml) are dropped. Units are not converted: 08c compares the
    site's charted units with the CLIF 2.1 units (clifpy labs schema), and notebook 08 warns on a mismatch;
  * GCS: the first gcs_total and gcs_motor in the day-1 window (patient_assessments; clifpy ranges).
    Post-arrest GCS is often measured under sedation: read it as recorded, not as a neurological exam;
  * invasive ventilation (IMV) on day 1: any respiratory_support record with device_category 'IMV' in
    the window (no record = no);
  * SOFA (the 1996 / "SOFA-97" definition) for day 1 and day 2, scored by clifpy's own
    `clifpy.utils.sofa.compute_sofa`, from the worst value in the window of each input: creatinine,
    platelets, bilirubin, PaO2 (labs), FiO2 and device (respiratory_support; an FiO2 charted as a
    percentage, 21-100, is divided by 100), GCS total, MAP (the MAP of notebook 03,
    hemodynamics.map_readings: vitals 'map' with the same name exclusion, or derived from SBP / DBP where
    no measured MAP is in the hour; 20-180 mmHg; derived MAP added after the review of the first real run,
    2026-12-12) and norepinephrine / epinephrine / dopamine / dobutamine in mcg/kg/min (cleaned and
    converted as in notebook 03: units, weight, caps; the highest rate charted in the window or running
    when it opens). A component without data is missing; the total follows clifpy's convention (a
    missing component counts as 0, i.e. normal) and is missing only when every component is. The
    non-cardiovascular SOFA (the other five components, missing when all five are) is the severity covariate of
    the Cox models in notebook 09, because the cardiovascular component is defined by the vasopressor
    dose and MAP, the exposures themselves. Urine output is not used (clifpy does not use it either).

Why the inputs are read here rather than by clifpy's file-based SOFA (`compute_sofa_polars`): that
function needs files named exactly clif_<table>.parquet, reads IDs and naive timestamps its own way and
fills missing components with 0 by default; reading through utils.clif_io keeps one set of rules for the
whole kit. The scoring itself is clifpy's.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from utils.hemodynamics import norm_text, to_us_utc

DAY2 = (24, 48)   # hours after time zero
DAY2_LABS = ("lactate", "ph_arterial")   # also reported 24 h after time zero (user request 2026-12-12)

# (lab_category, label in 08a, decimals). The first value in the day-1 window; lactate also its maximum.
LABS = [
    ("lactate", "Lactate (mmol/L)", 1),
    ("ph_arterial", "pH, arterial", 2),
    ("pco2_arterial", "PaCO2 (mmHg)", 0),
    ("bicarbonate", "Bicarbonate (mmol/L)", 0),
    ("potassium", "Potassium (mmol/L)", 1),
    ("glucose_serum", "Glucose (mg/dL)", 0),
    ("creatinine", "Creatinine (mg/dL)", 2),
    ("hemoglobin", "Hemoglobin (g/dL)", 1),
    ("wbc", "White cell count (10^3/µL)", 1),
    ("platelet_count", "Platelets (10^3/µL)", 0),
    ("bilirubin_total", "Bilirubin, total (mg/dL)", 1),
    ("troponin_t", "Troponin T (ng/L)", 0),
    ("troponin_i", "Troponin I (ng/L)", 0),
]
SOFA_LABS = ["creatinine", "platelet_count", "bilirubin_total", "po2_arterial"]
LAB_CATEGORIES = sorted({c for c, _, _ in LABS} | set(SOFA_LABS))
GCS_CATEGORIES = ["gcs_total", "gcs_motor"]
SOFA_DRUGS = ["norepinephrine", "epinephrine", "dopamine", "dobutamine"]
SOFA_COMPONENTS = ["sofa_cv_97", "sofa_coag", "sofa_liver", "sofa_resp", "sofa_cns", "sofa_renal"]
SOFA_LABELS = {"sofa_cv_97": "cardiovascular", "sofa_coag": "coagulation", "sofa_liver": "liver",
               "sofa_resp": "respiratory", "sofa_cns": "central nervous system", "sofa_renal": "renal"}


# ----------------------------------------------------------------------------------------------
# clifpy reference data (plausible ranges, CLIF 2.1 lab units)
# ----------------------------------------------------------------------------------------------

def _clifpy_yaml(*parts) -> dict:
    import clifpy
    import yaml

    return yaml.safe_load((Path(clifpy.__file__).parent / "schemas" / Path(*parts)).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def plausible_ranges() -> dict[tuple[str, str], tuple[float, float]]:
    """{(table, category or column): (min, max)} from clifpy's outlier_config.yaml (labs by
    lab_category, patient_assessments by assessment_category, respiratory_support fio2_set)."""
    cfg = _clifpy_yaml("outlier_config.yaml")["tables"]
    out = {}
    for table, col in (("labs", "lab_value_numeric"), ("patient_assessments", "numerical_value")):
        for cat, r in (cfg.get(table, {}).get(col) or {}).items():
            out[(table, cat)] = (float(r["min"]), float(r["max"]))
    r = cfg["respiratory_support"]["fio2_set"]
    out[("respiratory_support", "fio2_set")] = (float(r["min"]), float(r["max"]))
    return out


@lru_cache(maxsize=1)
def lab_units() -> tuple[dict[str, str], dict[str, list[str]]]:
    """(CLIF 2.1 unit per lab_category, accepted spellings per unit) from clifpy's labs schema."""
    s = _clifpy_yaml("2.1", "labs_schema.yaml")
    return s["lab_reference_units"], s.get("allowed_unit_variants") or {}


NO_UNIT = "(no units)"   # clifpy's CLIF 2.1 unit for a lab without one (pH)


def unit_matches(units: pd.Series, expected: str) -> pd.Series:
    """Charted units that are the CLIF 2.1 unit or one of clifpy's accepted spellings of it. For a lab
    without a unit (pH), an empty unit also matches (review of the first real run, 2026-12-12: a site that
    leaves it empty got a false 'Check before sharing' note)."""
    ok = {expected.lower(), *(v.lower() for v in lab_units()[1].get(expected, []))}
    text = norm_text(units)
    match = text.isin(ok).fillna(False).astype(bool)
    if expected.strip().lower() == NO_UNIT:
        match |= (text.isna() | (text == "")).fillna(True).astype(bool)
    return match


def _in_range(values: pd.Series, table: str, category: pd.Series | str) -> pd.Series:
    """True where the value lies in clifpy's plausible range for its category (no range = kept)."""
    rng = plausible_ranges()
    cats = category if isinstance(category, pd.Series) else pd.Series(category, index=values.index)
    lo = cats.map(lambda c: rng.get((table, c), (-np.inf, np.inf))[0]).astype(float)
    hi = cats.map(lambda c: rng.get((table, c), (-np.inf, np.inf))[1]).astype(float)
    v = pd.to_numeric(values, errors="coerce")
    return (v >= lo) & (v <= hi)


# ----------------------------------------------------------------------------------------------
# Windows
# ----------------------------------------------------------------------------------------------

def windows(t0_frame: pd.DataFrame, lookback_h: float) -> pd.DataFrame:
    """encounter_id, d1_start, d1_end, d2_start, d2_end (UTC, microseconds): day 1 = [time zero -
    lookback_h, + 24 h), day 2 = [+ 24 h, + 48 h). t0_frame: encounter_id, time_zero_dttm (notebook 01)."""
    t0_frame = t0_frame[t0_frame["time_zero_dttm"].notna()]
    t0 = to_us_utc(t0_frame["time_zero_dttm"]).reset_index(drop=True)
    h = lambda x: pd.to_timedelta(x, unit="h")   # noqa: E731
    out = pd.DataFrame({"encounter_id": t0_frame["encounter_id"].astype(str).reset_index(drop=True),
                        "d1_start": t0 - h(lookback_h), "d1_end": t0 + h(24),
                        "d2_start": t0 + h(DAY2[0]), "d2_end": t0 + h(DAY2[1])})
    for c in ("d1_start", "d1_end", "d2_start", "d2_end"):
        out[c] = to_us_utc(out[c])
    return out


def in_window(df: pd.DataFrame, time_col: str, win: pd.DataFrame, day: str) -> pd.DataFrame:
    """Rows of df (keyed by encounter_id) with time_col in [<day>_start, <day>_end)."""
    d = df.assign(encounter_id=df["encounter_id"].astype(str), _t=to_us_utc(df[time_col]))
    d = d.merge(win[["encounter_id", f"{day}_start", f"{day}_end"]], on="encounter_id", how="inner")
    keep = (d["_t"] >= d[f"{day}_start"]) & (d["_t"] < d[f"{day}_end"])
    return d[keep].drop(columns=[f"{day}_start", f"{day}_end"])


# ----------------------------------------------------------------------------------------------
# Labs, GCS, ventilation
# ----------------------------------------------------------------------------------------------

def canonical(values: pd.Series, allowed) -> pd.Series:
    """Category text in its CLIF 2.1 spelling whatever the case and spaces ('Lactate ' -> 'lactate',
    'imv' -> 'IMV'); values not in `allowed` become missing. A site whose mapping differs only in case
    still gets these variables (notebook 00c shows the spelling found)."""
    return norm_text(values).map({a.lower(): a for a in allowed}).astype(object)


def clean_labs(labs: pd.DataFrame) -> pd.DataFrame:
    """encounter_id, lab_category, value, time (collection time when filled, else result time), unit;
    only LAB_CATEGORIES, with a value in clifpy's plausible range and a time."""
    d = labs.assign(lab_category=canonical(labs["lab_category"], LAB_CATEGORIES))
    d = d[d["lab_category"].notna()].copy()
    time = to_us_utc(d["lab_result_dttm"])
    if "lab_collect_dttm" in d:                    # optional column (clif_io.SEVERITY_OPTIONAL_COLUMNS)
        collect = to_us_utc(d["lab_collect_dttm"])
        time = collect.where(collect.notna(), time)
    d["time"] = time
    d["value"] = pd.to_numeric(d["lab_value_numeric"], errors="coerce")
    d = d[d["time"].notna() & d["value"].notna() & _in_range(d["value"], "labs", d["lab_category"])]
    unit = d["reference_unit"] if "reference_unit" in d else pd.Series(pd.NA, index=d.index)
    return pd.DataFrame({"encounter_id": d["encounter_id"].astype(str), "lab_category": d["lab_category"],
                         "value": d["value"].astype(float), "time": d["time"], "unit": unit}).reset_index(drop=True)


def first_in_window(d: pd.DataFrame, cat_col: str, win: pd.DataFrame, day: str, prefix: str,
                    time_col: str = "time", value_col: str = "value") -> pd.DataFrame:
    """Wide table (index encounter_id): <prefix><category>_first = the first value in the window. Several values at
    that same first time (e.g. a point-of-care and a laboratory result charted together): their average, so the value
    does not depend on the order in which the database returns the rows (a re-run gives the same result)."""
    w = in_window(d, time_col, win, day)
    w = w[w[value_col].notna()]
    key = ["encounter_id", cat_col]
    at_first = w["_t"] == w.groupby(key)["_t"].transform("min")
    first = w[at_first].groupby(key)[value_col].mean().unstack(cat_col)
    return first.add_prefix(prefix).add_suffix("_first")


def lab_features(labs: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    """Per encounter (index encounter_id): lab_<category>_first for every lab of LABS, and
    lab_lactate_max (highest lactate), all in the day-1 window; lab_<category>_d2 for DAY2_LABS (lactate, pH) =
    the first value in the day-2 window (24-48 h after time zero: "24 h after", user request 2026-12-12).
    Missing = no value in the window (day 2: also every patient who died or left before 24 h)."""
    first = first_in_window(labs, "lab_category", win, "d1", "lab_")
    w = in_window(labs[labs["lab_category"] == "lactate"], "time", win, "d1")
    first["lab_lactate_max"] = w.groupby("encounter_id")["value"].max()
    d2 = first_in_window(labs[labs["lab_category"].isin(DAY2_LABS)], "lab_category", win, "d2", "lab_")
    for c in DAY2_LABS:
        first[f"lab_{c}_d2"] = d2[f"lab_{c}_first"] if f"lab_{c}_first" in d2 else np.nan
    cols = [f"lab_{c}_first" for c, _, _ in LABS] + ["lab_lactate_max"] + [f"lab_{c}_d2" for c in DAY2_LABS]
    return first.reindex(columns=cols)


def gcs_features(assessments: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    """Per encounter: gcs_total_first, gcs_motor_first (day-1 window, clifpy ranges)."""
    a = assessments.assign(assessment_category=canonical(assessments["assessment_category"], GCS_CATEGORIES))
    a = a[a["assessment_category"].notna()].copy()
    a["value"] = pd.to_numeric(a["numerical_value"], errors="coerce")
    a = a[a["recorded_dttm"].notna() & _in_range(a["value"], "patient_assessments", a["assessment_category"])]
    out = first_in_window(a, "assessment_category", win, "d1", "", time_col="recorded_dttm")
    return out.reindex(columns=[f"{c}_first" for c in GCS_CATEGORIES])


def clean_fio2(resp: pd.DataFrame) -> pd.Series:
    """FiO2 as a fraction: a value charted as a percentage (above 1, at most 100) is divided by 100;
    then clifpy's plausible range (0.21-1) applies (outside it -> missing)."""
    f = pd.to_numeric(resp["fio2_set"], errors="coerce")
    f = f.where(~((f > 1) & (f <= 100)), f / 100)
    lo, hi = plausible_ranges()[("respiratory_support", "fio2_set")]
    return f.where((f >= lo) & (f <= hi))


def imv_feature(resp: pd.DataFrame, win: pd.DataFrame) -> pd.Series:
    """Encounters with any IMV record in the day-1 window (index encounter_id, bool)."""
    r = resp[norm_text(resp["device_category"]) == "imv"]
    return pd.Series(True, index=pd.Index(in_window(r, "recorded_dttm", win, "d1")["encounter_id"].unique(),
                                          name="encounter_id"), name="imv_d1")


# ----------------------------------------------------------------------------------------------
# SOFA (scored by clifpy)
# ----------------------------------------------------------------------------------------------

def max_rate_in_window(events: pd.DataFrame, win: pd.DataFrame, day: str) -> pd.DataFrame:
    """Per encounter x drug: the highest positive rate charted in the window or running when it opens
    (the last record before the window start). events: cleaned records (hemodynamics.pressor_events)."""
    ev = events.assign(encounter_id=events["encounter_id"].astype(str), admin_dttm=to_us_utc(events["admin_dttm"]))
    inside = in_window(ev, "admin_dttm", win, day)[["encounter_id", "med_category", "rate_value"]]
    starts = win[["encounter_id", f"{day}_start"]].rename(columns={f"{day}_start": "t"}).sort_values("t")
    running = []
    for drug, d in ev.groupby("med_category"):
        m = pd.merge_asof(starts, d.sort_values("admin_dttm")[["encounter_id", "admin_dttm", "rate_value"]],
                          left_on="t", right_on="admin_dttm", by="encounter_id", direction="backward",
                          allow_exact_matches=False)
        running.append(m.dropna(subset=["rate_value"]).assign(med_category=drug)[["encounter_id", "med_category", "rate_value"]])
    rates = pd.concat([inside, *running], ignore_index=True)
    rates = rates[rates["rate_value"] > 0]
    return rates.groupby(["encounter_id", "med_category"])["rate_value"].max().unstack("med_category")


def sofa_inputs(labs: pd.DataFrame, assessments: pd.DataFrame, resp: pd.DataFrame, map_vitals: pd.DataFrame,
                events: pd.DataFrame, win: pd.DataFrame, day: str) -> pd.DataFrame:
    """One row per encounter with data in the window and the columns clifpy.utils.sofa.compute_sofa
    reads (worst value of each input). Rows hold NaN where an input has no value."""
    parts = []
    lab = in_window(labs[labs["lab_category"].isin(SOFA_LABS)], "time", win, day)
    if len(lab):
        agg = lab.pivot_table(index="encounter_id", columns="lab_category", values="value", aggfunc=["max", "min"])
        parts.append(pd.DataFrame({
            "creatinine": agg.get(("max", "creatinine")), "bilirubin_total": agg.get(("max", "bilirubin_total")),
            "platelet_count": agg.get(("min", "platelet_count")), "po2_arterial": agg.get(("min", "po2_arterial"))}))
    g = assessments[canonical(assessments["assessment_category"], ["gcs_total"]).notna()].copy()
    g["value"] = pd.to_numeric(g["numerical_value"], errors="coerce")
    g = in_window(g[_in_range(g["value"], "patient_assessments", "gcs_total")], "recorded_dttm", win, day)
    if len(g):
        parts.append(g.groupby("encounter_id")["value"].min().rename("gcs_total").to_frame())
    r = resp.assign(fio2_set=clean_fio2(resp))
    r = in_window(r, "recorded_dttm", win, day)
    if len(r):
        from clifpy.utils.sofa import DEVICE_RANK_DICT

        r = r.assign(device_category=canonical(r["device_category"], DEVICE_RANK_DICT))
        rank = r["device_category"].map(DEVICE_RANK_DICT)
        best = r.assign(_rank=rank).dropna(subset=["_rank"]).sort_values("_rank").groupby("encounter_id")["device_category"].first()
        parts.append(pd.DataFrame({"fio2_set": r.groupby("encounter_id")["fio2_set"].max(), "device_category": best}))
    m = in_window(map_vitals, "recorded_dttm", win, day)
    if len(m):
        parts.append(m.groupby("encounter_id")["vital_value"].min().rename("map").to_frame())
    rates = max_rate_in_window(events, win, day)
    if len(rates):
        parts.append(rates.reindex(columns=SOFA_DRUGS).add_suffix("_mcg_kg_min"))
    wide = pd.concat(parts, axis=1) if parts else pd.DataFrame()
    cols = {"creatinine": float, "bilirubin_total": float, "platelet_count": float, "po2_arterial": float,
            "gcs_total": float, "fio2_set": float, "map": float, "spo2": float,
            **{f"{d}_mcg_kg_min": float for d in SOFA_DRUGS}}
    wide = wide.reindex(columns=[*cols, "device_category"])
    wide = wide.astype(cols)
    wide["device_category"] = wide["device_category"].astype("string")
    return wide.rename_axis("encounter_id").reset_index()


def sofa_scores(wide: pd.DataFrame, ids) -> pd.DataFrame:
    """SOFA components from clifpy's compute_sofa (missing components kept as NaN), for every encounter
    in ids (index encounter_id): the six components, sofa_total (clifpy convention: a missing component
    counts as 0; NaN when all six are missing), sofa_noncv (the five non-cardiovascular components, same
    convention; NaN when all five are missing, so a patient with only MAP / vasopressor data has no
    non-cardiovascular SOFA rather than a normal one) and sofa_components_measured (how many of the six
    had data)."""
    from clifpy.utils.sofa import compute_sofa

    ids = pd.Index(pd.Series(list(ids), dtype=str).unique(), name="encounter_id")
    if wide.empty:
        s = pd.DataFrame(index=ids, columns=SOFA_COMPONENTS, dtype=float)
    else:
        s = compute_sofa(wide, id_name="encounter_id", fill_na_scores_with_zero=False)
        s = s.assign(encounter_id=s["encounter_id"].astype(str)).set_index("encounter_id")[SOFA_COMPONENTS]
        s = s.astype(float).reindex(ids)
    measured = s.notna().sum(axis=1)
    out = s.copy()
    out["sofa_total"] = s.sum(axis=1, skipna=True).where(measured > 0)
    noncv = s.drop(columns="sofa_cv_97")
    out["sofa_noncv"] = noncv.sum(axis=1, skipna=True).where(noncv.notna().sum(axis=1) > 0)
    out["sofa_components_measured"] = measured
    return out


# ----------------------------------------------------------------------------------------------
# 08c lab units (records, not patients: primary rule only)
# ----------------------------------------------------------------------------------------------

def lab_unit_table(labs_day1: pd.DataFrame) -> pd.DataFrame:
    """Per lab of LABS and po2_arterial: CLIF 2.1 unit, the unit charted most often for the cohort's
    day-1 records, and the % of those records in the CLIF 2.1 unit (or an accepted spelling of it).
    Raw record counts (formatted by the notebook)."""
    expected = lab_units()[0]
    rows = []
    for cat in [c for c, _, _ in LABS] + ["po2_arterial"]:
        d = labs_day1[labs_day1["lab_category"] == cat]
        unit = norm_text(d["unit"]) if len(d) else pd.Series(dtype="string")
        top = unit.value_counts().index[0] if unit.notna().any() else ""
        ok = unit_matches(d["unit"], expected.get(cat, "")) if len(d) else pd.Series(dtype=bool)
        rows.append({"Lab (lab_category)": cat, "CLIF 2.1 unit": expected.get(cat, ""),
                     "Unit charted most often": top or ("(no unit charted)" if len(d) else ""),
                     "% of records in the CLIF 2.1 unit": round(100 * ok.mean(), 1) if len(d) else np.nan,
                     "Records": len(d)})
    return pd.DataFrame(rows)
