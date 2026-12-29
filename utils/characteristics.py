"""Characteristics by outcome and discharge disposition, and missingness (notebook 08: 08a, 08b).

Added after the PI meeting of 2026-12-11 ("expand the characteristics between those who survive and
those who die: how was their NEE and MAP; include GCS, SOFA and labs; report missingness; compare the
dispositions, not only survivors and non-survivors"). Table 1 (04a) is unchanged.

Columns: Overall | Died (discharge category 'Expired') | Survived (every other discharge) and the
survivors split by disposition: Home | Facility or other (every other discharge alive: skilled nursing,
rehabilitation, long-term care, another acute hospital, against medical advice, ...) | Hospice.
Died + Survived = Overall and Home + Facility or other + Hospice = Survived.

Rows: continuous values as median [Q1–Q3] (shown only from 11 or more patients with a value), yes / no
values as n (%). P values: Mann–Whitney U (continuous) or chi-square (yes / no) for died vs survived;
Kruskal–Wallis or chi-square across the four groups Died / Home / Facility or other / Hospice. A yes / no
row with a hidden count, or under a hidden column total (N row), shows "—" for the chi-square p of the groups
involved (the p could give the hidden number back: code review 2026-12-12), as in Table 1 (04a); spec_08
does the same for cells hidden later. A continuous row shows "—" for a rank test with a group of 1-10 values.
The mark is the one of every hidden cell, so the p does not tell which hidden cells are small (_p_mark);
an empty p means the test does not apply (e.g. no patient in a group).
Time zero (notebook 01, 01d; user decision 2026-12-11) = ED arrival. The section "Time zero and ICU
admission" shows the hours from ED arrival to ICU admission and what happened before ICU admission:
a MAP reading charted before the ICU admission time, and a vasopressor running before it (running at
time zero, or a positive rate charted between time zero and ICU admission; see pre_icu_features). A site
whose ED vital signs or infusions are not in CLIF shows few such patients.
Hemodynamics (hourly values from notebook 03, hours after time zero):
  * hypotension burden = % of the OBSERVED hours (hours with a MAP value) with MAP below the threshold
    (65 mmHg). Note: 07b / 07d keep the original definition (% of all hours; hours without MAP count as
    not hypotensive);
  * MAP coverage = % of the hours of the window with a MAP value;
  * NEE = norepinephrine equivalent at the start of each in-hospital hour (0 = no vasopressor running);
    hours after discharge or death are not counted.
08b gives, for every value that can be missing, the patients with no value (n (%) per column). A day-2
value is missing for every patient who left hospital (or died) before 24 h.
Rows added after the mentor review (2026-12-12; see mentor_features and the constants below): transfer from
another hospital, year of time zero, comatose (first GCS motor below 6), inotropes, temperature (the temperature
study's rules) and limitation-of-care orders (CLIF code_status). A yes / no row counts every patient of its column
and a patient with no record counts as "no"; a yes / no row whose source the site does not have at all (no
code_status table, no admission type, no GCS or temperature value for anyone) is left empty.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from utils.outputs import HIDDEN, MIN_CELL, fmt_count, fmt_median_iqr, fmt_n_pct, fmt_p
from utils.severity import DAY2_LABS, LABS, SOFA_COMPONENTS, SOFA_LABELS

GROUP_COLS = ["Overall", "Died", "Survived", "Home", "Facility or other", "Hospice"]
DISPOSITION_GROUPS = ["Died", "Home", "Facility or other", "Hospice"]   # the four groups of the p value
P_SURV, P_DISP = "P, died vs survived", "P, across the four groups"


def disposition_group(discharge_category: pd.Series) -> pd.Series:
    """'Died' (Expired), 'Home', 'Hospice', else 'Facility or other', missing included (compared after
    strip + lower case)."""
    c = discharge_category.astype("string").str.strip().str.lower().fillna("").to_numpy(dtype=object)
    return pd.Series(np.select([c == "expired", c == "home", c == "hospice"], ["Died", "Home", "Hospice"],
                               "Facility or other"), index=discharge_category.index)


def window_summary(hourly_map: pd.DataFrame, hourly_nee: pd.DataFrame, ids, start_h: int, end_h: int,
                   threshold: float) -> pd.DataFrame:
    """Per patient (index encounter_id) over hour bins start_h..end_h-1:
    map_hours (hours with a MAP value), burden_pct (% of those hours with MAP < threshold), mean_map,
    coverage_pct (% of the window's hours with a MAP value), mean_nee and peak_nee (in-hospital hours),
    any_vaso (1.0 / 0.0: NEE > 0 in any in-hospital hour) and vaso_hours (in-hospital hours with NEE > 0).
    MAP values are missing for a patient with no MAP hour in the window; NEE values for a patient with
    no in-hospital hour in it."""
    ids = pd.Index(pd.Series(list(ids), dtype=str).unique(), name="encounter_id")
    m = hourly_map[(hourly_map["hour_bin"] >= start_h) & (hourly_map["hour_bin"] < end_h)]
    m = m[m["encounter_id"].astype(str).isin(ids)]
    g = m.groupby(m["encounter_id"].astype(str))["map_mean"]
    out = pd.DataFrame(index=ids)
    out["map_hours"] = g.size().reindex(ids).fillna(0).astype(int)
    out["burden_pct"] = (g.apply(lambda s: (s < threshold).mean()) * 100).reindex(ids)
    out["mean_map"] = g.mean().reindex(ids)
    out["coverage_pct"] = out["map_hours"] * 100 / (end_h - start_h)
    n = hourly_nee[(hourly_nee["hour_bin"] >= start_h) & (hourly_nee["hour_bin"] < end_h) & hourly_nee["nee"].notna()]
    n = n[n["encounter_id"].astype(str).isin(ids)]
    gn = n.groupby(n["encounter_id"].astype(str))["nee"]
    out["mean_nee"] = gn.mean().reindex(ids)
    out["peak_nee"] = gn.max().reindex(ids)
    out["any_vaso"] = gn.apply(lambda s: float((s > 0).any())).reindex(ids)
    out["vaso_hours"] = gn.apply(lambda s: float((s > 0).sum())).reindex(ids)
    return out


# Study-wide counts of utils/disclosure_specs.py (D8_SHARED_MISSING): hours of their "Mean MAP" row in 08b.
MAP_ROWS_08B = {"miss_map24": (0, 24), "miss_map72": (0, 72)}


def zero_map_missing(hourly_map: pd.DataFrame, hourly_nee: pd.DataFrame, survived: pd.Series,
                     threshold: float) -> dict[str, int]:
    """Which of 08b's counts of patients without a MAP value will be 0 (hours 0-24 and 0-72; Overall, Died,
    Survived), under their study-wide names: {'miss_map24_Died': 0, ...}. A count above 0 is left out.
    08b always shows a zero, so notebook 08 cannot hide it; notebook 07 has to know it beforehand (its `public`
    counts). If no patient who died lacks an early MAP value, the MAP and NEE models of 07b have the same deaths:
    hiding only one of the two numbers hides nothing (site report, 2026-12-28).
    survived: survived_to_discharge of every cohort patient (index encounter_id)."""
    alive = survived.set_axis(survived.index.astype(str)).astype(bool)
    columns = {"Overall": pd.Series(True, index=alive.index), "Died": ~alive, "Survived": alive}
    out = {}
    for key, (start_h, end_h) in MAP_ROWS_08B.items():
        missing = window_summary(hourly_map, hourly_nee, alive.index, start_h, end_h, threshold)["mean_map"].isna()
        out |= {f"{key}_{c}": 0 for c, mask in columns.items() if not (missing & mask).any()}
    return out


# (column, label, kind, decimals); kind 'cont' = median [IQR], 'bin' = n (%). Sections are rows with
# kind 'section'. Built by row_spec() so the lab list and threshold stay in one place.
def row_spec(threshold: float, lookback_h: float, t0_label: str = "ED arrival") -> list[tuple]:
    thr = f"MAP < {threshold:g} mmHg"
    d1 = f"{lookback_h:g} h before to 24 h after {t0_label}"
    rows = [
        (None, "Demographics and comorbidity", "section", 0),
        ("age_at_admission", "Age, years", "cont", 0),
        ("female", "Female sex, n (%)", "bin", 0),
        ("charlson", "Charlson comorbidity score", "cont", 0),
        (None, f"Year of {t0_label} (site time)", "section", 0),
        *[(col, f"{text}, n (%)", "bin", 0) for col, (_, _, text) in zip(ERA_COLS, ERA_BINS)],
        (None, "Time zero and ICU admission", "section", 0),
        ("transfer_in", "Transferred from another hospital (admission type 'osh'), n (%)", "bin", 0),
        ("hours_arrival_to_icu", "Hours from ED arrival to ICU admission", "cont", 1),
    ]
    if t0_label == "ED arrival":       # hours before ICU admission exist only when time zero is ED arrival
        rows += [
            ("vaso_before_icu", "Vasopressor running before ICU admission, n (%)", "bin", 0),
            ("map_before_icu", "MAP value before ICU admission, n (%)", "bin", 0),
            ("first_vaso_hour", "Hour of the first vasopressor after ED arrival (first hour with NEE > 0)", "cont", 0),
        ]
    rows += [
        (None, f"Severity on arrival (day 1: {d1})", "section", 0),
        ("gcs_total_first", "GCS total, first", "cont", 0),
        ("gcs_motor_first", "GCS motor, first", "cont", 0),
        ("comatose", f"Comatose: first GCS motor below {COMATOSE_BELOW} (no GCS value counts as no), n (%)", "bin", 0),
        ("sofa_total_d1", "SOFA, day 1", "cont", 0),
        ("sofa_noncv_d1", "SOFA without the cardiovascular component, day 1", "cont", 0),
        ("imv_d1", "Invasive mechanical ventilation, day 1, n (%)", "bin", 0),
        (None, f"Severity 24 h after {t0_label} (day 2: 24–48 h)", "section", 0),
        ("sofa_total_d2", "SOFA, day 2", "cont", 0),
        ("sofa_noncv_d2", "SOFA without the cardiovascular component, day 2", "cont", 0),
        (None, f"Laboratory values, first on day 1 ({d1})", "section", 0),
    ]
    rows += [(f"lab_{c}_first", label, "cont", dec) for c, label, dec in LABS]
    rows.insert(len(rows) - len(LABS) + 1, ("lab_lactate_max", "Lactate, highest on day 1 (mmol/L)", "cont", 1))
    # Lactate and pH 24 h after time zero (user request 2026-12-12): the first value 24-48 h after it (day 2).
    rows += [(None, f"Laboratory values 24 h after {t0_label} (first value 24–48 h after it)", "section", 0)]
    rows += [(f"lab_{c}_d2", label, "cont", dec) for c, label, dec in LABS if c in DAY2_LABS]
    rows += [
        (None, f"Hemodynamics, hours 0–24 after {t0_label}", "section", 0),
        ("mean_map_0_24", "Mean MAP (mmHg)", "cont", 1),
        ("burden_pct_0_24", f"Hypotension burden (% of observed hours with {thr})", "cont", 1),
        ("mean_nee_0_24", "Mean NEE (mcg/kg/min)", "cont", 3),
        ("any_vaso_0_24", "Any vasopressor, n (%)", "bin", 0),
        (None, f"Hemodynamics, hours 0–72 after {t0_label} (in-hospital hours)", "section", 0),
        ("mean_map_0_72", "Mean MAP (mmHg)", "cont", 1),
        ("burden_pct_0_72", f"Hypotension burden (% of observed hours with {thr})", "cont", 1),
        ("coverage_pct_0_72", "MAP coverage (% of the 72 hours with a MAP value)", "cont", 1),
        ("mean_nee_0_72", "Mean NEE (mcg/kg/min)", "cont", 3),
        ("peak_nee_0_72", "Peak NEE (mcg/kg/min)", "cont", 3),
        ("any_vaso_0_72", "Any vasopressor, n (%)", "bin", 0),
        ("vaso_hours_0_72", "Hours with a vasopressor running", "cont", 0),
        ("inotrope_0_72", "Inotrope (dobutamine or milrinone) charted at a rate above 0, n (%)", "bin", 0),
        (None, f"Temperature after {t0_label} (temp_c readings {TEMP_RANGE_C[0]:g}–{TEMP_RANGE_C[1]:g} °C)", "section", 0),
        ("temp_min_0_24", "Lowest temperature, hours 0–24 (°C)", "cont", 1),
        ("temp_max_0_72", "Highest temperature, hours 0–72 (°C)", "cont", 1),
        ("fever_0_72", f"Fever (a reading above {FEVER_ABOVE_C:g} °C), hours 0–72, n (%)", "bin", 0),
        (None, f"Code status (CLIF code_status; orders charted from {t0_label} on)", "section", 0),
        ("limit_72", f"Limitation of care (a DNR, DNI or AND order) by 72 h after {t0_label}, n (%)", "bin", 0),
        ("limit_stay", "Limitation of care (a DNR, DNI or AND order) during the hospital stay, n (%)", "bin", 0),
    ]
    return rows


def patient_frame(cohort: pd.DataFrame, comorbidities: pd.DataFrame, severity: pd.DataFrame,
                  hourly_map: pd.DataFrame, hourly_nee: pd.DataFrame, threshold: float,
                  t0: pd.DataFrame | None = None, events: pd.DataFrame | None = None,
                  extra: pd.DataFrame | None = None, tz: str = "UTC") -> pd.DataFrame:
    """One row per cohort patient (index encounter_id) with every 08a value and 'group' / 'died'.
    t0: the time-zero frame of notebook 01 (hours from ED arrival to ICU admission; year of time zero in the site's
    time zone tz); events: notebook 03's vasopressor rate records (pressor_events), for "vasopressor running before
    ICU admission"; extra: more values per patient (index encounter_id; mentor_features)."""
    c = cohort.assign(encounter_id=cohort["encounter_id"].astype(str)).set_index("encounter_id")
    ids = c.index
    d = pd.DataFrame(index=ids)
    d["group"] = disposition_group(c["discharge_category"])
    d["died"] = ~c["survived_to_discharge"].astype(bool)
    d["age_at_admission"] = c["age_at_admission"].astype(float)
    d["female"] = (c["sex_category"] == "Female").astype(float)
    cm = comorbidities.assign(encounter_id=comorbidities["encounter_id"].astype(str)).set_index("encounter_id")
    d["charlson"] = cm["comorbidity_score_manual"].reindex(ids).astype(float)
    d = d.join(severity.reindex(ids))
    d["imv_d1"] = d["imv_d1"].fillna(False).astype(float) if "imv_d1" in d else 0.0
    for lo, hi in ((0, 24), (0, 72)):
        w = window_summary(hourly_map, hourly_nee, ids, lo, hi, threshold)
        d = d.join(w.add_suffix(f"_{lo}_{hi}"))
    if "gcs_motor_first" in d:
        d["comatose"] = yes_no(d["gcs_motor_first"] < COMATOSE_BELOW, d["gcs_motor_first"])
    if t0 is not None:
        d = d.join(pre_icu_features(t0, hourly_map, hourly_nee, ids, events))
        d = d.join(era_flags(t0, ids, tz))
    if extra is not None:
        d = d.join(extra.set_axis(extra.index.astype(str)).reindex(ids))
    return d


def pre_icu_features(t0: pd.DataFrame, hourly_map: pd.DataFrame, hourly_nee: pd.DataFrame, ids,
                     events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per patient (index encounter_id): hours_arrival_to_icu (ED arrival to ICU admission, 01d);
    map_before_icu (1.0 / 0.0): a MAP reading in hours 0-71 charted before ICU admission (the hour's earliest
    reading, first_reading_h, before the admission time; not just an hour that starts before it, since that
    hour's readings may all be ICU readings);
    vaso_before_icu (1.0 / 0.0): a vasopressor running before ICU admission = running at time zero (NEE > 0 in
    hour 0) or a positive rate charted between time zero and ICU admission (events: notebook 03's
    pressor_events), among the patients with NEE > 0 in some hour of 0-71 (so it stays a subset of "Any
    vasopressor, 0-72 h", which the small-cell rules use); code review 2026-12-12;
    first_vaso_hour: the first hour bin 0-71 with NEE > 0 (missing without one, exactly the patients with no
    vasopressor in 0-72 h)."""
    ids = pd.Index(pd.Series(list(ids), dtype=str).unique(), name="encounter_id")
    t = t0.assign(encounter_id=t0["encounter_id"].astype(str)).set_index("encounter_id").reindex(ids)
    out = pd.DataFrame(index=ids)
    out["hours_arrival_to_icu"] = t["hours_arrival_to_icu"].astype(float)
    to_icu = ((t["icu_admission_dttm"] - t["time_zero_dttm"]).dt.total_seconds() / 3600).rename("to_icu")

    def flag(hit) -> pd.Series:
        return pd.Series(ids.isin(set(hit)).astype(float), index=ids)

    m = hourly_map[hourly_map["map_mean"].notna()].assign(encounter_id=lambda x: x["encounter_id"].astype(str))
    m = m.join(to_icu, on="encounter_id")
    first_h = m["first_reading_h"] if "first_reading_h" in m.columns else m["hour_bin"] + 1.0   # whole hours only
    out["map_before_icu"] = flag(m.loc[first_h < m["to_icu"], "encounter_id"])

    nee = hourly_nee.assign(encounter_id=hourly_nee["encounter_id"].astype(str))
    exposed = set(nee.loc[nee["nee"] > 0, "encounter_id"])
    at_t0 = nee[(nee["hour_bin"] == 0) & (nee["nee"] > 0)].join(to_icu, on="encounter_id")
    running = set(at_t0.loc[at_t0["to_icu"] > 0, "encounter_id"])
    if events is not None and len(events):
        ev = events[events["rate_value"] > 0].assign(encounter_id=lambda x: x["encounter_id"].astype(str))
        ev = ev.join(t[["time_zero_dttm", "icu_admission_dttm"]], on="encounter_id", how="inner")
        started = ev[(ev["admin_dttm"] >= ev["time_zero_dttm"]) & (ev["admin_dttm"] < ev["icu_admission_dttm"])]
        running |= set(started["encounter_id"])
    out["vaso_before_icu"] = flag(running & exposed)
    pos = nee[nee["nee"] > 0]
    out["first_vaso_hour"] = pos.groupby("encounter_id")["hour_bin"].min().reindex(ids).astype(float)
    return out[["hours_arrival_to_icu", "vaso_before_icu", "map_before_icu", "first_vaso_hour"]]


def _p_two(x0, x1, kind):
    """Mann-Whitney (continuous) or chi-square (yes / no). A rank test needs >= 11 patients with a value in each
    group: from fewer it says something about those few values, whose median is not shown either (PHI audit
    2026-12-12)."""
    x0, x1 = pd.Series(x0).dropna(), pd.Series(x1).dropna()
    if kind == "cont":
        if len(x0) < MIN_CELL or len(x1) < MIN_CELL or pd.concat([x0, x1]).nunique() < 2:
            return np.nan
        return stats.mannwhitneyu(x0, x1, alternative="two-sided").pvalue
    return _p_chi2([x0, x1])


def _p_chi2(groups):
    table = np.array([[(g == 1).sum(), (g == 0).sum()] for g in groups if len(g)])
    if table.shape[0] < 2 or (table.sum(axis=0) == 0).any():
        return np.nan
    return stats.chi2_contingency(table)[1]


def _p_groups(xs, kind):
    """Kruskal-Wallis (continuous; only when every group has >= 11 patients with a value, as _p_two) or
    chi-square (yes / no)."""
    xs = [pd.Series(x).dropna() for x in xs]
    if kind == "cont":
        if len(xs) < 2 or any(len(x) < MIN_CELL for x in xs) or pd.concat(xs).nunique() < 2:
            return np.nan
        return stats.kruskal(*xs).pvalue
    return _p_chi2(xs)


def _p_mark(p: str, cells: list[str], totals: list[str], kind: str) -> str:
    """The p value of a row, or the hidden mark when a cell it is computed from is hidden.
    Yes / no rows: a chi-square p could give back a hidden count or a hidden column total (N row). Continuous rows:
    no rank test from 1-10 values (their median is hidden too). The mark is "—", the same as every hidden cell: an
    empty p next to a count of 1-10 and a "—" p next to a cell hidden for protection would tell a reader which
    hidden cells are small (one mark rule; review of the real run, 2026-12-13). Empty = the test does not apply
    (e.g. no patient in a group)."""
    used = cells + totals if kind == "bin" else cells
    return HIDDEN if HIDDEN in used else p


def group_masks(d: pd.DataFrame) -> dict[str, pd.Series]:
    return {"Overall": pd.Series(True, index=d.index), "Died": d["died"], "Survived": ~d["died"],
            **{g: d["group"] == g for g in ("Home", "Facility or other", "Hospice")}}


def characteristics_table(d: pd.DataFrame, spec: list[tuple]) -> pd.DataFrame:
    """08a from patient_frame(): Variable, the six group columns and the two P value columns."""
    masks = group_masks(d)
    rows = [{"Variable": "N", **{g: fmt_count(int(m.sum())) for g, m in masks.items()}, P_SURV: "", P_DISP: ""}]
    for col, label, kind, dec in spec:
        if kind == "section":
            rows.append({"Variable": label, **{g: "" for g in GROUP_COLS}, P_SURV: "", P_DISP: ""})
            continue
        x = d[col] if col in d else pd.Series(np.nan, index=d.index, dtype=float)
        row = {"Variable": label}
        if kind == "bin" and x.isna().all():   # no source at this site (e.g. no code_status table): left empty
            rows.append({**row, **{g: "" for g in GROUP_COLS}, P_SURV: "", P_DISP: ""})
            continue
        for g, m in masks.items():
            v = x[m]
            row[g] = fmt_median_iqr(v, dec) if kind == "cont" else fmt_n_pct(int((v == 1).sum()), int(m.sum()))
        row[P_SURV] = fmt_p(_p_two(x[d["died"]], x[~d["died"]], kind))
        row[P_DISP] = fmt_p(_p_groups([x[d["group"] == g] for g in DISPOSITION_GROUPS], kind))
        row[P_SURV] = _p_mark(row[P_SURV], [row[g] for g in ("Died", "Survived")],
                              [rows[0][g] for g in ("Died", "Survived")], kind)
        row[P_DISP] = _p_mark(row[P_DISP], [row[g] for g in DISPOSITION_GROUPS],
                              [rows[0][g] for g in DISPOSITION_GROUPS], kind)
        rows.append(row)
    return pd.DataFrame(rows, columns=["Variable", *GROUP_COLS, P_SURV, P_DISP])


def missingness_table(d: pd.DataFrame, spec: list[tuple]) -> pd.DataFrame:
    """08b: for every continuous value of 08a and every SOFA component, the patients with no value,
    n (%) per group column. Yes / no rows have no missing values (no record = no)."""
    masks = group_masks(d)
    items, section = [], ""
    for col, label, kind, _ in spec:
        if kind == "section":
            section = label
        elif kind == "cont":
            items.append((section, col, label))
    for day, name in (("d1", "day 1"), ("d2", "day 2")):
        items += [(f"SOFA components, {name}", f"{c}_{day}", f"{SOFA_LABELS[c].capitalize()} component")
                  for c in SOFA_COMPONENTS]
    rows = []
    for section, col, label in items:
        miss = d[col].isna() if col in d else pd.Series(True, index=d.index)
        rows.append({"Section": section, "Value": label,
                     **{g: fmt_n_pct(int(miss[m].sum()), int(m.sum())) for g, m in masks.items()}})
    return pd.DataFrame(rows, columns=["Section", "Value", *GROUP_COLS])


# ----------------------------------------------------------------------------------------------
# Rows added after the mentor review (2026-12-12). Yes / no values are 1.0 / 0.0 per patient; a patient with no
# record is 0.0 ("no"); a value missing for everyone (NaN) means the site has no source, and 08a leaves the row empty.
# ----------------------------------------------------------------------------------------------

ERA_BINS = ((None, 2020, "Before 2020"), (2020, 2022, "2020–2021"), (2022, None, "2022 or later"))  # [lo, hi) years
ERA_COLS = ("era_before_2020", "era_2020_2021", "era_2022_on")
COMATOSE_BELOW = 6                    # first GCS motor below 6 = not following commands (comatose after arrest)
INOTROPES = ("dobutamine", "milrinone")
TEMP_RANGE_C = (30.0, 44.0)           # temperature study: clifpy's 32-44 °C with the floor lowered for cooling
FEVER_ABOVE_C = 37.7                  # TTM2 (temperature study): fever = a reading above 37.7 °C
FAHRENHEIT_LIKE = (86.0, 113.0)       # temp_c values in this range look like °F (notebook 08 note, never written)
# CLIF 2.1 code_status_category values that limit care (compared after strip + lower case): every DNR / DNAR, DNI
# and AND (allow natural death) order. Not: Full, Presume Full, Other.
LIMITATION_CODES = ("dnr", "dnar", "udnr", "dnr/dni", "dnar/dni", "dni_only", "and")


def _ids(ids) -> pd.Index:
    return pd.Index(pd.Series(list(ids), dtype=str).unique(), name="encounter_id")


def _start(t0: pd.DataFrame) -> pd.Series:
    """time_zero_dttm by encounter_id (text)."""
    return t0.assign(encounter_id=t0["encounter_id"].astype(str)).set_index("encounter_id")["time_zero_dttm"]


def yes_no(flag: pd.Series, source: pd.Series) -> pd.Series:
    """1.0 / 0.0 from a boolean flag; NaN for everyone when the source value is missing for everyone."""
    out = flag.fillna(False).astype(bool).astype(float)
    return out if source.notna().any() else pd.Series(np.nan, index=flag.index)


def era_flags(t0: pd.DataFrame, ids, tz: str = "UTC") -> pd.DataFrame:
    """One 1.0 / 0.0 column per ERA_BINS bin: the year of time zero in the site's time zone. The bins add up to every
    patient (notebook 01 gives every cohort patient a time zero), which the small-cell rules use."""
    ids = _ids(ids)
    year = pd.to_datetime(_start(t0).reindex(ids), utc=True).dt.tz_convert(tz).dt.year
    out = pd.DataFrame(index=ids)
    for col, (lo, hi, _) in zip(ERA_COLS, ERA_BINS):
        ok = year.notna()
        if lo is not None:
            ok &= year >= lo
        if hi is not None:
            ok &= year < hi
        out[col] = ok.astype(float)
    return out


def transfer_flag(types: pd.Series, ids) -> pd.Series:
    """1.0 when the admission type (utils.cohort.admission_types: the encounter's first hospitalization) is 'osh', a
    transfer from another hospital (time zero is then arrival at this hospital, not the first medical contact); 0.0 for
    another or a missing type; NaN for everyone when no patient has a type (the site lacks admission_type_category)."""
    ids = _ids(ids)
    t = types.set_axis(types.index.astype(str)).reindex(ids).astype("string").str.strip().str.lower()
    return yes_no(t == "osh", t).rename("transfer_in")


def inotrope_flag(med: pd.DataFrame, t0: pd.DataFrame, ids, end_h: float = 72) -> pd.Series:
    """1.0 / 0.0: a dobutamine or milrinone record charted from time zero to end_h h after it with a dose above 0 that
    is not a stop or not-given record (rate_zero_mask, the vasopressor rule of notebook 03). A yes / no needs no dose
    unit, so no record is dropped for its unit."""
    from utils.hemodynamics import rate_zero_mask
    ids = _ids(ids)
    m = med[med["med_category"].isin(INOTROPES) & med["admin_dttm"].notna()]
    m = m[((pd.to_numeric(m["med_dose"], errors="coerce") > 0) & ~rate_zero_mask(m)).to_numpy(bool)]
    enc = m["encounter_id"].astype(str)
    h = (m["admin_dttm"] - enc.map(_start(t0))).dt.total_seconds() / 3600
    hit = set(enc[((h >= 0) & (h < end_h)).to_numpy(bool)])
    return pd.Series(ids.isin(hit).astype(float), index=ids, name="inotrope_0_72")


def temperature_features(vitals: pd.DataFrame, t0: pd.DataFrame, ids) -> pd.DataFrame:
    """The temperature study's rules (vitals 'temp_c'; readings outside TEMP_RANGE_C left out, e.g. values charted
    in °F): temp_min_0_24 = lowest reading in hours 0-24 after time zero, temp_max_0_72 = highest in hours 0-72
    (missing without a reading), fever_0_72 = 1.0 when that highest reading is above FEVER_ABOVE_C (no reading = 0.0;
    NaN for everyone when no patient has a reading)."""
    ids = _ids(ids)
    v = vitals[(vitals["vital_category"] == "temp_c") & vitals["recorded_dttm"].notna()]
    value = pd.to_numeric(v["vital_value"], errors="coerce")
    v = v.assign(value=value, encounter_id=v["encounter_id"].astype(str))[value.between(*TEMP_RANGE_C).to_numpy(bool)]
    h = (v["recorded_dttm"] - v["encounter_id"].map(_start(t0))).dt.total_seconds() / 3600
    out = pd.DataFrame(index=ids)
    out["temp_min_0_24"] = v[((h >= 0) & (h < 24)).to_numpy(bool)].groupby("encounter_id")["value"].min().reindex(ids)
    out["temp_max_0_72"] = v[((h >= 0) & (h < 72)).to_numpy(bool)].groupby("encounter_id")["value"].max().reindex(ids)
    out["fever_0_72"] = yes_no(out["temp_max_0_72"] > FEVER_ABOVE_C, out["temp_max_0_72"])
    return out


def fahrenheit_share(vitals: pd.DataFrame) -> float | None:
    """Share of the temp_c readings in FAHRENHEIT_LIKE (look like °F; shown in notebook 08 only)."""
    value = pd.to_numeric(vitals.loc[vitals["vital_category"] == "temp_c", "vital_value"], errors="coerce").dropna()
    return float(value.between(*FAHRENHEIT_LIKE).mean()) if len(value) else None


def code_status_features(code_status: pd.DataFrame | None, cohort: pd.DataFrame, t0: pd.DataFrame,
                         end_h: float = 72) -> pd.DataFrame:
    """limit_stay / limit_72 (1.0 / 0.0): a limitation-of-care order (code_status_category in LIMITATION_CODES) with
    start_dttm from time zero to discharge / and less than end_h h after time zero (so limit_72 is a subset of
    limit_stay; a missing discharge time ends the stay at end_h h). Orders charted before time zero (e.g. in an
    earlier stay) are not counted. code_status: CLIF code_status (patient_id, start_dttm, code_status_category; keyed
    by patient: the cohort has one encounter per patient). Both NaN for everyone when the site has no such table or
    no cohort patient has any code status record."""
    c = cohort.assign(encounter_id=cohort["encounter_id"].astype(str), patient_id=cohort["patient_id"].astype(str))
    ids = _ids(c["encounter_id"])
    out = pd.DataFrame({"limit_72": np.nan, "limit_stay": np.nan}, index=ids)
    if code_status is None:
        return out
    cs = code_status.assign(patient_id=code_status["patient_id"].astype(str))
    cs = cs[cs["patient_id"].isin(set(c["patient_id"]))]
    if cs.empty:
        return out
    cs = cs[cs["code_status_category"].astype("string").str.strip().str.lower().isin(LIMITATION_CODES).to_numpy(bool)
            & cs["start_dttm"].notna().to_numpy(bool)]
    start = c["encounter_id"].map(_start(t0))
    win = pd.DataFrame({"encounter_id": c["encounter_id"], "patient_id": c["patient_id"], "t0": start,
                        "end": c["discharge_dttm"].where(c["discharge_dttm"].notna(), start + pd.to_timedelta(float(end_h), unit="h"))})
    m = cs.merge(win, on="patient_id")
    stay = (m["start_dttm"] >= m["t0"]) & (m["start_dttm"] <= m["end"])
    early = stay & ((m["start_dttm"] - m["t0"]).dt.total_seconds() < end_h * 3600)
    out["limit_stay"] = ids.isin(set(m.loc[stay.to_numpy(bool), "encounter_id"])).astype(float)
    out["limit_72"] = ids.isin(set(m.loc[early.to_numpy(bool), "encounter_id"])).astype(float)
    return out


def mentor_features(cohort: pd.DataFrame, t0: pd.DataFrame, types: pd.Series, med: pd.DataFrame,
                    temps: pd.DataFrame, code_status: pd.DataFrame | None) -> pd.DataFrame:
    """The added 08a values per patient (index encounter_id), for patient_frame(extra=...): transfer_in,
    inotrope_0_72, temp_min_0_24, temp_max_0_72, fever_0_72, limit_72, limit_stay. (Comatose and the year of time
    zero come from patient_frame.)"""
    ids = _ids(cohort["encounter_id"])
    return pd.concat([transfer_flag(types, ids), inotrope_flag(med, t0, ids), temperature_features(temps, t0, ids),
                      code_status_features(code_status, cohort, t0)], axis=1)


# ----------------------------------------------------------------------------------------------
# 08d (user request 2026-12-12): the cohort by the arrest code's present-on-admission flag. No chart review is
# possible, so the arrival picture tests whether patients whose arrest code is flagged NOT present on admission
# look like the out-of-hospital arrests (comatose on arrival, early vasopressors, high first lactate, low pH,
# short ED stay) or like arrests after admission. Reading agreed BEFORE the result: alike on arrival -> likely
# OHCA with a miscoded flag; less sick on arrival with later vasopressors -> likely arrests after admission.
# ----------------------------------------------------------------------------------------------

POA_GROUPS = {"yes": "Arrest code present on admission", "no": "Arrest code not present on admission",
              "missing": "Present-on-admission flag missing or no arrest code"}
P_POA = "P, present vs not present on admission"
POA_ITEMS = ("hours_arrival_to_icu", "vaso_before_icu", "first_vaso_hour", "gcs_total_first", "gcs_motor_first",
             "imv_d1", "lab_lactate_first", "lab_ph_arterial_first", "lab_lactate_d2", "lab_ph_arterial_d2",
             "sofa_noncv_d1")
OUTCOME_SECTION, DEATH_LABEL = "Outcome", "In-hospital death, n (%)"


def poa_table(d: pd.DataFrame, spec: list[tuple]) -> pd.DataFrame:
    """08d from patient_frame() with 'arrest_poa' (notebook 01: 'yes' / 'no' / 'missing'; empty = no arrest code):
    Variable | present | not present | [flag missing, only when some patient has no flag] | P (Mann-Whitney or
    chi-square, present vs not present). Rows: the arrival rows of 08a (POA_ITEMS, same labels and sections as 08a,
    so the small-cell rules can use 08a / 08b) and in-hospital death. A yes / no row with a hidden count (or under a
    hidden column total) shows "—" for its chi-square p (_p_mark)."""
    flag = (d["arrest_poa"] if "arrest_poa" in d else pd.Series(pd.NA, index=d.index)).astype("string").fillna("missing")
    flag = flag.where(flag.isin(["yes", "no"]), "missing")
    keys = ["yes", "no"] + (["missing"] if (flag == "missing").any() else [])
    masks = {POA_GROUPS[k]: (flag == k).to_numpy(bool) for k in keys}
    yes, no = POA_GROUPS["yes"], POA_GROUPS["no"]
    cols = list(masks)
    rows = [{"Variable": "N", **{c: fmt_count(int(m.sum())) for c, m in masks.items()}, P_POA: ""}]

    def add(x: pd.Series, label: str, kind: str, dec: int) -> None:
        row = {"Variable": label}
        for c, m in masks.items():
            v = x[m]
            row[c] = fmt_median_iqr(v, dec) if kind == "cont" else fmt_n_pct(int((v == 1).sum()), int(m.sum()))
        row[P_POA] = _p_mark(fmt_p(_p_two(x[masks[yes]], x[masks[no]], kind)), [row[yes], row[no]],
                             [rows[0][yes], rows[0][no]], kind)
        rows.append(row)

    section = None
    for col, label, kind, dec in spec:
        if kind == "section":
            section = label
        elif col in POA_ITEMS and col in d:
            if section is not None:
                rows.append({"Variable": section, **{c: "" for c in cols}, P_POA: ""})
                section = None
            add(d[col], label, kind, dec)
    rows.append({"Variable": OUTCOME_SECTION, **{c: "" for c in cols}, P_POA: ""})
    add(d["died"].astype(float), DEATH_LABEL, "bin", 0)
    return pd.DataFrame(rows, columns=["Variable", *cols, P_POA])
