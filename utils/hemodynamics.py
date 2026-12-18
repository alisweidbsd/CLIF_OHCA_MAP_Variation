"""Hourly MAP and vasopressor dose (NEE) in the first 72 h after time zero (notebook 03).

Ported from the original pipeline (python/03_map_nee_extraction.py, 2026-11-05). Every bug fix
recorded there (docs known_issues #1, #2, #5-#12) is kept and marked with its number below; read
those notes before changing anything here. Every function is keyed by encounter_id (linked
hospitalizations, notebook 01).

Time zero (notebook 01, utils/time_zero.py; user decision 2026-12-11) = ED arrival: the first ADT in_dttm
with location_category 'ed' in the encounter, or the first vital sign charted up to 60 min before it. v1
used ICU admission (time_zero_rule "icu_admission"). The functions below take the `time_zero` frame
(encounter_id, time_zero_dttm). Hour bins: hour h covers [h, h + 1) hours after time zero, h = 0..71.

MAP (mmHg), per patient-hour:
  * measured: vital_category 'map', except records whose vital_name matches the site setting
    map_exclude_name_regex (in the original data: ventilator mean AIRWAY pressure charted as 'map', #9);
  * derived: (SBP + 2 x DBP) / 3 from SBP and DBP charted at the same time and site, SBP > DBP (#10);
  * both must lie in map_range_mmhg (20-180); an hour with any measured MAP uses measured only;
  * the hourly value is the mean of that hour's readings; `map_source` says which source.

NEE (norepinephrine equivalent, mcg/kg/min; Goradia et al. 2021), per patient-hour, at the START
of the hour = norepinephrine + epinephrine + phenylephrine / 10 + dopamine / 100 + vasopressin x 2.5
(vasopressin in units/min):
  * each drug's last charted rate is carried forward (merge_asof backward); records with
    mar_action_category 'stop', or a mar_action_group other than 'administered', mean rate 0 (#11:
    in CLIF only 'administered' means given; notebook 03 warns when many records of a drug have
    the group 'other'). Kit change: these rate-0 records are kept whatever their dose and unit (a
    'stop' charted without a unit used to be dropped by the unit check, so the last rate ran on to
    discharge), and both columns are compared after strip + lower case;
  * dose units (#8; kit change, study decision 2026-12-10 on open question F): spellings are
    cleaned with clifpy's naming rules first (clean_unit: 'ug/kg/minute' -> 'mcg/kg/min',
    'Units/Hour' -> 'u/hr'), then converted to mcg/kg/min (catecholamines) or units/min
    (vasopressin): amount mcg / mg / ng (u / mu for vasopressin), per min or per hour, with or
    without /kg (or /lb). A catecholamine dose charted WITHOUT /kg (e.g. norepinephrine or
    phenylephrine in mcg/min) is divided by the patient's weight, and a vasopressin dose charted
    per kg is multiplied by it. The weight, as clifpy does, is the latest vitals 'weight_kg' at or
    before the dose, else the first of the encounter, within WEIGHT_RANGE_KG; without one the dose
    is dropped and counted. The original analysis dropped every unit other than mcg/kg/min
    (catecholamines) and units/min or units/hour (vasopressin). Other units (e.g. mL/hr) are
    dropped and counted;
  * drug-specific plausibility caps (#2), applied after conversion; negative doses and records
    without a time are dropped too; several records at the same admin_dttm -> the highest rate
    (#12, open question E: a 'stop' charted at the same time as a new rate therefore loses to the
    rate);
  * hours starting at or after discharge/death are missing, not carried forward (#11);
  * optional nee_max_carry_forward_h: a rate older than this counts as 0 (None = no limit, as run).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.cohort import VASOPRESSOR_CATEGORIES

WINDOW_HOURS = 72
# Drug-specific plausibility caps (mcg/kg/min; vasopressin units/min after conversion). #2
RATE_CAPS = {"norepinephrine": 5, "epinephrine": 5, "phenylephrine": 15, "dopamine": 50, "vasopressin": 0.1,
             "dobutamine": 40}   # dobutamine: SOFA cardiovascular score only (notebook 08)
CATECHOLAMINE_UNIT, VASOPRESSIN_UNIT = "mcg/kg/min", "u/min"   # NEE input units
# Dose units after clean_unit(): amount, optional weight, time. #8 (kit: converted, see above)
_DOSE_UNIT = r"^(?P<amount>mcg|mg|ng|u|mu)(?P<per_weight>/kg|/lb)?/(?P<time>min|hr)$"
AMOUNT_FACTORS = {"mcg": 1.0, "mg": 1000.0, "ng": 0.001, "u": 1.0, "mu": 0.001}   # to mcg, or to units
CATECHOLAMINE_AMOUNTS, VASOPRESSIN_AMOUNTS = ("mcg", "mg", "ng"), ("u", "mu")
TIME_FACTORS = {"min": 1.0, "hr": 1 / 60}                                          # to per minute
KG_PER_LB = 2.20462                                                                # dose per lb x this = per kg
WEIGHT_RANGE_KG = (30, 300)       # plausible weights (clifpy's lower limit; data errors above 300 kg)
NEE_WEIGHTS = {"norepinephrine": 1.0, "epinephrine": 1.0, "phenylephrine": 0.1, "dopamine": 0.01, "vasopressin": 2.5}
# A drug with more than this share of its dose records dropped (unit or no weight), or of its
# records in mar_action_group 'other' (counted as rate 0), gets a warning in notebook 03.
UNIT_DROP_WARN_SHARE = 0.10
GROUP_OTHER_WARN_SHARE = 0.10

# clifpy's unit naming rules (clifpy.utils.unit_converter.UNIT_NAMING_VARIANTS), applied in the
# same order after lower case and removing spaces: 'Units/Hour' -> 'u/hr', 'ug/kg/minute' -> 'mcg/kg/min'.
_UNIT_NAMING = [("/hr", r"/h(r|our)?$"), ("/min", r"/m(in|inute)?$"), ("u", r"u(nits|nit)?"), ("m", r"milli-?"),
                ("l", r"l(iters|itres|itre|iter)?"), ("mcg", r"^(u|µ|μ)g"), ("g", r"^g(rams|ram)?")]


def clean_unit(units: pd.Series) -> pd.Series:
    """Dose units in clifpy's clean spelling (lower case, no spaces, clifpy's naming rules)."""
    s = units.astype("string").str.lower().str.replace(r"\s+", "", regex=True)
    for repl, pattern in _UNIT_NAMING:
        s = s.str.replace(pattern, repl, regex=True)
    return s


def norm_text(values: pd.Series) -> pd.Series:
    """Category text compared after strip + lower case ('Stop ' -> 'stop'); missing stays missing."""
    return values.astype("string").str.strip().str.lower()


def to_us_utc(series: pd.Series) -> pd.Series:
    """Microsecond-precision UTC datetimes, from tz-aware or tz-naive input (#5, #7)."""
    if series.dt.tz is None:
        series = series.dt.tz_localize("UTC")
    return series.astype("datetime64[us, UTC]")


def icu_admission(adt: pd.DataFrame) -> pd.DataFrame:
    """encounter_id, icu_admission_dttm (first ICU in_dttm). ICU rows without an in_dttm are
    ignored; an encounter with none left has no ICU admission time (05a counts it as invalid)."""
    a = adt[(adt["location_category"] == "icu") & adt["in_dttm"].notna()].copy()
    a["encounter_id"] = a["encounter_id"].astype(str)
    return (a.groupby("encounter_id")["in_dttm"].min().reset_index()
            .rename(columns={"in_dttm": "icu_admission_dttm"}))


def _t0(t0: pd.DataFrame) -> pd.DataFrame:
    """encounter_id (text), time_zero_dttm: the time-zero frame of notebook 01, rows with a time zero only."""
    return (t0.loc[t0["time_zero_dttm"].notna(), ["encounter_id", "time_zero_dttm"]]
            .astype({"encounter_id": str}))


def map_readings(vitals: pd.DataFrame, t0: pd.DataFrame, exclude_name_regex: str,
                 map_range=(20, 180), counts: dict | None = None) -> pd.DataFrame:
    """Every MAP reading used, at any time of the stay, by the rules in the module docstring: measured
    (vital_category 'map', name exclusion), or derived from SBP / DBP charted together; in map_range; a
    derived reading is dropped in any hour bin (from time zero) that has a measured one. Columns:
    encounter_id, recorded_dttm, vital_value, map_source, time_zero_dttm, hours (after time zero), hour_bin.
    Notebook 03 bins hours 0-71 (hourly_map); notebook 08 takes the lowest reading in its SOFA windows, so
    both use the same MAP (review of the first real run, 2026-12-12: SOFA used measured MAP only). counts
    (optional) receives the record counts of 03a."""
    counts = {} if counts is None else counts
    bp = vitals[vitals["vital_category"].isin(["map", "sbp", "dbp"])].copy()
    bp["encounter_id"] = bp["encounter_id"].astype(str)
    has_site = "meas_site_name" in bp.columns and bp["meas_site_name"].notna().any()

    measured = bp[bp["vital_category"] == "map"]
    counts["map_records"] = len(measured)
    if "vital_name" in measured.columns:   # #9: ventilator airway pressure is not blood pressure
        is_vent = measured["vital_name"].fillna("").str.contains(exclude_name_regex, case=False, regex=True)
        counts["map_records_excluded_by_name"] = int(is_vent.sum())
        measured = measured[~is_vent]
    measured = measured[["encounter_id", "recorded_dttm", "vital_value"]].assign(map_source="measured")

    keys = ["encounter_id", "recorded_dttm"] + (["meas_site_name"] if has_site else [])
    sbp = bp[bp["vital_category"] == "sbp"][keys + ["vital_value"]]
    dbp = bp[bp["vital_category"] == "dbp"][keys + ["vital_value"]]
    if has_site:   # pair readings from the same site; a missing site pairs with a missing site
        sbp = sbp.assign(meas_site_name=sbp["meas_site_name"].fillna(""))
        dbp = dbp.assign(meas_site_name=dbp["meas_site_name"].fillna(""))
    pairs = sbp.merge(dbp, on=keys, suffixes=("_sbp", "_dbp"))
    pairs = pairs[pairs["vital_value_sbp"] > pairs["vital_value_dbp"]]
    counts["sbp_dbp_pairs"] = len(pairs)
    pairs = pairs.assign(vital_value=(pairs["vital_value_sbp"] + 2 * pairs["vital_value_dbp"]) / 3)
    derived = (pairs.groupby(["encounter_id", "recorded_dttm"], as_index=False)["vital_value"].mean()
               .assign(map_source="derived"))

    readings = pd.concat([measured, derived], ignore_index=True)
    in_range = readings["vital_value"].between(*map_range)   # removes data-entry artifacts
    counts["readings_out_of_range"] = int((~in_range).sum())
    readings = readings[in_range].merge(_t0(t0), on="encounter_id", how="inner")
    readings["hours"] = (readings["recorded_dttm"] - readings["time_zero_dttm"]).dt.total_seconds() / 3600
    readings = readings[readings["hours"].notna()].copy()
    readings["hour_bin"] = np.floor(readings["hours"]).astype(int)

    # Measured MAP wins: drop derived readings in any hour that has a measured one
    m_hours = readings.loc[readings["map_source"] == "measured", ["encounter_id", "hour_bin"]].drop_duplicates()
    readings = readings.merge(m_hours.assign(_has_measured=True), on=["encounter_id", "hour_bin"], how="left")
    readings = readings[(readings["map_source"] == "measured") | readings["_has_measured"].isna()]
    return readings.drop(columns="_has_measured")


def hourly_map(vitals: pd.DataFrame, t0: pd.DataFrame, exclude_name_regex: str,
               map_range=(20, 180), window_hours: int = WINDOW_HOURS) -> tuple[pd.DataFrame, dict]:
    """Hourly MAP (encounter_id, hour_bin, map_mean, map_source, first_reading_h) and record counts for 03a."""
    counts = {}
    readings = map_readings(vitals, t0, exclude_name_regex, map_range, counts)
    readings = readings[(readings["hours"] >= 0) & (readings["hours"] < window_hours)]

    # first_reading_h: hours after time zero of the hour's earliest reading used (08a "MAP value before ICU
    # admission" compares it with the ICU admission time; the hour itself may straddle the admission).
    out = (readings.groupby(["encounter_id", "hour_bin"])
           .agg(map_mean=("vital_value", "mean"), map_source=("map_source", "first"),
                first_reading_h=("hours", "min")).reset_index())
    src = out["map_source"].value_counts()
    counts["patient_hours_measured"] = int(src.get("measured", 0))
    counts["patient_hours_derived"] = int(src.get("derived", 0))
    return out, counts


def rate_zero_mask(med: pd.DataFrame) -> pd.Series:
    """Records that mean 'not running' (#11): mar_action_category 'stop', or a mar_action_group other
    than 'administered' (the original rule, kept by study decision 2026-12-10: in CLIF only
    'administered' means given). A missing group is not treated as 'not given'. Compared after
    strip + lower case."""
    zero = (norm_text(med["mar_action_category"]) == "stop").fillna(False)
    if "mar_action_group" in med.columns:
        group = norm_text(med["mar_action_group"])
        zero |= (group.notna() & (group != "administered")).fillna(False)
    return zero.astype(bool)


def dose_conversion(med: pd.DataFrame) -> pd.DataFrame:
    """For each record (#8, kit conversion): factor (dose x factor = NEE unit, before any weight
    step), weight_step ('' none, 'divide' by kg, 'multiply' by kg) and supported (False = a unit
    notebook 03 cannot use). Catecholamines -> mcg/kg/min, vasopressin -> units/min."""
    parts = clean_unit(med["med_dose_unit"]).str.extract(_DOSE_UNIT)
    is_vaso = (med["med_category"] == "vasopressin").to_numpy()
    amount, per_weight, time = parts["amount"], parts["per_weight"].fillna(""), parts["time"]
    right_amount = np.where(is_vaso, amount.isin(VASOPRESSIN_AMOUNTS), amount.isin(CATECHOLAMINE_AMOUNTS))
    supported = pd.Series(right_amount, index=med.index) & time.notna()
    factor = amount.map(AMOUNT_FACTORS).astype(float) * time.map(TIME_FACTORS).astype(float)
    factor = factor * np.where(per_weight == "/lb", KG_PER_LB, 1.0)
    weighted = per_weight != ""
    step = np.where(is_vaso, np.where(weighted, "multiply", ""), np.where(weighted, "", "divide"))
    return pd.DataFrame({"factor": factor.where(supported), "weight_step": np.where(supported, step, ""),
                         "supported": supported.fillna(False).astype(bool)}, index=med.index)


def unit_supported(med: pd.DataFrame) -> pd.Series:
    """Dose records whose (cleaned) unit notebook 03 can use (#8), with or without a weight step."""
    return dose_conversion(med)["supported"]


def needs_weight(med: pd.DataFrame) -> pd.Series:
    """Dose records that need the patient's weight (charted without /kg, or vasopressin per kg)."""
    return dose_conversion(med)["weight_step"] != ""


def clean_weights(vitals: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Plausible weights (vitals 'weight_kg' within WEIGHT_RANGE_KG, with a time): encounter_id,
    recorded_dttm, weight_kg; and counts for 03a."""
    w = vitals[(vitals["vital_category"] == "weight_kg") & vitals["recorded_dttm"].notna()]
    ok = pd.to_numeric(w["vital_value"], errors="coerce").between(*WEIGHT_RANGE_KG)
    out = (w[ok].rename(columns={"vital_value": "weight_kg"})[["encounter_id", "recorded_dttm", "weight_kg"]]
           .astype({"encounter_id": str, "weight_kg": float}))
    return out.reset_index(drop=True), {"weight_records": len(w), "weight_out_of_range": int((~ok).sum())}


def lookup_weight(ev: pd.DataFrame, weights: pd.DataFrame | None) -> pd.Series:
    """Weight (kg) for each record, as clifpy does: the latest weight at or before admin_dttm in the
    encounter, else the encounter's first weight (documentation lag). NaN if the encounter has none.
    Several weights charted at the same time: their average, so a re-run gives the same weight whatever
    the order in which the database returns the rows."""
    out = pd.Series(np.nan, index=ev.index)
    if weights is None or weights.empty or ev.empty:
        return out
    w = (weights.assign(encounter_id=weights["encounter_id"].astype(str),
                        recorded_dttm=to_us_utc(weights["recorded_dttm"]))
         .groupby(["encounter_id", "recorded_dttm"], as_index=False)["weight_kg"].mean()
         .sort_values(["recorded_dttm", "encounter_id"], kind="stable"))
    left = pd.DataFrame({"encounter_id": ev["encounter_id"].astype(str), "admin_dttm": to_us_utc(ev["admin_dttm"]),
                         "_row": ev.index}).sort_values("admin_dttm")
    m = pd.merge_asof(left, w[["encounter_id", "recorded_dttm", "weight_kg"]], left_on="admin_dttm",
                      right_on="recorded_dttm", by="encounter_id", direction="backward")
    first = w.groupby("encounter_id")["weight_kg"].first()
    m["weight_kg"] = m["weight_kg"].fillna(m["encounter_id"].map(first))
    return pd.Series(m["weight_kg"].to_numpy(), index=m["_row"].to_numpy()).reindex(ev.index)


def pressor_events(med: pd.DataFrame, weights: pd.DataFrame | None = None,
                   categories=VASOPRESSOR_CATEGORIES) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Clean vasopressor records: (events, counts, dropped units table).

    Order: (1) drop records without admin_dttm; (2) rate-0 records ('stop' / not administered, #11)
    are kept as 0 whatever their dose or unit; (3) other records need a unit notebook 03 can convert
    (#8) and, when the unit needs it, a weight (`weights`, from clean_weights); (4) a dose of 0 or
    more and at most the cap after conversion (#2); (5) several records at the same admin_dttm ->
    the highest rate (#12).

    events: encounter_id, med_category, admin_dttm, rate_value (rate 0 = not running), sorted.
    dropped units table: med_category, med_dose_unit, records (dose records with an unsupported unit).
    categories: the drugs to clean (default: the five NEE vasopressors; notebook 08 adds dobutamine for SOFA).
    """
    ev = med[med["med_category"].isin(list(categories))].copy()
    ev["encounter_id"] = ev["encounter_id"].astype(str)
    counts = {"pressor_records": len(ev)}
    no_time = ev["admin_dttm"].isna()
    counts["records_no_time"] = int(no_time.sum())
    ev = ev[~no_time]
    other = pd.Series(False, index=ev.index)
    if "mar_action_group" in ev.columns:
        other = (norm_text(ev["mar_action_group"]) == "other").fillna(False).astype(bool)
    counts["group_other_share_by_drug"] = other.groupby(ev["med_category"]).mean().to_dict()

    zero = rate_zero_mask(ev)
    counts["records_rate_zero"] = int(zero.sum())
    conv = dose_conversion(ev)
    unsupported = ~zero & ~conv["supported"]
    dropped = (ev[unsupported].groupby(["med_category", "med_dose_unit"], dropna=False).size()
               .rename("records").reset_index())
    counts["records_unsupported_unit"] = int(unsupported.sum())

    weighed = ~zero & conv["supported"] & (conv["weight_step"] != "")
    weight = lookup_weight(ev[weighed], weights).reindex(ev.index)
    no_weight = weighed & weight.isna()
    counts["records_no_weight"] = int(no_weight.sum())
    counts["records_converted_with_weight"] = int((weighed & ~no_weight).sum())
    lost = unsupported | no_weight
    counts["unit_drop_share_by_drug"] = lost.groupby(ev["med_category"]).mean().to_dict()
    keep = ~lost
    ev, zero, conv, weight = ev[keep].copy(), zero[keep], conv[keep], weight[keep]

    dose = pd.to_numeric(ev["med_dose"], errors="coerce").astype(float) * conv["factor"]
    dose = np.where(conv["weight_step"] == "divide", dose / weight,
                    np.where(conv["weight_step"] == "multiply", dose * weight, dose))
    ev["rate_value"] = np.where(zero, 0.0, dose)
    ev = ev[["encounter_id", "med_category", "admin_dttm", "rate_value"]]

    # #2: at most the cap; a missing or negative dose fails too (rate-0 records always pass).
    ok = (ev["rate_value"] >= 0) & (ev["rate_value"] <= ev["med_category"].map(RATE_CAPS))
    counts["records_above_cap_or_missing"] = int((~ok).sum())
    ev = ev[ok]
    # Several records for the same patient, drug and admin_dttm: keep the highest rate (#12).
    n_before = len(ev)
    ev = ev.groupby(["encounter_id", "med_category", "admin_dttm"], as_index=False)["rate_value"].max()
    counts["records_same_time_collapsed"] = n_before - len(ev)
    counts["records_used"] = len(ev)
    return ev.sort_values(["encounter_id", "med_category", "admin_dttm"]).reset_index(drop=True), counts, dropped


def hourly_nee(cohort: pd.DataFrame, t0: pd.DataFrame, events: pd.DataFrame,
               window_hours: int = WINDOW_HOURS, max_carry_forward_h: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Hourly drug rates and NEE at the start of each hour (encounter_id, hour_bin, <drugs>, nee).

    Hours starting at or after discharge/death are missing (#11). With max_carry_forward_h, a rate
    charted more than that many hours before the hour counts as 0 (open question C).
    """
    grid = cohort[["encounter_id", "discharge_dttm"]].astype({"encounter_id": str})
    grid = grid.merge(pd.DataFrame({"hour_bin": range(window_hours)}), how="cross")
    grid = grid.merge(_t0(t0), on="encounter_id", how="inner")
    grid["query_dttm"] = grid["time_zero_dttm"] + pd.to_timedelta(grid["hour_bin"], unit="h")
    grid = grid.sort_values("query_dttm").reset_index(drop=True)
    grid["query_dttm"] = to_us_utc(grid["query_dttm"])              # #5: identical key dtypes
    events = events.copy()
    events["admin_dttm"] = to_us_utc(events["admin_dttm"])
    tolerance = pd.to_timedelta(float(max_carry_forward_h), unit="h") if max_carry_forward_h else None

    rates = grid[["encounter_id", "hour_bin", "query_dttm"]].copy()
    for drug in VASOPRESSOR_CATEGORIES:
        d = events[events["med_category"] == drug].sort_values("admin_dttm")
        merged = pd.merge_asof(grid, d, left_on="query_dttm", right_on="admin_dttm",
                               by="encounter_id", direction="backward", tolerance=tolerance)
        # .values (positional), NOT the bare Series: index alignment silently scrambles values (#1)
        rates[drug] = merged["rate_value"].fillna(0).values
    # Written out exactly as in the original run (x / 10 and x * 0.1 can differ in the last digit).
    rates["nee"] = (rates["norepinephrine"] + rates["epinephrine"] + rates["phenylephrine"] / 10
                    + rates["dopamine"] / 100 + rates["vasopressin"] * 2.5)

    ended = (grid["query_dttm"] >= to_us_utc(grid["discharge_dttm"])).values   # missing discharge -> kept
    rates.loc[ended, VASOPRESSOR_CATEGORIES + ["nee"]] = np.nan
    counts = {"patient_hours_after_discharge": int(ended.sum()),
              "patient_hours_nee_positive": int((rates["nee"] > 0).sum())}
    return rates.drop(columns="query_dttm"), counts


def nee_summary(rates: pd.DataFrame) -> pd.DataFrame:
    """Per patient: mean_nee_72h and peak_nee_72h over in-hospital hours (missing if none)."""
    return rates.groupby("encounter_id")["nee"].agg(mean_nee_72h="mean", peak_nee_72h="max").reset_index()


def carry_forward_ages(cohort: pd.DataFrame, t0: pd.DataFrame, events: pd.DataFrame,
                       window_hours: int = WINDOW_HOURS) -> pd.DataFrame:
    """For D1f (open question C): every in-hospital patient-hour x drug whose carried-forward rate is
    > 0, with the age (hours) of the record that rate comes from. Same grid and merge as hourly_nee
    with no carry-forward limit: encounter_id, hour_bin, med_category, age_h."""
    grid = cohort[["encounter_id", "discharge_dttm"]].astype({"encounter_id": str})
    grid = grid.merge(pd.DataFrame({"hour_bin": range(window_hours)}), how="cross")
    grid = grid.merge(_t0(t0), on="encounter_id", how="inner")
    grid["query_dttm"] = to_us_utc(grid["time_zero_dttm"] + pd.to_timedelta(grid["hour_bin"], unit="h"))
    grid = grid[grid["discharge_dttm"].isna() | (grid["query_dttm"] < to_us_utc(grid["discharge_dttm"]))]
    grid = grid.sort_values("query_dttm").reset_index(drop=True)
    events = events.assign(admin_dttm=to_us_utc(events["admin_dttm"]))
    out = []
    for drug in VASOPRESSOR_CATEGORIES:
        d = events[events["med_category"] == drug].sort_values("admin_dttm")
        m = pd.merge_asof(grid[["encounter_id", "hour_bin", "query_dttm"]], d, left_on="query_dttm",
                          right_on="admin_dttm", by="encounter_id", direction="backward")
        m = m[m["rate_value"] > 0]
        out.append(pd.DataFrame({"encounter_id": m["encounter_id"].values, "hour_bin": m["hour_bin"].values,
                                 "med_category": drug,
                                 "age_h": ((m["query_dttm"] - m["admin_dttm"]).dt.total_seconds() / 3600).values}))
    return pd.concat(out, ignore_index=True)
