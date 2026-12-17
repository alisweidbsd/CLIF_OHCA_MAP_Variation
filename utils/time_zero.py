"""Time zero for each cohort encounter (notebook 01; user decision 2026-12-11, as in the temperature study).

time_zero_rule "ed_or_first_vital" (default): time zero = ED arrival = whichever comes first of
  * the ED arrival timestamp: the earliest ADT in_dttm with location_category 'ed' in the encounter, and
  * the first physiologic vital sign (heart rate, SBP, DBP, MAP, SpO2, respiratory rate, temperature; not
    height / weight, which are often copied from an earlier visit with their old time) charted at most
    time_zero_vital_lookback_min minutes (60) before that timestamp. Registration often lags arrival.
    Vital signs charted earlier than the look-back do not move time zero.
"adt_ed": the ADT timestamp only. "icu_admission": the v1 definition, the first ADT in_dttm with
location_category 'icu' (ED arrival is still computed, for 01d and 08a).

Every cohort encounter has an ED row (cohort step 2) and an ICU stay (step 4). Cohort step 4b keeps
encounters whose first ICU admission is 0 to max_ed_to_icu_h (24) hours after the ED arrival time by the
rule (arrival_times; utils.cohort.build_cohort), so with an ED rule every patient is in the ICU within 24 h
of time zero.

Known limitation (code review 2026-12-12): the ED time is the EARLIEST ADT 'ed' row of the encounter. If a
site links an earlier, separate ED visit (sent home, then back hours later) to the same encounter with
hospitalization_joined_id, time zero is that earlier visit (step 4b still bounds it to 24 h before ICU
admission). CLIF 2.1 links only contiguous stays, so this should be rare; the last ED row before the ICU is
not used instead because one ED stay often has several ED rows (triage, ED bed moves).
Hours from arrival to ICU admission and the source of each time zero are reported in 01d.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.clif_io import connect, table_sql

PHYSIOLOGIC_VITALS = ("heart_rate", "sbp", "dbp", "map", "spo2", "respiratory_rate", "temp_c")
SOURCE_ED = "ED arrival time (ADT)"
SOURCE_VITAL = "first vital sign, charted before the ED arrival time"
SOURCE_ICU = "ICU admission (ADT)"


def first_location_time(adt: pd.DataFrame, location: str) -> pd.Series:
    """First in_dttm per encounter (index encounter_id, text) for one location_category; rows without a time
    are ignored."""
    a = adt[(adt["location_category"] == location) & adt["in_dttm"].notna()]
    return a.groupby(a["encounter_id"].astype(str))["in_dttm"].min()


def first_vitals_near_arrival(cfg, arrivals: pd.DataFrame, encounter_map: pd.DataFrame, lookback_min: float,
                              con=None) -> pd.Series:
    """First physiologic vital sign (non-missing value) per encounter (index encounter_id) charted at or
    after ED arrival - lookback_min, from all linked hospitalizations. arrivals: encounter_id,
    ed_arrival_dttm (UTC). Aggregated inside DuckDB (the vitals table is large)."""
    con = con or connect()
    emap = encounter_map[["hospitalization_id", "encounter_id"]].astype(str).merge(
        arrivals[["encounter_id", "ed_arrival_dttm"]].astype({"encounter_id": str}), on="encounter_id")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    con.register("_arrivals", pd.DataFrame({
        "hospitalization_id": emap["hospitalization_id"],
        "encounter_id": emap["encounter_id"],
        "cut_ms": ((emap["ed_arrival_dttm"] - epoch).dt.total_seconds() - 60 * lookback_min) * 1000,
    }))
    cats = ", ".join(f"'{c}'" for c in PHYSIOLOGIC_VITALS)
    vitals = table_sql(cfg, "vitals", ["hospitalization_id", "recorded_dttm", "vital_category", "vital_value"], con)
    out = con.execute(f"""
        SELECT a.encounter_id, min(epoch_ms(v.recorded_dttm)) AS first_ms
        FROM {vitals} v JOIN _arrivals a USING (hospitalization_id)
        WHERE v.vital_category IN ({cats}) AND v.vital_value IS NOT NULL AND v.recorded_dttm IS NOT NULL
          AND epoch_ms(v.recorded_dttm) >= a.cut_ms
        GROUP BY 1""").df()
    con.unregister("_arrivals")
    first = pd.to_datetime(out["first_ms"], unit="ms", utc=True)   # keep the UTC zone (no .values)
    first.index = pd.Index(out["encounter_id"].astype(str), name="encounter_id")
    return first.rename("first_vital_dttm")


def _arrival(ids, ed_arrival: pd.Series, first_vital: pd.Series | None, rule: str):
    """(index, ADT ED time, ED arrival by the rule, True where the first vital sign set it), aligned to ids."""
    idx = pd.Index(pd.Series(list(ids), dtype=str).unique(), name="encounter_id")
    ed = pd.to_datetime(ed_arrival.reindex(idx), utc=True)
    fv = (pd.to_datetime(first_vital.reindex(idx), utc=True) if first_vital is not None
          else pd.Series(pd.NaT, index=idx, dtype="datetime64[ns, UTC]"))
    use_vital = (fv.notna() & ed.notna() & (fv < ed)).to_numpy() if rule != "adt_ed" else np.zeros(len(idx), bool)
    return idx, ed, ed.where(~use_vital, fv), use_vital


def arrival_times(ids, ed_arrival: pd.Series, first_vital: pd.Series | None, rule: str) -> pd.Series:
    """ED arrival by the rule per encounter id (index encounter_id, UTC; NaT without an ADT ED time): the
    ADT ED time, or the first vital sign when it is earlier (unless rule == 'adt_ed'). Cohort step 4b counts
    the hours to ICU admission from it, so that ICU admission is within max_ed_to_icu_h of time zero."""
    idx, _, arrival, _ = _arrival(ids, ed_arrival, first_vital, rule)
    return arrival.rename("arrival_dttm")


def time_zero_table(ids, ed_arrival: pd.Series, icu_admission: pd.Series, first_vital: pd.Series | None,
                    rule: str) -> pd.DataFrame:
    """One row per encounter id: encounter_id, ed_arrival_dttm (ADT), arrival_dttm (ED arrival by the rule:
    the ADT time, or the first vital sign when it is earlier, unless rule == 'adt_ed'), icu_admission_dttm,
    time_zero_dttm, time_zero_source, arrival_source, hours_arrival_to_icu.
    first_vital must already respect the look-back (first_vitals_near_arrival)."""
    idx, ed, arrival, use_vital = _arrival(ids, ed_arrival, first_vital, rule)
    icu = pd.to_datetime(icu_admission.reindex(idx), utc=True)
    arrival_source = np.where(use_vital, SOURCE_VITAL, SOURCE_ED)
    if rule == "icu_admission":
        t0, source = icu, np.full(len(idx), SOURCE_ICU, dtype=object)
    else:
        t0, source = arrival, arrival_source
    out = pd.DataFrame({"ed_arrival_dttm": ed, "arrival_dttm": arrival, "icu_admission_dttm": icu,
                        "time_zero_dttm": t0, "time_zero_source": source, "arrival_source": arrival_source},
                       index=idx)
    out["hours_arrival_to_icu"] = (out["icu_admission_dttm"] - out["arrival_dttm"]).dt.total_seconds() / 3600
    return out.reset_index()


def time_zero_summary(t0: pd.DataFrame, rule: str, lookback_min: float, max_ed_to_icu_h: float | None) -> pd.DataFrame:
    """01d (raw counts; notebook 01 formats and protects them): the rule as run, patients per source of time
    zero (they add up to the cohort), and hours from ED arrival to ICU admission (median [IQR], mean (SD))."""
    from utils.outputs import fmt_median_iqr

    rule_text = {
        "ed_or_first_vital": ("ED arrival: the first ADT in_dttm with location_category 'ed', or the first physiologic "
                              f"vital sign charted up to {lookback_min:g} min before it, whichever is first"),
        "adt_ed": "ED arrival: the first ADT in_dttm with location_category 'ed'",
        "icu_admission": "ICU admission: the first ADT in_dttm with location_category 'icu' (v1 definition)",
    }[rule]
    step = ("none" if max_ed_to_icu_h is None
            else f"first ICU admission 0 to {max_ed_to_icu_h:g} h after ED arrival as defined for time zero (cohort step 4b, 01b)")
    rows = [{"Measure": "Time zero", "Patients": None, "Value": rule_text},
            {"Measure": "ICU admission rule", "Patients": None, "Value": step}]
    sources = [SOURCE_ICU] if rule == "icu_admission" else [SOURCE_ED, SOURCE_VITAL]
    for s in sources:
        rows.append({"Measure": f"Time zero = {s}", "Patients": int((t0["time_zero_source"] == s).sum()), "Value": None})
    h = t0["hours_arrival_to_icu"].dropna()
    rows.append({"Measure": "Hours from ED arrival to ICU admission, median [IQR]", "Patients": None,
                 "Value": fmt_median_iqr(h, 1)})
    rows.append({"Measure": "Hours from ED arrival to ICU admission, mean (SD)", "Patients": None,
                 "Value": f"{h.mean():.1f} ({h.std():.1f})" if len(h) >= 11 else "—"})
    return pd.DataFrame(rows)


def icu_band(t0: pd.DataFrame) -> tuple[float, float, float] | None:
    """(25th, 50th, 75th centile) of hours from time zero to ICU admission, for the shaded band of the
    trajectory figures (06d, 06e); None with fewer than 11 patients or when time zero is ICU admission."""
    h = ((t0["icu_admission_dttm"] - t0["time_zero_dttm"]).dt.total_seconds() / 3600).dropna()
    if len(h) < 11 or (h.abs() < 1e-9).all():
        return None
    q1, med, q3 = np.percentile(h, [25, 50, 75])
    return float(q1), float(med), float(q3)
