import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="03 · Hourly MAP and NEE")

with app.setup:
    import marimo as mo
    import pandas as pd

    from utils.clif_io import (
        OPTIONAL_COLUMNS,
        REQUIRED_COLUMNS,
        connect,
        read_encounter_table,
        read_intermediate,
        write_intermediate,
    )
    from utils.cohort import VASOPRESSOR_CATEGORIES
    from utils.config import load_config
    from utils.hemodynamics import (
        GROUP_OTHER_WARN_SHARE,
        UNIT_DROP_WARN_SHARE,
        WEIGHT_RANGE_KG,
        clean_weights,
        hourly_map,
        hourly_nee,
        pressor_events,
    )
    from utils.outputs import fmt_count, published_tables, stop_note, synthetic_banner, update_manifest, write_tables


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 03 · Hourly MAP and vasopressor dose (NEE), first 72 h after time zero (ED arrival)

    **Purpose.** For every cohort encounter (its linked hospitalizations together), build one value
    per hour for hours 0–71 after time zero (hour *h* = [h, h + 1) h). Time zero = ED arrival
    (notebook 01, 01d), so the ED hours before ICU admission are included: MAP charted and
    vasopressors started in the ED count.

    * **MAP** (mmHg): the hour's mean of measured MAP (`vital_category 'map'`, minus records whose
      `vital_name` matches `map_exclude_name_regex`, e.g. ventilator mean airway pressure, #9).
      Where an hour has no measured MAP: (SBP + 2 × DBP) / 3 from SBP / DBP charted at the same
      time and site (#10). Both must lie in `map_range_mmhg` (20–180).
    * **NEE** (mcg/kg/min, Goradia 2021) at the start of each hour: norepinephrine + epinephrine +
      phenylephrine / 10 + dopamine / 100 + vasopressin (units/min) × 2.5. The last charted rate of
      each drug is carried forward; 'stop' / not-administered records mean 0 (#11) whatever their
      unit (kit fix); hours at or after discharge are missing.
    * **Dose units** (study decision 2026-12-10): spellings are cleaned with clifpy's rules first
      ('ug/kg/min' = 'mcg/kg/min', 'u/hr' = 'units/hour'), then converted (mg, ng, per hour …).
      A catecholamine charted without /kg (e.g. norepinephrine or phenylephrine in mcg/min) is
      divided by the patient's weight: the latest vitals `weight_kg` (30–300 kg) at or before the
      dose, else the encounter's first, as clifpy does. Doses in other units (e.g. mL/hr), or
      without a weight, are dropped and counted. A warning shows when more than 10% of a drug's
      records are dropped, or have `mar_action_group` 'other' (counted as rate 0, #11).

    Every rule and bug fix is described in `utils/hemodynamics.py` with its known-issue number.

    **Kit change.** The window is hours 0–71 (the original run also kept readings at exactly 72 h, so
    a burden could exceed 100%).

    **Inputs.** `intermediate/cohort.parquet`, `encounter_map.parquet`, `time_zero.parquet` (01); CLIF
    `vitals`, `medication_admin_continuous`.

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `03a_extraction_counts.csv` | records read, dropped and used (records, patient-hours, patients) |
    | `intermediate/hourly_map, hourly_nee, pressor_events .parquet` | patient-level (**local only**) |
    """)
    return


@app.cell
def _():
    cfg = load_config()
    con = connect()
    synthetic_banner(cfg)
    return cfg, con


@app.cell
def _(cfg, con):
    cohort = read_intermediate(cfg, "cohort")
    encounter_map = read_intermediate(cfg, "encounter_map")
    t0 = read_intermediate(cfg, "time_zero")   # notebook 01: ED arrival (or ICU admission, v1 rule)
    return cohort, encounter_map, t0


@app.cell
def _(cfg, con, encounter_map, t0):
    _vitals = read_encounter_table(cfg, "vitals", REQUIRED_COLUMNS["vitals"], encounter_map,
                                   optional_columns=OPTIONAL_COLUMNS["vitals"],
                                   where="vital_category IN ('map', 'sbp', 'dbp', 'weight_kg')", con=con)
    hmap, map_counts = hourly_map(_vitals, t0, cfg.map_exclude_name_regex, cfg.map_range_mmhg, cfg.window_hours)
    _ = write_intermediate(cfg, hmap, "hourly_map")
    weights, weight_counts = clean_weights(_vitals)   # for doses charted without /kg
    return hmap, map_counts, weight_counts, weights


@app.cell
def _(cfg, cohort, con, encounter_map, t0, weights):
    _drugs = ", ".join(f"'{d}'" for d in VASOPRESSOR_CATEGORIES)
    _med = read_encounter_table(cfg, "medication_admin_continuous", REQUIRED_COLUMNS["medication_admin_continuous"],
                                encounter_map, optional_columns=OPTIONAL_COLUMNS["medication_admin_continuous"],
                                where=f"med_category IN ({_drugs})", con=con)
    _events, pressor_counts, _dropped = pressor_events(_med, weights)
    hnee, nee_counts = hourly_nee(cohort, t0, _events, cfg.window_hours, cfg.nee_max_carry_forward_h)
    _ = write_intermediate(cfg, hnee, "hourly_nee")
    _ = write_intermediate(cfg, _events, "pressor_events")   # 09: carry-forward-cap sensitivity analysis
    # Loud warnings (not stops) when a drug loses many dose records (unit or no weight), or has many
    # records in mar_action_group 'other', which count as rate 0 (#11). Shown here only.
    _notes = []
    _many = sorted(d for d, s in pressor_counts["unit_drop_share_by_drug"].items() if s > UNIT_DROP_WARN_SHARE)
    if _many:
        _notes.append(f"more than {UNIT_DROP_WARN_SHARE:.0%} of the dose records of {', '.join(_many)} have a dose "
                      "unit notebook 03 cannot use, or need a weight the patient does not have, so those doses are "
                      "left out of NEE (see D1c)")
    _other = sorted(d for d, s in pressor_counts["group_other_share_by_drug"].items() if s > GROUP_OTHER_WARN_SHARE)
    if _other:
        _notes.append(f"more than {GROUP_OTHER_WARN_SHARE:.0%} of the records of {', '.join(_other)} have "
                      "mar_action_group 'other', which counts as rate 0 (see D1d; if these are running infusions, "
                      "the site's MAR mapping should put them in 'administered')")
    pressor_note = (stop_note("**Check before sharing:** " + "; ".join(_notes) + ". Tell the coordinating center.")
                    if _notes else mo.md(""))
    pressor_note
    return hnee, nee_counts, pressor_counts


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 03a · Extraction counts
    Records and patient-hours are counts of measurements, not of people (CLIF small-cell rule
    applied all the same: 1–10 shows as "—"). Notebook D1 breaks these down further.
    """)
    return


@app.cell
def _(cfg, hmap, hnee, map_counts, nee_counts, pressor_counts, weight_counts):
    _w = f"0–{cfg.window_hours} h"
    _rows = [
        ("MAP records (vital_category 'map') for the cohort", map_counts["map_records"], "records"),
        ("… excluded by the vital_name rule (not blood pressure)", map_counts.get("map_records_excluded_by_name"), "records"),
        ("SBP / DBP pairs charted together (for derived MAP)", map_counts["sbp_dbp_pairs"], "records"),
        (f"MAP readings outside {cfg.map_range_mmhg[0]:g}–{cfg.map_range_mmhg[1]:g} mmHg (dropped)",
         map_counts["readings_out_of_range"], "readings"),
        (f"Patient-hours with measured MAP ({_w})", map_counts["patient_hours_measured"], "patient-hours"),
        (f"Patient-hours with derived MAP only ({_w})", map_counts["patient_hours_derived"], "patient-hours"),
        (f"Patients with at least one MAP hour ({_w})", hmap["encounter_id"].nunique(), "patients"),
        ("Weight records (vital_category 'weight_kg') for the cohort", weight_counts["weight_records"], "records"),
        (f"… outside {WEIGHT_RANGE_KG[0]}–{WEIGHT_RANGE_KG[1]} kg (not used)", weight_counts["weight_out_of_range"],
         "records"),
        ("Vasopressor records for the cohort", pressor_counts["pressor_records"], "records"),
        ("… dropped: no admin_dttm", pressor_counts["records_no_time"], "records"),
        ("… rate set to 0 ('stop' or not administered; kept whatever the unit)", pressor_counts["records_rate_zero"],
         "records"),
        ("… dropped: dose unit not supported", pressor_counts["records_unsupported_unit"], "records"),
        ("… converted with the patient's weight (dose charted without /kg)",
         pressor_counts["records_converted_with_weight"], "records"),
        ("… dropped: needs a weight, none recorded", pressor_counts["records_no_weight"], "records"),
        ("… dropped: above the plausibility cap, negative or no dose", pressor_counts["records_above_cap_or_missing"],
         "records"),
        ("… merged: same patient, drug and time (highest rate kept)", pressor_counts["records_same_time_collapsed"],
         "records"),
        ("… used", pressor_counts["records_used"], "records"),
        (f"Patient-hours with NEE > 0 ({_w})", nee_counts["patient_hours_nee_positive"], "patient-hours"),
        (f"Patient-hours after discharge (NEE missing, {_w})", nee_counts["patient_hours_after_discharge"], "patient-hours"),
        (f"Patients with any vasopressor, NEE > 0 ({_w})",
         hnee.loc[hnee["nee"] > 0, "encounter_id"].nunique(), "patients"),
    ]
    _t = pd.DataFrame(_rows, columns=["Measure", "Count", "Unit"])
    _t["Count"] = _t["Count"].map(fmt_count)
    tables, _written = write_tables(cfg, {"03a_extraction_counts": _t}, context=published_tables(cfg, before="03"))
    update_manifest(cfg, "03_map_nee", _written)
    print("03: hourly MAP / NEE written (intermediate); 03a extraction counts written")
    tables["03a_extraction_counts"]
    return


if __name__ == "__main__":
    app.run()
