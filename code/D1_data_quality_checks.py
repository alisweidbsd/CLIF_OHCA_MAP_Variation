import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="D1 · Data-quality checks")

with app.setup:
    import marimo as mo
    import numpy as np
    import pandas as pd

    from utils.clif_io import (
        OPTIONAL_COLUMNS,
        REQUIRED_COLUMNS,
        connect,
        read_encounter_table,
        read_intermediate,
        resolve_columns,
        resolve_table_path,
        table_schema,
    )
    from utils.cohort import VASOPRESSOR_CATEGORIES
    from utils.config import load_config
    from utils.hemodynamics import (
        carry_forward_ages,
        clean_unit,
        clean_weights,
        needs_weight,
        norm_text,
        pressor_events,
        rate_zero_mask,
        unit_supported,
    )
    from utils.outputs import (
        MIN_CELL,
        fmt_count,
        fmt_median_iqr,
        published_tables,
        synthetic_banner,
        update_manifest,
        write_tables,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # D1 · Data-quality checks behind the MAP and NEE rules

    **Purpose.** Show each site how the extraction rules of notebook 03 behave on its own data, so
    the site (and the coordinating center) can see whether a rule needs a site setting, and give the
    PI the numbers behind the open questions:

    | Output | Question |
    |---|---|
    | `D1a_map_records_by_name.csv` | which `vital_name`s are charted as MAP, and which the exclusion rule removes (#9) |
    | `D1b_patients_by_map_source.csv` | patients with measured MAP, derived MAP only, or none in 0–72 h (#10) |
    | `D1c_pressor_records_by_unit.csv` | vasopressor records per drug and unit: used, used as rate 0, converted with the patient's weight, or dropped (#8) |
    | `D1d_pressor_mar_actions.csv` | `mar_action_category` / `mar_action_group` values of vasopressor records (#11) |
    | `D1e_same_time_records.csv` | records at the same time for one patient and drug (#12, open question E) |
    | `D1f_rate_carry_forward.csv` | how old the carried-forward rate is in hours with a running vasopressor (open question C) |

    Records are counts of measurements, not of people. With `protect_across_tables`, these tables are
    protected together with the main-study tables, because a reader of the bundle sees both.

    **Inputs.** `intermediate/cohort, encounter_map, time_zero, hourly_map .parquet` (01, 03);
    CLIF `vitals`, `medication_admin_continuous` for the cohort's encounters.

    **Outputs.** `output/final_no_phi/D1_data_quality/` (aggregate only).
    """)
    return


@app.cell
def _():
    cfg = load_config().for_part("D1")
    con = connect()
    synthetic_banner(cfg)
    return cfg, con


@app.cell
def _(cfg, con):
    cohort = read_intermediate(cfg, "cohort")
    t0 = read_intermediate(cfg, "time_zero")
    hmap = read_intermediate(cfg, "hourly_map")
    _emap = read_intermediate(cfg, "encounter_map")
    _vitals = read_encounter_table(cfg, "vitals", REQUIRED_COLUMNS["vitals"], _emap,
                                   optional_columns=OPTIONAL_COLUMNS["vitals"],
                                   where="vital_category IN ('map', 'weight_kg')", con=con)
    map_records = _vitals[_vitals["vital_category"] == "map"]
    weights, _ = clean_weights(_vitals)   # as in notebook 03 (doses charted without /kg)
    _drugs = ", ".join(f"'{d}'" for d in VASOPRESSOR_CATEGORIES)
    med = read_encounter_table(cfg, "medication_admin_continuous", REQUIRED_COLUMNS["medication_admin_continuous"],
                               _emap, optional_columns=OPTIONAL_COLUMNS["medication_admin_continuous"],
                               where=f"med_category IN ({_drugs})", con=con)
    # Optional columns the site's table does not have (read_table fills them with NULL).
    _schema = table_schema(con, resolve_table_path(cfg.data_directory, "medication_admin_continuous"))
    _have = resolve_columns(_schema, OPTIONAL_COLUMNS["medication_admin_continuous"])   # any letter case
    med_absent = [c for c in OPTIONAL_COLUMNS["medication_admin_continuous"] if c not in _have]
    return cohort, hmap, map_records, med, med_absent, t0, weights


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D1a · MAP records by `vital_name`
    Names charted for fewer than 11 patients are pooled into one row (a rare free-text name
    is not shown). Check: every name marked "excluded" is a non-blood-pressure value (e.g.
    ventilator mean airway pressure, typically 5–30), and no excluded name has blood-pressure-like
    values (60–100). The default pattern `\bVENT` also matches names such as "VENTRICULAR …" (e.g.
    a ventricular-assist-device MAP, which IS blood pressure): if you see one marked "excluded",
    change `map_exclude_name_regex` and tell the coordinating center.
    """)
    return


@app.cell
def _(cfg, map_records):
    _m = map_records.assign(vital_name=map_records["vital_name"].fillna("(no vital_name)").astype(str))
    _m["excluded"] = _m["vital_name"].str.contains(cfg.map_exclude_name_regex, case=False, regex=True)
    _sizes = _m.groupby("vital_name")["encounter_id"].nunique()
    _rare = _sizes.index[_sizes < MIN_CELL]
    _m.loc[_m["vital_name"].isin(_rare), "vital_name"] = "(names charted for fewer than 11 patients each)"
    _rows = []
    for (_name, _ex), _g in _m.groupby(["vital_name", "excluded"], sort=False):
        _rows.append({"vital_name": _name, "Excluded by map_exclude_name_regex": "yes" if _ex else "no",
                      "Records": len(_g), "Value, median [IQR]": fmt_median_iqr(_g["vital_value"]),
                      "% of records 20–180": f"{100 * _g['vital_value'].between(20, 180).mean():.1f}%"
                      if len(_g) >= MIN_CELL else "—"})
    map_by_name = pd.DataFrame(_rows, columns=["vital_name", "Excluded by map_exclude_name_regex", "Records",
                                               "Value, median [IQR]", "% of records 20–180"])
    # Alphabetical, the pooled rare names last; not by record count: the place of a hidden row among rows sorted by
    # count would tell its size (PHI audit 2026-12-13, as 00c).
    _key = map_by_name["vital_name"].str.lower().where(~map_by_name["vital_name"].str.startswith("(names charted"), "~")
    map_by_name = (map_by_name.assign(_k=_key).sort_values(["_k", "Excluded by map_exclude_name_regex"], kind="stable")
                   .drop(columns="_k").reset_index(drop=True))
    map_by_name["Records"] = map_by_name["Records"].map(fmt_count)
    map_by_name
    return (map_by_name,)


@app.cell
def _(cfg, cohort, hmap):
    # D1b: per patient, which MAP sources fill the hours 0-71 (measured wins within an hour).
    _h = hmap[hmap["hour_bin"] < cfg.window_hours]
    _src = _h.groupby("encounter_id")["map_source"].agg(lambda s: "+".join(sorted(set(s))))
    _label = _src.map({"measured": "Measured MAP in every MAP hour",
                       "derived": "Derived MAP only (from SBP / DBP)",
                       "derived+measured": "Both: measured in some hours, derived in others"})
    _all = pd.Series("No MAP value in 0–72 h", index=pd.Index(cohort["encounter_id"].unique()))
    _all.loc[_label.index.intersection(_all.index)] = _label
    _order = ["Measured MAP in every MAP hour", "Both: measured in some hours, derived in others",
              "Derived MAP only (from SBP / DBP)", "No MAP value in 0–72 h"]
    map_source = pd.DataFrame({"MAP source (hours 0–72 after time zero)": _order,
                               "Patients": [fmt_count(int((_all == o).sum())) for o in _order]})
    map_source
    return (map_source,)


@app.cell
def _(med, med_absent):
    # D1c: records per drug and unit, and how notebook 03 uses them (#8, #11). Rate-0 records
    # ('stop' / not administered) are kept whatever their unit; other records need a unit notebook 03
    # can convert, and some units need the patient's weight (records without one are dropped in 03).
    _zero = rate_zero_mask(med)
    _ok = unit_supported(med)
    _used = np.select([_zero, _ok & needs_weight(med), _ok],
                      ["yes, as rate 0 ('stop' / not administered)",
                       "yes, converted with the patient's weight (if recorded)", "yes"], "no: unit not supported")
    _t = (med.assign(unit=med["med_dose_unit"].fillna("(missing)"),
                     clean=clean_unit(med["med_dose_unit"]).fillna("(missing)"), used=_used)
          .groupby(["med_category", "unit", "clean", "used"]).size().rename("Records").reset_index())
    pressor_units = _t.rename(columns={"med_category": "Drug", "unit": "Dose unit (as charted)",
                                       "clean": "Dose unit (cleaned, clifpy rules)", "used": "Used by notebook 03"})
    pressor_units["Records"] = pressor_units["Records"].map(fmt_count)
    # D1d: MAR actions (#11), as charted.
    _grp = ("(column not present)" if "mar_action_group" in med_absent
            else med["mar_action_group"].fillna("(missing)"))
    mar_actions = (med.assign(a=med["mar_action_category"].fillna("(missing)"), g=_grp,
                              rate0=np.where(_zero, "yes", "no"))
                   .groupby(["med_category", "a", "g", "rate0"]).size().rename("Records").reset_index()
                   .rename(columns={"med_category": "Drug", "a": "mar_action_category", "g": "mar_action_group",
                                    "rate0": "Rate 0 in notebook 03"}))
    mar_actions["Records"] = mar_actions["Records"].map(fmt_count)
    pressor_units
    return mar_actions, pressor_units


@app.cell
def _(med):
    # D1e: several records for one patient, drug and admin_dttm (#12; open question E). Notebook 03
    # keeps the highest rate at that time, so a 'stop' charted with a new rate loses to the rate.
    _m = med[med["admin_dttm"].notna()].assign(stop=(norm_text(med["mar_action_category"]) == "stop").fillna(False))
    _g = _m.groupby(["encounter_id", "med_category", "admin_dttm"])
    _size, _stops = _g.size(), _g["stop"].sum()
    _tied = _size > 1
    same_time = pd.DataFrame([
        ("Patient-drug-times with two or more records", int(_tied.sum()), "patient-drug-times"),
        ("… records in them", int(_size[_tied].sum()), "records"),
        ("… of which mix a 'stop' with another record (open question E)", int((_tied & (_stops > 0) & (_stops < _size)).sum()),
         "patient-drug-times"),
    ], columns=["Measure", "Count", "Unit"])
    same_time["Count"] = same_time["Count"].map(fmt_count)
    same_time
    return (same_time,)


@app.cell
def _(cfg, cohort, med, t0, weights):
    # D1f: in hours with a running drug (rate > 0), how long ago was that rate charted? A cap
    # (nee_max_carry_forward_h, open question C) would set the older ones to 0.
    _events, _, _ = pressor_events(med, weights)
    _ages = carry_forward_ages(cohort, t0, _events, cfg.window_hours)
    _bins = [0, 1, 4, 12, 24, np.inf]
    _labels = ["under 1 h", "1–4 h", "4–12 h", "12–24 h", "24 h or more"]
    _b = pd.cut(_ages["age_h"], _bins, labels=_labels, right=False)
    _rows = [(f"Drug-hours with a running rate charted {lab} earlier", int((_b == lab).sum()), "drug-hours")
             for lab in _labels]
    _rows += [(f"Patients with a running rate carried forward more than {h} h", int(_ages.loc[_ages["age_h"] > h,
               "encounter_id"].nunique()), "patients") for h in (12, 24)]
    carry_forward = pd.DataFrame(_rows, columns=["Measure", "Count", "Unit"])
    carry_forward["Count"] = carry_forward["Count"].map(fmt_count)
    carry_forward
    return (carry_forward,)


@app.cell
def _(carry_forward, cfg, map_by_name, map_source, mar_actions, pressor_units, same_time):
    # With protect_across_tables: together with every main-study table (a reader of the bundle sees both).
    _, _written = write_tables(cfg, {
        "D1a_map_records_by_name": map_by_name,
        "D1b_patients_by_map_source": map_source,
        "D1c_pressor_records_by_unit": pressor_units,
        "D1d_pressor_mar_actions": mar_actions,
        "D1e_same_time_records": same_time,
        "D1f_rate_carry_forward": carry_forward,
    }, public={"landmark_hours": cfg.landmark_hours}, context=published_tables(cfg, part="main"))
    update_manifest(cfg, "D1_data_quality_checks", _written)
    print(f"D1: wrote {len(_written)} files to {cfg.final_dir.name}/")
    return


if __name__ == "__main__":
    app.run()
