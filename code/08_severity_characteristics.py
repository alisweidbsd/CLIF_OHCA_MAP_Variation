import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="08 · Severity and characteristics by outcome and disposition")

with app.setup:
    import marimo as mo
    import pandas as pd

    from utils import severity as sv
    from utils.characteristics import (
        INOTROPES,
        characteristics_table,
        fahrenheit_share,
        mentor_features,
        missingness_table,
        patient_frame,
        poa_table,
        row_spec,
    )
    from utils.clif_io import (
        OPTIONAL_COLUMNS,
        REQUIRED_COLUMNS,
        SEVERITY_COLUMNS,
        SEVERITY_OPTIONAL_COLUMNS,
        connect,
        read_encounter_table,
        read_intermediate,
        read_table,
        resolve_columns,
        resolve_table_path,
        table_schema,
        write_intermediate,
    )
    from utils.cohort import admission_types
    from utils.config import load_config
    from utils.hemodynamics import clean_weights, map_readings, pressor_events
    from utils.outputs import fmt_count, published_tables, stop_note, synthetic_banner, update_manifest, write_tables


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 08 · Severity on arrival, and characteristics by outcome and discharge disposition (new)

    **Purpose.** Added after the PI meeting of 2026-12-11: how patients who died differed from those
    who survived, and how the discharge dispositions differed, in severity (GCS, SOFA), laboratory
    values and hemodynamics (MAP, hypotension burden, vasopressor dose); and how much of each value
    is missing. Table 1 (04a) is unchanged.

    **Time zero** = ED arrival (notebook 01, 01d; user decision 2026-12-11), as in every notebook.
    Day 1 ("on arrival") = from `severity_lookback_h` (1) hour *before* ED arrival (a lab drawn at the
    door before the registration time) to 24 h after it; day 2 = 24–48 h after ED arrival.

    * **Time zero and ICU admission:** hours from ED arrival to ICU admission; a MAP reading charted
      before the ICU admission time; a vasopressor running before it (at time zero, or a positive rate
      charted between time zero and ICU admission); the hour of the first vasopressor.
      Few patients with a MAP value before ICU admission suggests the site's ED vital signs are not
      in CLIF (a "Check before sharing" note says so).

    * **Labs:** the first value on day 1 (several values at that same time: their average; lactate also its highest), clifpy's plausible ranges; units are
      not converted, 08c compares them with CLIF 2.1.
    * **GCS:** first total and motor score on day 1 (often under sedation after an arrest).
    * **Invasive ventilation:** any IMV record on day 1.
    * **SOFA** (1996 definition) on day 1 and day 2, scored by clifpy (`clifpy.utils.sofa.compute_sofa`)
      from the worst values in the window; a component without data counts as 0 in the total (clifpy's
      convention) and is reported missing in 08b. The non-cardiovascular SOFA is the severity covariate
      of the Cox models in 09.
    * **Hemodynamics:** hypotension burden = % of the *observed* hours with MAP < 65 mmHg; MAP coverage
      = % of hours with a MAP value; NEE over in-hospital hours.

    **Rows added after the mentor review (2026-12-12).** A yes / no row counts every patient of its column, and
    a patient with no record counts as "no". A row whose source the site lacks entirely is left empty (no
    `code_status` table, no admission type, or no GCS or temperature value for any patient).

    * **Year of ED arrival** (site time): before 2020, 2020–2021, 2022 or later. Care changed over these years
      (for example, after the TTM2 trial in 2021).
    * **Transferred from another hospital**: `admission_type_category` 'osh'. For these patients, time zero is
      arrival at this hospital, not the first medical contact.
    * **Comatose**: first GCS motor score below 6 on day 1 (not following commands).
    * **Inotrope**: a dobutamine or milrinone record with a dose above 0 from time zero to 72 h after it.
      Stop and not-given records count as not running, as for the vasopressors.
    * **Temperature**: the temperature study's rules. `temp_c` readings from 30 to 44 °C are kept. The rows are
      the lowest reading in hours 0–24 and the highest in hours 0–72, and fever = a reading above 37.7 °C
      (TTM2). Values that look like °F get a note.
    * **Limitation of care** (optional CLIF table `code_status`, keyed by patient): a DNR, DNAR, UDNR, DNR/DNI,
      DNAR/DNI, DNI_only or AND order. Two rows: orders charted from time zero to 72 h after it, and orders
      during the hospital stay. Orders from before time zero (such as an earlier stay) are not counted.
    * Death timing (05b), death or hospice (Died + Hospice in the N row) and disposition by exposure (any
      yes / no row read across the four disposition columns) come from tables already shared.

    **Columns.** Overall | Died | Survived, and the survivors by disposition: Home | Facility or other |
    Hospice. P values: Mann–Whitney / chi-square (died vs survived), Kruskal–Wallis / chi-square
    (Died, Home, Facility or other, Hospice). A rank-test P only when every group it compares has 11 or more
    patients with a value (*kit change 2026-12-12*: from fewer it says something about those few values).

    **Small cells.** Counts under 11 hidden; complementary suppression over 08a and 08b together (with
    `protect_across_tables` also with the earlier tables: e.g. Home and Hospice are also rows of 06c).
    A median from fewer than 11 patients is hidden.

    **Inputs.** `intermediate/cohort, encounter_map, time_zero, comorbidities, hourly_map,
    hourly_nee, pressor_events .parquet`; CLIF `labs`, `patient_assessments`, `respiratory_support`, `code_status`
    (each optional: a missing table leaves its values missing), `vitals` (MAP, weight, temperature),
    `medication_admin_continuous` (SOFA drugs and inotropes), `hospitalization` (admission type).

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `08a_characteristics_by_outcome_and_disposition.csv` | severity, labs and hemodynamics by group |
    | `08b_missingness.csv` | patients without a value, per value and group |
    | `08c_lab_units.csv` | charted vs CLIF 2.1 lab units (records) |
    | `08d_characteristics_by_arrest_poa.csv` | the arrival rows of 08a and in-hospital death by the arrest code's present-on-admission flag (present / not present): do patients flagged "not present" look like out-of-hospital arrests on arrival? With the default `arrest_poa_rule` ("present_on_admission") they are left out at cohort step 2, so the "not present" column is 0; the comparison needs `"any"` |
    | `intermediate/severity.parquet` | labs, GCS, IMV, SOFA per patient (**local only**) |
    """)
    return


@app.cell
def _():
    cfg = load_config()
    con = connect()
    synthetic_banner(cfg)
    return cfg, con


@app.cell
def _(cfg):
    cohort = read_intermediate(cfg, "cohort")
    encounter_map = read_intermediate(cfg, "encounter_map")
    encounter_map = encounter_map[encounter_map["encounter_id"].isin(cohort["encounter_id"])]
    t0 = read_intermediate(cfg, "time_zero")
    win = sv.windows(t0[t0["encounter_id"].isin(cohort["encounter_id"])], cfg.severity_lookback_h)
    return cohort, encounter_map, t0, win


@app.function
def read_optional(cfg, con, table, columns, encounter_map, where=None, optional=(), patient_ids=None):
    """(rows, note): None (and a note) when the site has no such table or lacks a column, so the run goes on
    with those values missing. patient_ids: read a table keyed by patient_id (code_status) for these patients."""
    try:
        path = resolve_table_path(cfg.data_directory, table)
    except FileNotFoundError:
        return None, f"CLIF table '{table}' not found: its values are missing"
    missing = [c for c in columns if c not in resolve_columns(table_schema(con, path), columns)]   # any letter case
    if missing:
        return None, f"CLIF table '{table}' lacks {missing}: its values are missing"
    if patient_ids is not None:
        return read_table(cfg, table, columns, optional_columns=list(optional), where=where,
                          patient_ids=patient_ids, con=con), None
    return read_encounter_table(cfg, table, columns, encounter_map, optional_columns=list(optional),
                                where=where, con=con), None


@app.function
def empty(columns, times):
    d = pd.DataFrame({c: pd.Series(dtype="object") for c in ["encounter_id", *columns]})
    for t in times:
        d[t] = pd.Series(dtype="datetime64[us, UTC]")
    return d


@app.cell
def _(cfg, cohort, con, encounter_map, t0):
    _cats = ", ".join(f"'{c}'" for c in sv.LAB_CATEGORIES)
    _labs, _n1 = read_optional(cfg, con, "labs", SEVERITY_COLUMNS["labs"], encounter_map,
                               where=f"lab_category IN ({_cats})", optional=SEVERITY_OPTIONAL_COLUMNS["labs"])
    labs = sv.clean_labs(_labs) if _labs is not None else empty(["lab_category", "value", "unit"], ["time"])
    assessments, _n2 = read_optional(cfg, con, "patient_assessments", SEVERITY_COLUMNS["patient_assessments"],
                                     encounter_map, where="assessment_category IN ('gcs_total', 'gcs_motor')")
    if assessments is None:
        assessments = empty(["assessment_category", "numerical_value"], ["recorded_dttm"])
    resp, _n3 = read_optional(cfg, con, "respiratory_support", SEVERITY_COLUMNS["respiratory_support"],
                              encounter_map, where="device_category IS NOT NULL OR fio2_set IS NOT NULL")
    if resp is None:
        resp = empty(["device_category", "fio2_set"], ["recorded_dttm"])
    _vitals = read_encounter_table(cfg, "vitals", REQUIRED_COLUMNS["vitals"], encounter_map,
                                   optional_columns=OPTIONAL_COLUMNS["vitals"],
                                   where="vital_category IN ('map', 'sbp', 'dbp', 'weight_kg', 'temp_c')", con=con)
    temps = _vitals[_vitals["vital_category"] == "temp_c"]          # 08a temperature rows (mentor review 2026-12-12)
    _vitals = _vitals[_vitals["vital_category"] != "temp_c"]
    # The MAP of notebook 03 (measured, or derived from SBP / DBP where no measured MAP is in the hour; name
    # exclusion and range): before the review of the first real run (2026-12-12) SOFA read measured MAP
    # only, so a patient with derived MAP only and no vasopressor had no cardiovascular component.
    map_vitals = map_readings(_vitals, t0, cfg.map_exclude_name_regex, cfg.map_range_mmhg)[
        ["encounter_id", "recorded_dttm", "vital_value"]]
    _weights, _ = clean_weights(_vitals)
    _drugs = ", ".join(f"'{d}'" for d in dict.fromkeys((*sv.SOFA_DRUGS, *INOTROPES)))
    inotrope_med = read_encounter_table(cfg, "medication_admin_continuous",
                                        REQUIRED_COLUMNS["medication_admin_continuous"], encounter_map,
                                        optional_columns=OPTIONAL_COLUMNS["medication_admin_continuous"],
                                        where=f"med_category IN ({_drugs})", con=con)
    sofa_events, _, _ = pressor_events(inotrope_med, _weights, categories=sv.SOFA_DRUGS)
    # Admission type of each encounter's first hospitalization ('osh' = transfer from another hospital), and the
    # optional code_status table (keyed by patient): rows added after the mentor review (2026-12-12).
    _hosp = read_table(cfg, "hospitalization", ["hospitalization_id", "admission_dttm"],
                       optional_columns=["admission_type_category"],
                       hospitalization_ids=encounter_map["hospitalization_id"], con=con)
    adm_types = admission_types(_hosp, encounter_map)
    code_status, _n4 = read_optional(cfg, con, "code_status", SEVERITY_COLUMNS["code_status"], encounter_map,
                                     patient_ids=cohort["patient_id"])
    table_notes = [n for n in (_n1, _n2, _n3, _n4) if n]
    if adm_types.isna().all():
        table_notes.append("CLIF hospitalization has no admission_type_category: the transfer row is empty")
    return (adm_types, assessments, code_status, inotrope_med, labs, map_vitals, resp, sofa_events, table_notes,
            temps)


@app.cell
def _(assessments, cfg, cohort, labs, map_vitals, resp, sofa_events, win):
    _ids = cohort["encounter_id"].astype(str)
    _parts = [sv.lab_features(labs, win), sv.gcs_features(assessments, win), sv.imv_feature(resp, win)]
    for _day in ("d1", "d2"):
        _s = sv.sofa_scores(sv.sofa_inputs(labs, assessments, resp, map_vitals, sofa_events, win, _day), _ids)
        _parts.append(_s.add_suffix(f"_{_day}"))
    severity = pd.concat([p.reindex(pd.Index(_ids.unique(), name="encounter_id")) for p in _parts], axis=1)
    severity["imv_d1"] = severity["imv_d1"].astype("boolean").fillna(False).astype(bool)
    _ = write_intermediate(cfg, severity.reset_index(), "severity")
    return (severity,)


@app.cell
def _(adm_types, cfg, code_status, cohort, inotrope_med, labs, severity, t0, table_notes, temps, win):
    _spec = row_spec(cfg.hypotension_threshold_mmhg, cfg.severity_lookback_h, cfg.time_zero_label)
    _t0 = t0[t0["encounter_id"].isin(cohort["encounter_id"])]
    _extra = mentor_features(cohort, _t0, adm_types, inotrope_med, temps, code_status)
    patients = patient_frame(cohort, read_intermediate(cfg, "comorbidities"), severity,
                             read_intermediate(cfg, "hourly_map"), read_intermediate(cfg, "hourly_nee"),
                             cfg.hypotension_threshold_mmhg, t0, read_intermediate(cfg, "pressor_events"),
                             extra=_extra, tz=cfg.timezone)
    characteristics = characteristics_table(patients, _spec)
    missingness = missingness_table(patients, _spec)
    # 08d (user request 2026-12-12): the same arrival rows by the arrest code's present-on-admission flag (notebook 01).
    _poa = cohort.set_index(cohort["encounter_id"].astype(str))["arrest_poa"] if "arrest_poa" in cohort else None
    by_poa = poa_table(patients.assign(arrest_poa=_poa.reindex(patients.index)) if _poa is not None else patients, _spec)
    units = sv.lab_unit_table(sv.in_window(labs, "time", win, "d1"))
    _off = units[(units["Records"] > 0) & (units["% of records in the CLIF 2.1 unit"] < 90)]["Lab (lab_category)"].tolist()
    units["Records"] = units["Records"].map(fmt_count)
    _notes = list(table_notes)
    if cfg.time_zero_rule != "icu_admission":
        # Shares shown here only (never written). ED data missing from CLIF would bias the 0-24 h window.
        _pre = patients["map_before_icu"].mean() if len(patients) else 1.0
        _long = (patients["hours_arrival_to_icu"] >= 2).mean() if len(patients) else 0.0
        if _long >= 0.25 and _pre < 0.5:
            _notes.append("fewer than half of the patients have a MAP value before ICU admission although many spent "
                          "2 h or more in the ED: the site's ED vital signs (and perhaps ED infusions) may be missing "
                          "from CLIF, which would make the first hours look normal")
        if cfg.severity_lookback_h > 1:
            _notes.append(f"the day-1 window starts {cfg.severity_lookback_h:g} h before ED arrival; the study "
                          "setting is 1 h (config.json may still hold the v1 value 6: set severity_lookback_h to 1)")
    if _off:
        _notes.append(f"lab units differ from CLIF 2.1 for {', '.join(_off)} (08c): their values are reported as "
                      "charted, not converted")
    _f = fahrenheit_share(temps)           # a share, shown here only (never written)
    if _f is not None and _f > 0.10:
        _notes.append("more than 10% of the temp_c readings are between 86 and 113, which looks like °F: they are left "
                      "out of the temperature rows (30–44 °C only), so check the site's temp_c unit")
    unit_note = stop_note("**Check before sharing:** " + "; ".join(_notes) + ". Tell the coordinating center.") \
        if _notes else mo.md("")
    unit_note
    return by_poa, characteristics, missingness, units


@app.cell
def _(by_poa, cfg, characteristics, missingness, units):
    tables, _written = write_tables(cfg, {
        "08a_characteristics_by_outcome_and_disposition": characteristics,
        "08b_missingness": missingness,
        "08c_lab_units": units,
        "08d_characteristics_by_arrest_poa": by_poa,
    }, context=published_tables(cfg, before="08"))
    update_manifest(cfg, "08_severity_characteristics", _written)
    print(f"08: severity and characteristics written ({len(_written)} tables)")
    tables["08a_characteristics_by_outcome_and_disposition"]
    return


if __name__ == "__main__":
    app.run()
