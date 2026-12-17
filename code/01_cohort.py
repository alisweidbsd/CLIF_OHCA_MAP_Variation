import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="01 · Cohort")

with app.setup:
    import sys

    import marimo as mo
    import pandas as pd

    from utils.clif_io import OPTIONAL_COLUMNS, REQUIRED_COLUMNS, connect, read_table, table_sql, write_intermediate
    from utils.cohort import (
        AUDIT_COLUMNS,
        CARDIAC_ARREST_ICD9,
        CARDIAC_ARREST_ICD10,
        CLEAN_CODE_SQL,
        STANDIN_MAX,
        VASOPRESSOR_CATEGORIES,
        admission_type_table,
        admission_types,
        arrest_dx_ids,
        arrest_ids_by_rule,
        arrest_poa,
        build_cohort,
        check_unique_ids,
        ed_share,
        followup_groups,
        followup_table,
        icu_path,
        icu_timing,
        icu_timing_table,
        link_encounters,
        location_ids,
        poa_note,
    )
    from utils.config import load_config
    from utils.figures import flow_diagram, n_text
    from utils.time_zero import (
        arrival_times,
        first_location_time,
        first_vitals_near_arrival,
        time_zero_summary,
        time_zero_table,
    )
    from utils.outputs import (
        MIN_CELL,
        fmt_count,
        published_tables,
        save_figure,
        stop_note,
        synthetic_banner,
        update_manifest,
        write_tables,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 01 · Cohort: adults with likely out-of-hospital cardiac arrest and an ICU stay

    **Purpose.** Build the analytic cohort and count every exclusion step (CONSORT).

    **Encounters.** Hospitalizations that share `hospitalization_joined_id` (e.g. an ED encounter
    and the inpatient stay that follows) are one encounter, as in the temperature study. Without
    that column, or where it is empty, each hospitalization is its own encounter.

    **Definition** (one row per encounter, and so per patient):
    1. every encounter;
    2. *likely OHCA*: a cardiac-arrest diagnosis code (ICD-10-CM I46.2, I46.8, I46.9, I49.01; ICD-9-CM
       427.5, 427.41; any position) **and** an ED visit (ADT `location_category = 'ed'`), both
       anywhere in the encounter. `arrest_poa_rule` (config): `"present_on_admission"` (default, study decision
       2026-12-12) = only arrest codes flagged present on admission (`poa_present` 1 / Y), as in the temperature
       study; `"any"` = any arrest code (the rule before 2026-12-12; sensitivity analysis only). 01g and 08d show
       the flag; with the default, every arrest code in them is flagged present, so 08d's "not present" column is 0.
       01b splits step 2 by reason (2026-12-12): no arrest code; (default rule) arrest code flagged not present on
       admission; no usable flag; no ED visit. The notebook warns (shown here only) when the flag is unusable;
    3. age at admission 18 or older (a missing age is excluded here too);
    4. at least one ICU stay (ADT `location_category = 'icu'`), **the first one within 24 h of ED arrival**
       (`max_ed_to_icu_h`; not before it; ED arrival as defined for time zero below, so every patient is in
       the ICU 0–24 h after time zero), as in the temperature study;
    5. the patient's **first** qualifying encounter (by first ICU admission), as in the temperature
       study, so each patient counts once;
    6. sex recorded, and a known outcome: a discharge category that is missing, `Missing` or
       `Still Admitted` means the outcome is unknown, so the encounter is left out.

    The run stops after this notebook's files are written if the cohort has fewer than 11 patients
    (*2026-12-12*): read 01b to see where the encounters were lost.

    Survival = `discharge_category` is not `Expired` (hospice and every other discharge alive are
    survivors).

    **Time zero** for every later notebook (user decision 2026-12-11, as in the temperature study) =
    **ED arrival**: the first ADT `in_dttm` with `location_category = 'ed'`, or the first physiologic
    vital sign charted up to 60 min before it, whichever is first (`time_zero_rule`,
    `time_zero_vital_lookback_min`). Vasopressors are often started in the ED, so the 0–72 h window
    includes the ED hours. 01d reports how time zero was set and the hours from ED arrival to ICU
    admission. `time_zero_rule = "icu_admission"` (with `max_ed_to_icu_h = null`) reproduces v1.

    **Inputs.** CLIF `hospitalization`, `patient`, `adt`, `hospital_diagnosis`
    (+ `medication_admin_continuous` for the synthetic stand-in only).

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `01a_cohort_definitions.csv` | the definitions above, as run |
    | `01b_cohort_funnel.csv` | encounters at each step and excluded at each step (step 2 by reason) |
    | `01c_consort.svg / .png` | the CONSORT diagram drawn from 01b |
    | `01d_time_zero.csv` | time zero as run, patients per source of time zero, hours from ED arrival to ICU admission |
    | `01e_icu_timing.csv` | audit of step 4b: encounters with an ICU stay by when their first ICU admission was (before ED arrival, by how long; 0–24 h; later, by how long; a time missing), with overlapping ADT rows, a later ICU admission, other hospital or hospitalization |
    | `01f_admission_type.csv` | admission type (`admission_type_category`, e.g. `osh` = transfer from another hospital) of the encounters with an arrest code and an ICU stay but no ED row (left out at step 2), and of those kept / left out at step 4b |
    | `01g_audit_followup.csv` | follow-up of 01e / 01f: for the 01e groups (kept; ICU before ED arrival; more than 24 h after, by how long) and the 01f group with no ED row (by admission type ed / osh / other): the arrest code's present-on-admission flag, the first location after the ED, the location just before the first ICU admission, an ED row in another encounter of the same patient up to 24 h before |
    | `intermediate/cohort.parquet`, `encounter_map.parquet`, `time_zero.parquet` | patient-level cohort, its hospitalizations and time zero (**local only, never shared**) |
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
    # The AUDIT_COLUMNS feed only the 01e / 01f audit: read when present, and a site that stores one of them
    # in an unexpected way loses those audit rows, never the run (the reads fall back to the study columns).
    def _read(table, columns, optional, **kw):
        try:
            return read_table(cfg, table, columns, optional_columns=[*optional, *AUDIT_COLUMNS[table]], con=con, **kw)
        except Exception:
            return read_table(cfg, table, columns, optional_columns=optional, con=con, **kw)

    hospitalization = _read("hospitalization", REQUIRED_COLUMNS["hospitalization"], OPTIONAL_COLUMNS["hospitalization"])
    patient = read_table(cfg, "patient", REQUIRED_COLUMNS["patient"], con=con)
    check_unique_ids(hospitalization, patient)
    # Step 0: hospitalizations sharing hospitalization_joined_id are one encounter.
    encounters, encounter_map = link_encounters(hospitalization)
    adt = (_read("adt", REQUIRED_COLUMNS["adt"], [], where="location_category IN ('ed', 'icu')")
           .merge(encounter_map, on="hospitalization_id", how="inner"))
    return adt, encounter_map, encounters, hospitalization, patient


@app.cell
def _(adt, cfg, con, encounter_map):
    # Step 2. Codes are compared without dots or spaces and in upper case (I46.9 = I469).
    _codes = ", ".join(f"'{c}'" for c in CARDIAC_ARREST_ICD10 + CARDIAC_ARREST_ICD9)
    _dx = (read_table(cfg, "hospital_diagnosis", REQUIRED_COLUMNS["hospital_diagnosis"],
                      where=f"{CLEAN_CODE_SQL} IN ({_codes})", con=con)
           .merge(encounter_map, on="hospitalization_id", how="inner"))
    ed_ids = location_ids(adt, "ed")
    poa_flags = arrest_poa(_dx)          # the arrest code's present-on-admission flag per encounter (01g, 08d)
    arrest_any_ids = arrest_dx_ids(_dx)  # every encounter with an arrest code (01b splits step 2 by reason)
    _arrest = arrest_ids_by_rule(arrest_any_ids, poa_flags, cfg.arrest_poa_rule)   # config arrest_poa_rule
    # Present-on-admission flag check (2026-12-12; a share, shown here only): an unfilled or sparse poa_present
    # would silently empty or shrink the cohort under the default rule.
    _poa_msg = None if cfg.is_synthetic else poa_note(arrest_any_ids, poa_flags, ed_ids, cfg.arrest_poa_rule)
    poa_check = stop_note(_poa_msg) if _poa_msg else mo.md("")
    # ED check (shown here only, never written to a shared file). A site that stores ED visits as
    # separate hospitalizations WITHOUT filling hospitalization_joined_id would lose most of its
    # cohort at step 2.
    _share = ed_share(_arrest, location_ids(adt, "icu"), ed_ids)
    if not cfg.is_synthetic and _share is not None and _share < 0.5:
        ed_note = stop_note(
            "**Check before sharing:** fewer than half of the encounters with a cardiac-arrest code and an ICU "
            "stay have an ED row (ADT location_category 'ed'). If your site stores ED visits as separate "
            "hospitalizations, check that hospitalization_joined_id links them to the inpatient stay, and tell "
            "the coordinating center before sharing.")
    else:
        ed_note = mo.md("")
    if cfg.is_synthetic:
        # Synthetic data have no cardiac-arrest codes: stand-in = ED visit + any vasopressor record.
        _drugs = ", ".join(f"'{d}'" for d in VASOPRESSOR_CATEGORIES)
        _med = table_sql(cfg, "medication_admin_continuous", ["hospitalization_id", "med_category"], con)
        _pressor = (con.execute(f"SELECT DISTINCT hospitalization_id FROM {_med} WHERE med_category IN ({_drugs})")
                    .df().astype({"hospitalization_id": str}).merge(encounter_map, on="hospitalization_id"))
        _base = set(_pressor["encounter_id"])
    else:
        _base = _arrest
    ohca_ids = _base & ed_ids
    # 01f audit: the step-2 criterion and an ICU stay, but no ED row (e.g. a direct transfer to the ICU).
    no_ed_ids = (_base & location_ids(adt, "icu")) - ed_ids
    mo.vstack([ed_note, poa_check])
    return arrest_any_ids, no_ed_ids, ohca_ids, poa_flags


@app.cell
def _(adt, arrest_any_ids, cfg, con, encounter_map, encounters, ohca_ids, patient, poa_flags):
    # ED arrival by the time-zero rule (utils/time_zero.py) for every candidate encounter: cohort step 4b
    # counts the hours to ICU admission from it, and the next cell sets time zero with it.
    _cand = pd.Series(sorted(ohca_ids), dtype=str)
    ed_time = first_location_time(adt, "ed")
    _arr = pd.DataFrame({"encounter_id": _cand, "ed_arrival_dttm": _cand.map(ed_time)}).dropna()
    first_vital = (first_vitals_near_arrival(cfg, _arr, encounter_map, cfg.time_zero_vital_lookback_min, con)
                   if cfg.time_zero_rule == "ed_or_first_vital" and len(_arr) else None)
    arrival = arrival_times(_cand, ed_time, first_vital, cfg.time_zero_rule)
    cohort, funnel_raw = build_cohort(encounters, patient, adt, ohca_ids, standin_sample=cfg.is_synthetic,
                                      max_ed_to_icu_h=cfg.max_ed_to_icu_h, arrival=arrival,
                                      arrest_poa_rule=cfg.arrest_poa_rule,
                                      arrest_ids=None if cfg.is_synthetic else arrest_any_ids, poa=poa_flags)
    # The arrest code's present-on-admission flag ('yes' / 'no' / 'missing'; empty without an arrest code, as in the
    # synthetic stand-in): notebook 08 compares the two groups on arrival (08d). Local only, like the cohort.
    cohort["arrest_poa"] = cohort["encounter_id"].astype(str).map(poa_flags).astype("string")
    _ = write_intermediate(cfg, cohort, "cohort")
    cohort_map = encounter_map[encounter_map["encounter_id"].isin(cohort["encounter_id"])]
    _ = write_intermediate(cfg, cohort_map, "encounter_map")
    _linked = (cohort["n_linked_hospitalizations"] > 1).mean() if len(cohort) else 0
    print(f"01: cohort built ({'synthetic stand-in' if cfg.is_synthetic else 'OHCA'}); "
          f"{len(funnel_raw)} funnel rows")
    # Shown here only (a share, never written): did hospitalization_joined_id link anything?
    mo.md(f"{_linked:.0%} of the cohort's encounters join two or more hospitalizations "
          "(hospitalization_joined_id).")
    return arrival, cohort, cohort_map, ed_time, first_vital, funnel_raw


@app.cell
def _(adt, cfg, cohort, ed_time, first_vital):
    # Time zero (utils/time_zero.py): ED arrival, moved earlier to the first vital sign charted up to
    # time_zero_vital_lookback_min before it. Written for every later notebook (local only).
    _ids = cohort["encounter_id"].astype(str)
    time_zero = time_zero_table(_ids, ed_time, first_location_time(adt, "icu"), first_vital, cfg.time_zero_rule)
    assert len(time_zero) == len(cohort), "one time zero per cohort encounter expected"
    if cfg.max_ed_to_icu_h is not None:   # cohort step 4b guarantees both times and the 0-24 h gap (01b)
        assert time_zero["time_zero_dttm"].notna().all(), "a cohort encounter lacks time zero"
        _h = time_zero["hours_arrival_to_icu"]
        assert _h.between(0, cfg.max_ed_to_icu_h).all(), "ICU admission must be 0-24 h after ED arrival (step 4b)"
    assert str(time_zero["time_zero_dttm"].dt.tz) == "UTC", "time zero must be UTC"
    _ = write_intermediate(cfg, time_zero, "time_zero")
    time_zero_raw = time_zero_summary(time_zero, cfg.time_zero_rule, cfg.time_zero_vital_lookback_min,
                                      cfg.max_ed_to_icu_h)
    return (time_zero_raw,)


@app.cell
def _(cfg):
    definitions = pd.DataFrame([
        ("Unit of analysis", "Encounter: hospitalizations sharing hospitalization_joined_id count as one; "
                             "each patient's first qualifying encounter only, so one row per patient"),
        ("Cohort mode", "synthetic stand-in (development only, NOT OHCA): ED visit + any vasopressor record, "
                        f"random sample of at most {STANDIN_MAX:,}" if cfg.is_synthetic else "ohca_icd"),
        ("Cardiac-arrest codes, ICD-10-CM", "I46.2, I46.8, I46.9, I49.01 (any diagnosis position)"),
        ("Cardiac-arrest codes, ICD-9-CM", "427.5, 427.41 (any diagnosis position)"),
        ("Arrest code present on admission", {
            "any": "not required (any cardiac-arrest code; arrest_poa_rule 'any')",
            "present_on_admission": "required: an arrest code flagged present on admission (hospital_diagnosis "
                                    "poa_present 1 or Y; arrest_poa_rule 'present_on_admission', as in the "
                                    "temperature study)"}[cfg.arrest_poa_rule]),
        ("Likely OHCA", "a cardiac-arrest code (as above) AND an ED visit (ADT location_category 'ed'), anywhere in "
                        "the encounter"),
        ("Adult", "age_at_admission 18 or older (missing age excluded)"),
        ("ICU stay", "at least one ADT row with location_category 'icu'" + (
            "" if cfg.max_ed_to_icu_h is None else
            f"; the first one 0 to {cfg.max_ed_to_icu_h:g} h after ED arrival as defined for time zero (first ADT "
            "in_dttm 'ed', or an earlier first vital sign under the default rule), so 0-24 h after time zero")),
        ("First qualifying encounter", "the patient's earliest qualifying encounter, by first ICU admission"),
        ("Required fields", "sex_category recorded; discharge_category recorded and not 'Missing' or 'Still Admitted'"),
        ("Time zero", {"ed_or_first_vital": "ED arrival: first ADT in_dttm with location_category 'ed', or the first "
                                            f"physiologic vital sign up to {cfg.time_zero_vital_lookback_min:g} min "
                                            "before it, whichever is first (01d)",
                       "adt_ed": "ED arrival: first ADT in_dttm with location_category 'ed' (01d)",
                       "icu_admission": "first ICU admission of the encounter (first ADT in_dttm with "
                                        "location_category 'icu'; v1 definition)"}[cfg.time_zero_rule]),
        ("Outcome", "in-hospital death (discharge_category 'Expired'); survivors = discharged alive, hospice included"),
    ], columns=["Item", "Definition"])
    return (definitions,)


@app.cell
def _(adt, arrival, cfg, con, encounter_map, encounters, funnel_raw, hospitalization, no_ed_ids, poa_flags):
    # 01e / 01f audit (user request 2026-12-12): why encounters with an ICU stay leave at step 4b, and the
    # admission types (transfers) at steps 2 and 4b. 01g follow-up (user request 2026-12-12, after the re-run):
    # are those left out likely OHCA (present-on-admission flag, path through the hospital, an unlinked ED visit)?
    # Raw counts here; the next cell formats and protects them.
    if cfg.max_ed_to_icu_h is None:          # v1 rule (time zero = ICU admission): there is no step 4b
        audit_raw = {}
    else:
        _timing = icu_timing(adt, funnel_raw.attrs["icu_step_ids"], arrival, cfg.max_ed_to_icu_h)
        _kept = _timing.loc[_timing["group"] == "kept", "encounter_id"]
        _step = funnel_raw["Step"].str.startswith("ICU admission within")
        assert len(_kept) == int(funnel_raw.loc[_step, "Encounters"].iloc[0]), "01e must match cohort step 4b (01b)"
        _adult = set(encounters.loc[encounters["age_at_admission"] >= 18, "encounter_id"].astype(str))
        _no_ed = no_ed_ids & _adult
        _first = "Stand-in criterion" if cfg.is_synthetic else "Arrest code"
        _types = admission_types(hospitalization, encounter_map)
        # 01g needs every ADT location (the cohort reads ED and ICU rows only): the other rows, for these encounters.
        _ids = set(_timing["encounter_id"].astype(str)) | _no_ed
        _rest = (read_table(cfg, "adt", REQUIRED_COLUMNS["adt"], con=con,
                            where="location_category IS NULL OR location_category NOT IN ('ed', 'icu')")
                 .merge(encounter_map, on="hospitalization_id", how="inner"))
        _rest = _rest[_rest["encounter_id"].astype(str).isin(_ids)]
        _path = icu_path(pd.concat([adt, _rest], ignore_index=True), sorted(_ids),
                         encounters.set_index("encounter_id")["patient_id"])
        audit_raw = {
            "01e_icu_timing": icu_timing_table(_timing, cfg.max_ed_to_icu_h),
            "01f_admission_type": admission_type_table(_types, {
                f"{_first} + ICU stay, no ED row (adults; left out at 01b step 2)": _no_ed,
                f"Kept at 01b step 4b (first ICU admission 0 to {cfg.max_ed_to_icu_h:g} h after ED arrival)": _kept,
                "Left out at 01b step 4b": _timing.loc[_timing["group"] != "kept", "encounter_id"]}),
            "01g_audit_followup": followup_table(_path, poa_flags, followup_groups(
                _timing, _no_ed, _types, cfg.max_ed_to_icu_h, _first)),
        }
    return (audit_raw,)


@app.cell
def _(audit_raw, cfg, definitions, funnel_raw, time_zero_raw):
    # Counts of 1-10 show as "—"; write_tables then hides any cell that would let a reader work one
    # out by subtraction (e.g. a step minus the next step).
    _funnel = funnel_raw.assign(Encounters=funnel_raw["Encounters"].map(fmt_count))
    _t0 = time_zero_raw.assign(Patients=time_zero_raw["Patients"].map(fmt_count))
    _audit = {}
    for _name, _raw in audit_raw.items():
        _fmt = _raw.copy()
        for _c in _fmt.columns:
            if pd.api.types.is_numeric_dtype(_fmt[_c]):     # the count columns (01g also has a text Value column)
                _fmt[_c] = _fmt[_c].map(fmt_count)
        _audit[_name] = _fmt
    tables, written = write_tables(cfg, {"01a_cohort_definitions": definitions, "01b_cohort_funnel": _funnel,
                                         "01d_time_zero": _t0, **_audit},
                                   context=published_tables(cfg, before="01"))
    mo.vstack([tables["01b_cohort_funnel"], tables["01d_time_zero"], *[tables[n] for n in _audit]])
    return tables, written


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 01c · CONSORT diagram
    Drawn from the protected 01b table, so it shows exactly the shared numbers.
    """)
    return


@app.function
def sentence_case(text: str) -> str:
    """First letter upper case, the rest unchanged ('no ICU stay' -> 'No ICU stay')."""
    return text[:1].upper() + text[1:]


@app.cell
def _(cfg, cohort, tables, written):
    _f = tables["01b_cohort_funnel"]
    _is_excl = _f["Step"].str.strip().str.startswith("excluded:")
    _main, _excl = [], []
    for _i, _r in _f.iterrows():
        if _is_excl[_i]:
            _reason = sentence_case(_r["Step"].strip().removeprefix("excluded: "))
            if _excl[-1] is None:
                _excl[-1] = {"title": "Excluded", "detail": _reason, "n": n_text(_r["Encounters"])}
            else:   # a second reason between the same two steps: one box, one line per reason
                _prev = _excl[-1]
                _lines = _prev["detail"] if _prev["n"] is None else f"{_prev['detail']}: {_prev['n']}"
                _excl[-1] = {"title": "Excluded", "detail": f"{_lines}\n{_reason}: {n_text(_r['Encounters'])}",
                             "n": None}
        else:
            _main.append({"title": _r["Step"], "detail": None, "n": n_text(_r["Encounters"]),
                          "final": _r["Step"].startswith("FINAL")})
            _excl.append(None)
    _fig = flow_diagram(_main, _excl,
                        caption="Encounters at each step (one per patient from the first-encounter step on). — = hidden (small-cell rule: fewer than 11, or "
                                "hidden so that a count under 11 cannot be worked out).")
    _figs = save_figure(cfg, _fig, "01c_consort")
    update_manifest(cfg, "01_cohort", written + _figs)
    # Stop the pipeline (run_all.py) on an empty or tiny cohort (2026-12-12): every later notebook would fail or hide
    # everything. 01a-01g are written first, so the site can read 01b to see where the encounters were lost.
    # sys.exit with the message only (buddy test 2026-12-13): a ValueError printed a marimo traceback first.
    if len(cohort) < MIN_CELL:
        sys.exit("✖ The analytic cohort has fewer than 11 patients, so the later notebooks cannot run. 01a-01g are "
                 "written: read 01b to see where the encounters were lost (e.g. step 2: no arrest code, or one not "
                 "flagged present on admission), and tell the coordinating center before sending anything.")
    mo.image(str(_figs[1]))
    return


if __name__ == "__main__":
    app.run()
