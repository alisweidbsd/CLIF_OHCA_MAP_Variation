import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="00 · Data checks")

with app.setup:
    import sys

    import marimo as mo
    import pandas as pd

    from utils.clif_io import (
        ID_COLUMNS,
        OPTIONAL_COLUMNS,
        REQUIRED_COLUMNS,
        SEVERITY_COLUMNS,
        SEVERITY_OPTIONAL_COLUMNS,
        canonical_values,
        category_counts,
        connect,
        describe_folder,
        is_float_type,
        is_tz_aware_type,
        mcide_permissible_values,
        read_table,
        resolve_columns,
        resolve_table_path,
        row_count,
        table_schema,
        timestamp_storage,
    )
    from utils.characteristics import INOTROPES
    from utils.cohort import VASOPRESSOR_CATEGORIES
    from utils.config import load_config
    from utils.outputs import fmt_count, published_tables, synthetic_banner, update_manifest, write_tables
    from utils.severity import GCS_CATEGORIES, LAB_CATEGORIES


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 00 · Data checks: can this site's CLIF data run the study?

    **Purpose.** Before any cohort is built, confirm that every CLIF 2.1 table the study needs is
    present, has the required columns, stores timestamps with a time zone, and uses the mCIDE
    category values later notebooks filter on (`ed`, `icu`, `map`, `norepinephrine`, `Expired`, …).

    **Inputs.** The raw CLIF tables in `data_directory` (set in `config/config.json`). Nothing
    from other notebooks.

    **Outputs** (aggregate only, written to `output/final_no_phi/00-07_main_study/`):

    | File | What it holds |
    |---|---|
    | `00a_file_check.csv` | each table: file found, row count, required / optional columns missing |
    | `00b_date_time_check.csv` | each timestamp column: stored with or without a time zone, % filled |
    | `00c_mcide_category_check.csv` | category values found: allowed in CLIF 2.1? used by this study? |
    | `00d_data_date_span.csv` | first / last year of ICU admissions; hospitalizations per year |

    **What a site changes.** Nothing in this notebook, only `config/config.json`.

    **Privacy.** Only counts and category names are written; counts of 1–10 show as "—".
    """)
    return


@app.cell
def _():
    cfg = load_config()
    con = connect()
    synthetic_banner(cfg)
    return cfg, con


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 00a · Tables and required columns
    A missing *optional* column (e.g. `vital_name`) only switches off one check; the study still
    runs. Without `vital_name` the ventilator-pressure exclusion (known issue #9) cannot work, so
    check D1a before sharing. Without `hospitalization_joined_id` each hospitalization is its own
    encounter (notebook 01), so an ED visit stored as a separate hospitalization is not linked to
    the inpatient stay. `poa_present` (hospital_diagnosis) is required: comorbidities count only when
    present on admission (02).

    `labs`, `patient_assessments` and `respiratory_support` are **optional** (notebook 08: labs, GCS,
    ventilation and SOFA on day 1 and day 2). Without one of them, or one of its columns, the study
    still runs and those variables are missing (08b shows how many). Lactate and day-1 SOFA are
    adjustment variables of the notebook-09 models, so a site without labs cannot fit the main models.
    """)
    return


@app.cell
def _(cfg, con):
    _rows = []
    blocking_problems = []
    for _table, _cols in REQUIRED_COLUMNS.items():
        try:
            _path = resolve_table_path(cfg.data_directory, _table)
        except FileNotFoundError:
            _rows.append({"Table": _table, "File": "(not found)", "Rows": "", "Required columns missing": "",
                          "Optional columns missing": "", "ID column types": "", "Status": "MISSING: study cannot run"})
            blocking_problems.append(f"table {_table} not found")
            continue
        _schema = table_schema(con, _path)
        _names = resolve_columns(_schema, [*_cols, *OPTIONAL_COLUMNS.get(_table, [])])   # names in any letter case
        _missing = [c for c in _cols if c not in _names]
        _opt_missing = [c for c in OPTIONAL_COLUMNS.get(_table, []) if c not in _names]
        if _missing:
            blocking_problems.append(f"{_table} missing {_missing}")
        # ID types: all are read as text; a floating-point ID is read via BIGINT (12345.0 -> '12345').
        _ids = [f"{c} {_schema[_names[c]]}" + (" (read as whole number)" if is_float_type(_schema[_names[c]]) else "")
                for c in ID_COLUMNS if c in _names]
        _rows.append({
            "Table": _table,
            "File": _path.name,
            "Rows": fmt_count(row_count(cfg, _table, con)),
            "Required columns missing": ", ".join(_missing) or "none",
            "Optional columns missing": ", ".join(_opt_missing) or "none",
            "ID column types": "; ".join(_ids),
            "Status": "MISSING COLUMNS" if _missing else "OK",
        })
    for _table, _cols in SEVERITY_COLUMNS.items():   # optional (notebook 08): never blocking
        _opt = SEVERITY_OPTIONAL_COLUMNS.get(_table, [])
        try:
            _path = resolve_table_path(cfg.data_directory, _table)
        except FileNotFoundError:
            _rows.append({"Table": _table, "File": "(not found)", "Rows": "", "Required columns missing": "",
                          "Optional columns missing": "", "ID column types": "",
                          "Status": "OPTIONAL TABLE NOT FOUND: its notebook-08 variables are missing"})
            continue
        _schema = table_schema(con, _path)
        _names = resolve_columns(_schema, [*_cols, *_opt])   # names in any letter case
        _missing = [c for c in _cols if c not in _names]
        _ids = [f"{c} {_schema[_names[c]]}" + (" (read as whole number)" if is_float_type(_schema[_names[c]]) else "")
                for c in ID_COLUMNS if c in _names and c in _cols]
        _rows.append({
            "Table": _table,
            "File": _path.name,
            "Rows": fmt_count(row_count(cfg, _table, con)),
            "Required columns missing": ", ".join(_missing) or "none",
            "Optional columns missing": ", ".join(c for c in _opt if c not in _names) or "none",
            "ID column types": "; ".join(_ids),
            "Status": ("OPTIONAL TABLE, COLUMNS MISSING: its notebook-08 variables are missing" if _missing
                       else "OK (optional table, notebook 08)"),
        })
    file_check = pd.DataFrame(_rows)
    file_check
    return blocking_problems, file_check


@app.cell
def _(blocking_problems, cfg):
    # Stop here, before any table is read, if a required table or column is missing.
    # The message lists file / folder NAMES in data_directory (never their contents).
    if blocking_problems:
        raise FileNotFoundError(
            "Required CLIF tables/columns missing: " + "; ".join(blocking_problems) + ".\n"
            + describe_folder(cfg.data_directory) + "\n"
            "data_directory in config/config.json must be the folder that directly holds the "
            "clif_<table>.parquet files (e.g. clif_hospitalization.parquet). Fix it and re-run this notebook."
        )
    tables_ok = True
    return (tables_ok,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 00b · Timestamps
    CLIF 2.1 stores every `*_dttm` column in UTC with the zone attached. A column stored *without*
    a zone is read as site-local time (config `timezone`) and converted to UTC, the same convention
    clifpy uses, but the site should confirm that is correct. A `*_dttm` column stored as a
    **DATE** has no time of day: it is read as local midnight, so hour-level timing that uses it
    (hours from time zero to discharge, the hourly MAP / NEE grid) is only approximate.

    **Stops the run** when the study's own timestamp columns are stored differently (some with a
    zone, some without): hours between them would be off by the UTC offset. Fix the ETL, or, if the
    site has checked that each column is right as stored, set `allow_mixed_timestamp_storage` to
    `true` in `config/config.json`.
    """)
    return


@app.cell
def _(cfg, con, tables_ok):
    assert tables_ok
    _rows, _storage = [], {}
    for _table in [*REQUIRED_COLUMNS, *SEVERITY_COLUMNS]:
        try:
            _path = resolve_table_path(cfg.data_directory, _table)
        except FileNotFoundError:   # an optional table (00a)
            continue
        for _col, _dtype in table_schema(con, _path).items():
            if not (_col.endswith("_dttm") or _dtype.startswith("TIMESTAMP")):
                continue
            _filled, _total = con.execute(
                f'SELECT count("{_col}"), count(*) FROM read_parquet(?)', [str(_path)]
            ).fetchone()
            # A timestamp the study uses: the main analysis, and the tables of notebook 08 (labs, assessments,
            # respiratory support, code status; buddy test 2026-12-13: a code_status time stored without a zone in
            # UTC clock time moved the 72 h limitation window, and nothing stopped the run). An empty column does
            # not count (timestamp_storage; buddy test round 2).
            _kind = timestamp_storage(_dtype, _filled)
            if _kind and _col in [*REQUIRED_COLUMNS.get(_table, []), *SEVERITY_COLUMNS.get(_table, []),
                                  *SEVERITY_OPTIONAL_COLUMNS.get(_table, [])]:
                _storage[f"{_table}.{_col}"] = _kind
            if is_tz_aware_type(_dtype):
                _how = "with time zone (UTC): OK"
            elif _dtype.startswith("TIMESTAMP"):
                _how = "no time zone: read as site-local time"
            elif _dtype == "DATE":
                _how = "DATE only, no time of day: read as local midnight (hour-level timing approximate)"
            else:
                _how = f"NOT a timestamp ({_dtype}): fix in ETL"
            _rows.append({
                "Table": _table,
                "Column": _col,
                "Stored type": _dtype,
                "Read as": _how,
                "Non-empty values": fmt_count(_filled),
                "% filled": f"{100 * _filled / _total:.1f}%" if _total else "",
            })
    date_time_check = pd.DataFrame(_rows)
    timestamp_problems = []
    if len(set(_storage.values())) > 1 and not cfg.allow_mixed_timestamp_storage:
        _without = sorted(k for k, v in _storage.items() if v == "without zone")
        timestamp_problems.append(
            "the study's timestamp columns are stored differently: some with a time zone, these without: "
            + ", ".join(_without) + ". Fix the ETL, or set allow_mixed_timestamp_storage to true in "
            "config/config.json after checking that each column is right as stored (00b)")
    date_time_check
    return date_time_check, timestamp_problems


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 00c · mCIDE category values
    Allowed values come from clifpy's packaged CLIF 2.1 schema. Rows marked **NOT FOUND** are
    values a later notebook filters on but which do not occur at this site: the related output
    will be empty, so check the site's mapping first.

    A value in another letter case than CLIF 2.1 (e.g. `ICU`, `expired`, `icd10cm`) is read as the
    CLIF 2.1 spelling by every notebook (`utils/clif_io.py`); the table shows what it is read as.
    **Stops the run** only when a value the study filters on exactly occurs at this site in a form
    that cannot be read as the CLIF 2.1 spelling: every later filter would miss it.
    """)
    return


@app.cell
def _(cfg, con, tables_ok):
    assert tables_ok
    # (table, column, values this study filters on, compared in exact case?)
    _checks = [
        ("adt", "location_category", ["ed", "icu"], True),                       # 01: ED visit, ICU stay, time zero
        ("hospitalization", "discharge_category", ["Expired"], True),             # outcome
        ("patient", "sex_category", ["Female", "Male"], True),                    # Table 1, Cox adjustment
        ("hospital_diagnosis", "diagnosis_code_format", ["ICD10CM", "ICD9CM"], True),   # 01 cohort, 02 Charlson
        ("vitals", "vital_category", ["map", "sbp", "dbp", "weight_kg", "temp_c"], True),   # 03 MAP, doses; 08 temp.
        ("medication_admin_continuous", "med_category", [*VASOPRESSOR_CATEGORIES, *INOTROPES], True),  # 03 NEE; 08
        ("hospitalization", "admission_type_category", ["osh"], False),          # 08 transfer row (lower-cased)
        ("medication_admin_continuous", "mar_action_category", ["stop"], False),  # 03: rate 0 (lower-cased)
        ("medication_admin_continuous", "mar_action_group", ["administered"], False),
        # Optional tables (notebook 08 compares these in any case, so a case difference is only shown):
        ("labs", "lab_category", LAB_CATEGORIES, False),                          # 08 labs, SOFA
        ("patient_assessments", "assessment_category", GCS_CATEGORIES, False),    # 08 GCS, SOFA CNS
        ("respiratory_support", "device_category", ["IMV", "NIPPV", "CPAP", "High Flow NC", "Face Mask",
                                                    "Trach Collar", "Nasal Cannula", "Other", "Room Air"], False),
        # 08 limitation-of-care rows (LIMITATION_CODES, compared in any case; buddy test 2026-12-13)
        ("code_status", "code_status_category", ["DNR", "DNAR", "UDNR", "DNR/DNI", "DNAR/DNI", "DNI_only", "AND"],
         False),
    ]
    _rows, case_problems = [], []
    for _table, _col, _used, _exact in _checks:
        try:
            _path = resolve_table_path(cfg.data_directory, _table)
        except FileNotFoundError:   # an optional table (00a)
            _rows.append({"Table": _table, "Column": _col, "Value": "(table not present)", "Rows": "",
                          "Allowed in CLIF 2.1": "", "Used by this study": "optional table"})
            continue
        _schema = table_schema(con, _path)
        _src = resolve_columns(_schema, [_col]).get(_col)   # the column's name in the file (any letter case)
        if _src is None:
            _rows.append({"Table": _table, "Column": _col, "Value": "(column not present)", "Rows": "",
                          "Allowed in CLIF 2.1": "", "Used by this study": "optional column"})
            continue
        _allowed = mcide_permissible_values(_table, _col)
        _allowed_lower = {a.lower() for a in _allowed or []}
        # Values every notebook reads in the CLIF 2.1 spelling instead (e.g. 'expired' -> 'Expired').
        _read_as = canonical_values(con, _path, _table, _col, _src) if _schema[_src].startswith("VARCHAR") else {}
        _found = category_counts(cfg, _table, _src, con)
        for _value, _n in zip(_found["value"], _found["n_rows"]):
            if _allowed is None:
                _status = "no CLIF list"
            elif _value in _allowed:
                _status = "yes"
            elif _value in _read_as:
                _status = f"case differs from CLIF 2.1 (read as {_read_as[_value]})"
            elif str(_value).lower() in _allowed_lower:
                _status = "case differs from CLIF 2.1"
            else:
                _status = "NOT in CLIF 2.1 list"
            _rows.append({"Table": _table, "Column": _col, "Value": _value,
                          "Rows": fmt_count(_n), "Allowed in CLIF 2.1": _status,
                          "Used by this study": "yes" if _read_as.get(_value, _value) in _used else ""})
        _found_values = {str(_read_as.get(v, v)) for v in _found["value"]}   # as the notebooks read them
        _found_lower = {v.lower() for v in _found_values}
        for _value in _used:
            if _value.lower() not in _found_lower:
                _rows.append({"Table": _table, "Column": _col, "Value": _value, "Rows": "0",
                              "Allowed in CLIF 2.1": "", "Used by this study": "NOT FOUND"})
            elif _exact and _value not in _found_values:
                _rows.append({"Table": _table, "Column": _col, "Value": _value, "Rows": "0",
                              "Allowed in CLIF 2.1": "", "Used by this study": "ONLY IN ANOTHER CASE"})
                case_problems.append(f"{_table}.{_col}: '{_value}' occurs only in another letter case "
                                     "(CLIF 2.1 spelling expected; fix the mapping)")
    mcide_check = pd.DataFrame(_rows)
    mcide_check
    return case_problems, mcide_check


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 00d · Data date span
    Years only (PHI audit 2026-12-12): the month of the first or last ICU admission could point to one
    patient at a small site.
    """)
    return


@app.cell
def _(cfg, con, tables_ok):
    assert tables_ok
    _icu = read_table(cfg, "adt", ["in_dttm"], where="location_category = 'icu'", con=con)
    _icu_local = _icu["in_dttm"].dt.tz_convert(cfg.timezone)
    _hosp = read_table(cfg, "hospitalization", ["admission_dttm"], con=con)
    _years = _hosp["admission_dttm"].dt.tz_convert(cfg.timezone).dt.year.value_counts().sort_index()
    _year = lambda t: str(t.year) if pd.notna(t) else ""   # noqa: E731
    data_date_span = pd.DataFrame(
        [{"Measure": "First ICU admission (year, site time)", "Value": _year(_icu_local.min())},
         {"Measure": "Last ICU admission (year, site time)", "Value": _year(_icu_local.max())}]
        + [{"Measure": f"Hospitalizations admitted in {int(y)}", "Value": fmt_count(n)} for y, n in _years.items()]
        + [{"Measure": "Hospitalizations with no admission_dttm",
            "Value": fmt_count(int(_hosp["admission_dttm"].isna().sum()))}]
    )
    data_date_span
    return (data_date_span,)


@app.cell
def _(blocking_problems, case_problems, cfg, data_date_span, date_time_check, file_check, mcide_check,
      timestamp_problems):
    # write_tables also hides cells that would reveal a count of 1-10 by subtraction (complementary
    # suppression, utils/disclosure_specs.py): here, hospitalization categories vs the table's rows.
    _, _written = write_tables(cfg, {
        "00a_file_check": file_check,
        "00b_date_time_check": date_time_check,
        "00c_mcide_category_check": mcide_check,
        "00d_data_date_span": data_date_span,
    }, context=published_tables(cfg, before="00"))
    update_manifest(cfg, "00_data_checks", _written)

    # Stop the pipeline here (run_all.py) if a required table/column is missing, a study value occurs
    # only in a form that cannot be read as the CLIF 2.1 spelling, or the study's timestamps are
    # stored inconsistently. The files above are written first, so the site can read 00a-00d to
    # fix the problem.
    _problems = blocking_problems + case_problems + timestamp_problems
    if _problems:
        sys.exit("✖ Data check failed (see 00a-00c):\n  - " + "\n  - ".join(_problems))   # message only, no traceback
    print(f"00: wrote {len(_written)} files to {cfg.final_dir.name}/")
    mo.callout(mo.md(f"All required tables and columns found. Wrote {len(_written)} files to "
                     f"`{cfg.final_dir.name}/`."), kind="success")
    return


if __name__ == "__main__":
    app.run()
