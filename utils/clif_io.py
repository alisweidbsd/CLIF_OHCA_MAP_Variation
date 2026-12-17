"""Reading CLIF 2.1 parquet tables and passing files between notebooks.

Why DuckDB instead of loading whole tables: the vitals table can hold tens of
millions of rows. DuckDB reads only the columns and rows a notebook asks for
(e.g. the MAP rows of the cohort), so memory stays small at every site.

Conventions enforced here (CLIF 2.1 rules):
  * ID columns are always text (VARCHAR), even if a site stored them as numbers. An ID stored as a
    floating-point number goes through BIGINT first, so 12345.0 reads as '12345' in every table
    (notebook 00a reports each table's ID type).
  * Timestamps come back timezone-aware in UTC. A timestamp column stored
    without a zone is interpreted as site-local time (config "timezone") and
    converted to UTC - the same convention clifpy uses. A *_dttm column stored
    as a DATE (no time of day) is read as local midnight. Notebook 00b reports
    both so the site can check its ETL.
"""

from __future__ import annotations

import re
from pathlib import Path

import clifpy
import duckdb
import pandas as pd
import yaml

from utils.config import StudyConfig

ID_COLUMNS = ("patient_id", "hospitalization_id", "hospitalization_joined_id")

# Every CLIF table this study reads, and the columns it needs from each (notebook 00 checks them).
REQUIRED_COLUMNS = {
    "patient": ["patient_id", "sex_category", "race_category", "ethnicity_category"],
    "hospitalization": [
        "patient_id", "hospitalization_id", "admission_dttm", "discharge_dttm",
        "age_at_admission", "discharge_category",
    ],
    "adt": ["hospitalization_id", "in_dttm", "location_category"],
    "hospital_diagnosis": ["hospitalization_id", "diagnosis_code", "diagnosis_code_format", "poa_present"],
    "vitals": ["hospitalization_id", "recorded_dttm", "vital_category", "vital_value"],
    "medication_admin_continuous": [
        "hospitalization_id", "admin_dttm", "med_category", "med_dose", "med_dose_unit", "mar_action_category",
    ],
}
# Tables read by notebook 08 (severity: labs, GCS, ventilation, SOFA; code status, added after the mentor review
# of 2026-12-12). The study runs without them: a missing table or column leaves its variables missing (08b reports
# missingness; notebook 00 says what is absent). code_status is keyed by patient_id (CLIF 2.1), not by stay.
SEVERITY_COLUMNS = {
    "labs": ["hospitalization_id", "lab_result_dttm", "lab_category", "lab_value_numeric"],
    "patient_assessments": ["hospitalization_id", "recorded_dttm", "assessment_category", "numerical_value"],
    "respiratory_support": ["hospitalization_id", "recorded_dttm", "device_category", "fio2_set"],
    "code_status": ["patient_id", "start_dttm", "code_status_category"],
}
SEVERITY_OPTIONAL_COLUMNS = {
    "labs": ["lab_collect_dttm", "reference_unit"],   # collection time preferred when filled; units for 08c
}
# Columns read when present (the study runs without them; notebook 00 says which are missing).
OPTIONAL_COLUMNS = {
    "hospitalization": ["hospitalization_joined_id"],               # 01: linked hospitalizations = one encounter
    "vitals": ["vital_name", "meas_site_name"],                     # MAP source checks (03, D1)
    "medication_admin_continuous": ["mar_action_group"],            # "not administered" records
}


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    # Return timestamps in UTC regardless of the computer's local zone.
    con.execute("SET TimeZone = 'UTC'")
    return con


DATA_SUFFIXES = {".parquet", ".pq", ".csv", ".gz", ".feather", ".arrow"}


def describe_folder(data_directory: Path | str) -> str:
    """File and subfolder NAMES (never contents) in data_directory, to diagnose a naming mismatch."""
    entries = sorted(Path(data_directory).iterdir(), key=lambda e: e.name.lower())
    files = [e.name for e in entries if e.is_file() and e.suffix.lower() in DATA_SUFFIXES]
    folders = [e.name + "/" for e in entries if e.is_dir() and not e.name.startswith(".")]

    def show(names):
        if not names:
            return "none"
        return ", ".join(names[:25]) + (f" … (+{len(names) - 25} more)" if len(names) > 25 else "")

    return f"Data files directly in {data_directory}: {show(files)}. Subfolders: {show(folders)}."


def resolve_table_path(data_directory: Path | str, table: str) -> Path:
    """Find the parquet file for one CLIF table.

    Accepts the standard name clif_<table>.parquet and the CLIF synthetic
    release names clif_<table>_2.1_beta.parquet / clif_<table>_2.1_concept.parquet
    (any letter case). The pattern is anchored so 'patient' never matches
    'patient_assessments'.
    """
    pattern = re.compile(rf"^clif_{re.escape(table)}(_2\.1_(beta|concept))?\.parquet$", re.IGNORECASE)
    matches = sorted(p for p in Path(data_directory).iterdir() if pattern.match(p.name))
    if not matches:
        raise FileNotFoundError(
            f"No file for CLIF table '{table}': expected clif_{table}.parquet directly inside "
            f"data_directory. {describe_folder(data_directory)}"
        )
    if len(matches) > 1:
        names = ", ".join(p.name for p in matches)
        raise ValueError(f"More than one file matches CLIF table '{table}': {names}")
    return matches[0]


def table_exists(cfg: StudyConfig, table: str) -> bool:
    try:
        resolve_table_path(cfg.data_directory, table)
        return True
    except FileNotFoundError:
        return False


def table_schema(con: duckdb.DuckDBPyConnection, path: Path) -> dict[str, str]:
    rows = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]).fetchall()
    return {name: dtype for name, dtype, *_ in rows}


def is_tz_aware_type(dtype: str) -> bool:
    """DuckDB type names for timestamps stored WITH a zone: 'TIMESTAMP WITH TIME ZONE',
    'TIMESTAMPTZ', and nanosecond 'TIMESTAMPTZ_NS'."""
    return "TIME ZONE" in dtype or dtype.startswith("TIMESTAMPTZ")


def timestamp_storage(dtype: str, filled: int) -> str | None:
    """How a timestamp column is stored, for notebook 00's mixed-storage stop: 'with zone' or 'without zone';
    None when the column holds no value, as nothing in it can be misread (buddy test round 2, 2026-12-13: an
    all-empty labs.lab_collect_dttm stored without a zone stopped a site whose other times have a zone)."""
    if not filled:
        return None
    return "with zone" if is_tz_aware_type(dtype) else "without zone"


def is_float_type(dtype: str) -> bool:
    """DuckDB floating-point / decimal types: an ID stored this way reads as '12345.0' as text."""
    return dtype.upper().startswith(("DOUBLE", "FLOAT", "REAL", "DECIMAL", "NUMERIC"))


def _id_text(col: str, dtype: str) -> str:
    """SQL for an ID column as text; 12345.0 -> '12345', the same text as an integer or text ID."""
    q = f'"{col}"'
    return f"CAST(CAST({q} AS BIGINT) AS VARCHAR)" if is_float_type(dtype) else f"CAST({q} AS VARCHAR)"


def _select_expr(col: str, dtype: str, site_tz: str) -> str:
    q = f'"{col}"'
    if col in ID_COLUMNS:
        return f"{_id_text(col, dtype)} AS {q}"
    if is_tz_aware_type(dtype):
        # Already UTC. The cast matters for TIMESTAMPTZ_NS (nanosecond), which DuckDB
        # would otherwise hand to pandas without its time zone.
        return f"CAST({q} AS TIMESTAMPTZ) AS {q}"
    if dtype.startswith("TIMESTAMP"):  # stored without a zone (TIMESTAMP, TIMESTAMP_NS, ...)
        return f"timezone('{site_tz}', CAST({q} AS TIMESTAMP)) AS {q}"
    if dtype == "DATE" and col.endswith("_dttm"):  # date only -> local midnight (CLIF date-only rule)
        return f"timezone('{site_tz}', CAST({q} AS TIMESTAMP)) AS {q}"
    return q


def _check_datetimes(df: pd.DataFrame, table: str, schema: dict[str, str]) -> pd.DataFrame:
    """Every *_dttm column must now be a UTC timestamp; fail with a clear message if not."""
    for col in df.columns:
        if not col.endswith("_dttm") or isinstance(df[col].dtype, pd.DatetimeTZDtype):
            continue
        if df[col].isna().all():  # optional column the site does not fill
            df[col] = pd.to_datetime(df[col], utc=True)
            continue
        raise TypeError(
            f"CLIF table '{table}' column '{col}' is stored as {schema.get(col, 'unknown')}, not a "
            "timestamp. CLIF 2.1 expects *_dttm columns as timestamps (UTC). Check notebook 00b and the "
            "site's ETL for this column."
        )
    return df


def read_table(
    cfg: StudyConfig,
    table: str,
    columns: list[str] | None = None,
    optional_columns: list[str] = (),
    where: str | None = None,
    hospitalization_ids: pd.Series | list | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
    patient_ids: pd.Series | list | None = None,
) -> pd.DataFrame:
    """Read selected columns/rows of a CLIF table into pandas.

    columns:            must exist; a missing one raises with the table name.
    optional_columns:   returned as NULL if the site does not have them.
    where:              SQL filter on the raw columns, e.g. "vital_category = 'temp_c'".
    hospitalization_ids: keep only these encounters (compared as text).
    patient_ids:        keep only these patients (compared as text; e.g. code_status, keyed by patient_id).
    """
    con = con or connect()
    path = resolve_table_path(cfg.data_directory, table)
    schema = table_schema(con, path)
    columns = list(columns or schema)
    missing = [c for c in columns if c not in schema]
    if missing:
        raise KeyError(f"CLIF table '{table}' ({path.name}) is missing required columns: {missing}")

    exprs = [_select_expr(c, schema[c], cfg.timezone) for c in columns]
    exprs += [
        _select_expr(c, schema[c], cfg.timezone) if c in schema else f'NULL AS "{c}"'
        for c in optional_columns
    ]
    filters = [f"({where})"] if where else []
    if hospitalization_ids is not None:
        ids = pd.DataFrame({"hospitalization_id": pd.Series(hospitalization_ids, dtype=str).unique()})
        con.register("_ids", ids)
        id_expr = _id_text("hospitalization_id", schema.get("hospitalization_id", "VARCHAR"))
        filters.append(f"{id_expr} IN (SELECT hospitalization_id FROM _ids)")
    if patient_ids is not None:
        pids = pd.DataFrame({"patient_id": pd.Series(patient_ids, dtype=str).unique()})
        con.register("_pids", pids)
        pid_expr = _id_text("patient_id", schema.get("patient_id", "VARCHAR"))
        filters.append(f"{pid_expr} IN (SELECT patient_id FROM _pids)")
    sql = f"SELECT {', '.join(exprs)} FROM read_parquet(?)"
    if filters:
        sql += " WHERE " + " AND ".join(filters)
    df = con.execute(sql, [str(path)]).df()
    for c in ID_COLUMNS:
        if c in df.columns:
            df[c] = df[c].astype("string")
    return _check_datetimes(df, table, schema)


def read_encounter_table(
    cfg: StudyConfig,
    table: str,
    columns: list[str],
    encounter_map: pd.DataFrame,
    optional_columns: list[str] = (),
    where: str | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Rows of a CLIF table for the cohort's encounters, keyed by `encounter_id`.

    encounter_map (notebook 01, intermediate/encounter_map.parquet): hospitalization_id ->
    encounter_id for every hospitalization linked into a cohort encounter. The rows of all linked
    hospitalizations are read (by hospitalization_id) and returned with `encounter_id` in place of
    `hospitalization_id`, so the analysis treats an ED visit and the inpatient stay that follows
    as one encounter.
    """
    cols = list(columns) if "hospitalization_id" in columns else ["hospitalization_id", *columns]
    df = read_table(cfg, table, cols, optional_columns=optional_columns, where=where,
                    hospitalization_ids=encounter_map["hospitalization_id"], con=con)
    emap = encounter_map[["hospitalization_id", "encounter_id"]].astype("string")
    df = df.merge(emap, on="hospitalization_id", how="inner", validate="many_to_one")
    rest = [c for c in df.columns if c not in ("hospitalization_id", "encounter_id")]
    return df[["encounter_id", *rest]]


def table_sql(
    cfg: StudyConfig, table: str, columns: list[str], con: duckdb.DuckDBPyConnection | None = None
) -> str:
    """A SQL subquery over one CLIF table with the same clean-up as read_table (text IDs,
    every timestamp as UTC TIMESTAMPTZ), for aggregate queries that run inside DuckDB.
    Use it instead of a bare read_parquet(): e.g. TIMESTAMPTZ_NS columns cannot take
    `+ INTERVAL 1 DAY` until they are cast."""
    con = con or connect()
    path = resolve_table_path(cfg.data_directory, table)
    schema = table_schema(con, path)
    missing = [c for c in columns if c not in schema]
    if missing:
        raise KeyError(f"CLIF table '{table}' ({path.name}) is missing required columns: {missing}")
    exprs = ", ".join(_select_expr(c, schema[c], cfg.timezone) for c in columns)
    quoted = str(path).replace("'", "''")
    return f"(SELECT {exprs} FROM read_parquet('{quoted}'))"


def row_count(cfg: StudyConfig, table: str, con: duckdb.DuckDBPyConnection | None = None) -> int:
    con = con or connect()
    path = resolve_table_path(cfg.data_directory, table)
    return con.execute("SELECT count(*) FROM read_parquet(?)", [str(path)]).fetchone()[0]


def category_counts(
    cfg: StudyConfig, table: str, column: str, con: duckdb.DuckDBPyConnection | None = None
) -> pd.DataFrame:
    """Rows per distinct value of a category column (aggregated inside DuckDB), in alphabetical order of the value
    (an empty value last). Not by count: in a shared table (00c) the place of a hidden row among rows sorted by
    count would tell its size (PHI audit 2026-12-13)."""
    con = con or connect()
    path = resolve_table_path(cfg.data_directory, table)
    return con.execute(
        f'SELECT "{column}" AS value, count(*) AS n_rows FROM read_parquet(?) GROUP BY 1 '
        "ORDER BY lower(CAST(value AS VARCHAR)) NULLS LAST, CAST(value AS VARCHAR)",
        [str(path)],
    ).df()


def mcide_permissible_values(table: str, column: str) -> list[str] | None:
    """Allowed CLIF 2.1 values for a column, from clifpy's packaged 2.1 schema."""
    path = Path(clifpy.__file__).parent / "schemas" / "2.1" / f"{table}_schema.yaml"
    schema = yaml.safe_load(path.read_text(encoding="utf-8"))
    for col in schema["columns"]:
        if col["name"] == column:
            return col.get("permissible_values")
    return None


# ---------------------------------------------------------------------------
# Files passed between notebooks (patient-level; stay in the intermediate folder)
# ---------------------------------------------------------------------------

def write_intermediate(cfg: StudyConfig, df: pd.DataFrame, name: str) -> Path:
    path = cfg.intermediate_dir / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


# Which notebook writes each patient-level file (for clearer "run this first" errors).
PRODUCED_BY = {
    "cohort": "01_cohort.py",
    "encounter_map": "01_cohort.py",
    "time_zero": "01_cohort.py",
    "comorbidities": "02_comorbidities.py",
    "hourly_map": "03_map_nee.py",
    "hourly_nee": "03_map_nee.py",
    "pressor_events": "03_map_nee.py",
    "survival": "05_survival.py",
    "severity": "08_severity_characteristics.py",
}


def read_intermediate(cfg: StudyConfig, name: str) -> pd.DataFrame:
    path = cfg.intermediate_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found in {cfg.intermediate_dir}. It is created by notebook "
            f"code/{PRODUCED_BY.get(name, '(an earlier notebook)')} - run that notebook (and the ones "
            "before it) first, or run everything in order with `uv run python run_all.py`."
        )
    return pd.read_parquet(path)
