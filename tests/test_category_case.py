"""Category values in another letter case ('imv', 'female', 'icd10cm') are read as the CLIF 2.1
spelling, and column names are matched in any case (utils/clif_io.py). Every value here is invented."""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils.clif_io import (
    _canonical_source,
    connect,
    mcide_permissible_values,
    read_encounter_table,
    read_table,
    table_schema,
    table_sql,
)
from utils.cohort import arrest_rows


def _write(path, columns):
    pq.write_table(pa.table(columns), path)


def test_lowercase_device_category_is_read_as_clif_and_found_by_where(make_cfg, tmp_path):
    _write(tmp_path / "clif_respiratory_support.parquet", {
        "hospitalization_id": ["1", "2", "3", "4"],
        "device_category": ["imv", " IMV ", "room air", "Ventilator-ish"],
    })
    cfg = make_cfg()
    df = read_table(cfg, "respiratory_support", ["hospitalization_id", "device_category"])
    assert df["device_category"].tolist() == ["IMV", "IMV", "Room Air", "Ventilator-ish"]  # unknown kept
    imv = read_table(cfg, "respiratory_support", ["hospitalization_id"], where="device_category = 'IMV'")
    assert imv["hospitalization_id"].tolist() == ["1", "2"]


def test_lowercase_diagnosis_format_still_finds_the_arrest_codes(make_cfg, tmp_path):
    _write(tmp_path / "clif_hospital_diagnosis.parquet", {
        "hospitalization_id": ["1", "2", "3", "4"],
        "diagnosis_code": ["I46.9", "I46.9", "427.5", "I46.9"],
        "diagnosis_code_format": ["icd10cm", "ICD-10-CM", "icd9cm", "icd9"],
        "poa_present": [1, 1, 1, 1],
    })
    dx = read_table(make_cfg(), "hospital_diagnosis",
                    ["hospitalization_id", "diagnosis_code", "diagnosis_code_format", "poa_present"])
    assert dx["diagnosis_code_format"].tolist() == ["ICD10CM", "ICD10CM", "ICD9CM", "icd9"]
    assert arrest_rows(dx).tolist() == [True, True, True, False]   # 'icd9' is not a CLIF value


def test_sex_and_discharge_values(make_cfg, tmp_path):
    _write(tmp_path / "clif_patient.parquet", {
        "patient_id": ["1", "2", "3"], "sex_category": ["female", "MALE", None]})
    _write(tmp_path / "clif_hospitalization.parquet", {
        "hospitalization_id": ["1", "2", "3"], "discharge_category": [" EXPIRED ", "hospice", "home"]})
    cfg = make_cfg()
    sex = read_table(cfg, "patient", ["patient_id", "sex_category"])["sex_category"]
    assert sex.tolist()[:2] == ["Female", "Male"] and pd.isna(sex.iloc[2])
    assert read_table(cfg, "hospitalization", ["discharge_category"])["discharge_category"].tolist() == [
        "Expired", "Hospice", "Home"]


def test_table_sql_returns_clif_spelling(make_cfg, tmp_path):
    _write(tmp_path / "clif_vitals.parquet", {
        "hospitalization_id": ["1", "2", "3"], "vital_category": ["MAP", "map", "Temp_C"],
        "vital_value": [70.0, 80.0, 37.0]})
    con = connect()
    sub = table_sql(make_cfg(), "vitals", ["hospitalization_id", "vital_category", "vital_value"], con)
    n = con.execute(f"SELECT count(*) FROM {sub} WHERE vital_category = 'map'").fetchone()[0]
    assert n == 2


def test_files_already_in_clif_spelling_are_read_with_the_plain_query(tmp_path):
    path = tmp_path / "clif_respiratory_support.parquet"
    _write(path, {"hospitalization_id": ["1"], "device_category": ["IMV"]})
    con = connect()
    schema = table_schema(con, path)
    assert _canonical_source(con, path, "respiratory_support", schema, ["device_category"]) == "read_parquet(?)"


def test_only_columns_the_query_uses_are_rewritten(tmp_path):
    path = tmp_path / "clif_respiratory_support.parquet"
    _write(path, {"hospitalization_id": ["1"], "device_category": ["imv"]})
    con = connect()
    schema = table_schema(con, path)
    assert _canonical_source(con, path, "respiratory_support", schema, ["hospitalization_id"]) == "read_parquet(?)"
    assert "CASE" in _canonical_source(con, path, "respiratory_support", schema, ["hospitalization_id"],
                                       where="device_category = 'IMV'")


def test_mixed_case_column_names_are_found_with_id_filters(make_cfg, tmp_path):
    _write(tmp_path / "clif_patient.parquet", {
        "Patient_ID": [1.0, 2.0], "Sex_Category": ["female", "Male"]})
    df = read_table(make_cfg(), "patient", ["patient_id", "sex_category"], patient_ids=["1", "2"],
                    where="sex_category = 'Female'")
    assert list(df.columns) == ["patient_id", "sex_category"]
    assert df["patient_id"].tolist() == ["1"] and df["sex_category"].tolist() == ["Female"]


def test_encounter_rows_with_mixed_case_columns(make_cfg, tmp_path):
    _write(tmp_path / "clif_vitals.parquet", {
        "Hospitalization_ID": ["1", "2", "9"], "Vital_Category": ["MAP", "map", "map"],
        "vital_value": [70.0, 80.0, 90.0]})
    emap = pd.DataFrame({"hospitalization_id": ["1", "2"], "encounter_id": ["J1", "J1"]})
    out = read_encounter_table(make_cfg(), "vitals", ["vital_category", "vital_value"], emap,
                               where="vital_category = 'map'")
    assert list(out.columns) == ["encounter_id", "vital_category", "vital_value"]
    assert out["vital_category"].tolist() == ["map", "map"] and sorted(out["vital_value"]) == [70.0, 80.0]


def test_permissible_values_for_a_table_without_a_clifpy_schema_is_none():
    assert mcide_permissible_values("no_such_table", "anything") is None
    assert "IMV" in mcide_permissible_values("respiratory_support", "device_category")
