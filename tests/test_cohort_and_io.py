"""Cohort checks and CLIF reading: linked encounters, one encounter per patient, unknown outcomes,
unique IDs, code clean-up, the ED diagnostic, floating-point IDs (invented data only)."""

import duckdb
import pandas as pd
import pytest
from conftest import hours

from utils.clif_io import read_encounter_table, read_table, timestamp_storage
from utils.cohort import arrest_dx_ids, build_cohort, check_unique_ids, clean_codes, ed_share, link_encounters
from utils.outputs import write_table


def _hosp(rows):
    """rows: (hospitalization_id, patient_id, joined_id, admission h, discharge h, age, discharge_category)."""
    return pd.DataFrame([{"hospitalization_id": h, "patient_id": p, "hospitalization_joined_id": j,
                          "admission_dttm": hours(a), "discharge_dttm": hours(d) if d is not None else pd.NaT,
                          "age_at_admission": age, "discharge_category": cat}
                         for h, p, j, a, d, age, cat in rows])


def _pat(ids, sex="Female"):
    return pd.DataFrame({"patient_id": ids, "sex_category": sex, "race_category": "White",
                         "ethnicity_category": "Non-Hispanic"})


def _adt(rows):
    """rows: (encounter_id, location_category, in h)."""
    return pd.DataFrame([{"encounter_id": e, "location_category": c, "in_dttm": hours(h)} for e, c, h in rows])


def test_hospitalizations_sharing_a_joined_id_are_one_encounter():   # study decision 2026-12-10 (J)
    hosp = _hosp([("1", "P1", "J1", 0, 2, 60, "Home"),               # ED encounter
                  ("2", "P1", "J1", 2, 100, None, "Expired"),        # inpatient stay that follows
                  ("3", "P2", None, 0, 50, 70, "Home")])             # not linked
    enc, emap = link_encounters(hosp)
    e = enc.set_index("encounter_id")
    assert sorted(e.index) == ["3", "J1"] and e.loc["J1", "n_linked_hospitalizations"] == 2
    # age and admission from the first hospitalization, discharge and outcome from the last
    assert e.loc["J1", "age_at_admission"] == 60 and e.loc["J1", "admission_dttm"] == hours(0)
    assert e.loc["J1", "discharge_dttm"] == hours(100) and e.loc["J1", "discharge_category"] == "Expired"
    assert dict(zip(emap["hospitalization_id"], emap["encounter_id"])) == {"1": "J1", "2": "J1", "3": "3"}


def test_a_joined_id_across_two_patients_stops_the_run():
    with pytest.raises(ValueError, match="different patients"):
        link_encounters(_hosp([("1", "P1", "J1", 0, 2, 60, "Home"), ("2", "P2", "J1", 2, 9, 60, "Home")]))


def test_an_ed_visit_in_a_linked_hospitalization_counts_and_each_patient_counts_once():
    hosp = _hosp([("1", "P1", "J1", 0, 2, 60, "Home"), ("2", "P1", "J1", 2, 100, 60, "Expired"),
                  ("3", "P1", None, 500, 600, 61, "Home"),           # P1 again later: not the first encounter
                  ("4", "P2", None, 0, 50, 70, "Hospice"),           # hospice = survivor
                  ("5", "P3", None, 0, 50, 70, "Still Admitted"),    # outcome unknown
                  ("6", "P4", None, 0, 50, 70, "missing"),           # outcome unknown (any case)
                  ("7", "P5", None, 0, 50, 70, "Home")])             # sex missing
    enc, _ = link_encounters(hosp)
    adt = _adt([("J1", "ed", 0), ("J1", "icu", 3), ("3", "ed", 500), ("3", "icu", 501), ("4", "icu", 1),
                ("5", "icu", 1), ("6", "icu", 1), ("7", "icu", 1)])
    pat = pd.concat([_pat(["P1", "P2", "P3", "P4"]), _pat(["P5"], sex=None)])
    cohort, funnel = build_cohort(enc, pat, adt, {"J1", "3", "4", "5", "6", "7"})
    assert sorted(cohort["encounter_id"]) == ["4", "J1"]
    c = cohort.set_index("encounter_id")["survived_to_discharge"]
    assert not c["J1"] and c["4"]
    f = dict(zip(funnel["Step"].str.strip(), funnel["Encounters"]))
    assert f["excluded: not the patient's first qualifying encounter"] == 1
    assert f["excluded: sex missing"] == 1
    assert f["excluded: outcome unknown (discharge category missing, 'Missing' or 'Still Admitted')"] == 2
    assert f["FINAL analytic cohort"] == 2


def test_a_repeated_hospitalization_or_patient_id_stops_the_cohort():   # code review item 4
    hosp = _hosp([("1", "P1", None, 0, 2, 60, "Home")])
    with pytest.raises(ValueError, match="repeated hospitalization_id"):
        check_unique_ids(pd.concat([hosp, hosp]), _pat(["P1"]))
    with pytest.raises(ValueError, match="repeated patient_id"):
        check_unique_ids(hosp, pd.concat([_pat(["P1"])] * 2))


def test_codes_lose_dots_and_spaces():
    assert clean_codes(pd.Series([" i46.9", "I49. 01", "427.5"])).tolist() == ["I469", "I4901", "4275"]
    dx = pd.DataFrame({"encounter_id": ["1", "2"], "diagnosis_code": ["I46.9 ", "427.5"],
                       "diagnosis_code_format": ["ICD10CM", "ICD9CM"]})
    assert arrest_dx_ids(dx) == {"1", "2"}


def test_ed_share_flags_sites_that_store_ed_visits_separately():   # code review item 11
    assert ed_share({"1", "2", "3", "4"}, {"1", "2", "3", "4"}, {"1"}) == 0.25
    assert ed_share(set(), {"1"}, {"1"}) is None


def test_floating_point_ids_read_as_whole_numbers(make_cfg, tmp_path):   # code review item 5
    con = duckdb.connect()
    con.execute(f"""COPY (SELECT 12345.0::DOUBLE AS hospitalization_id, TIMESTAMPTZ '2030-01-01 08:00:00+00' AS
                    recorded_dttm, 'map' AS vital_category, 70.0 AS vital_value)
                    TO '{tmp_path / "clif_vitals.parquet"}' (FORMAT parquet)""")
    cfg = make_cfg()
    out = read_table(cfg, "vitals", ["hospitalization_id", "vital_value"], hospitalization_ids=["12345"])
    assert out["hospitalization_id"].tolist() == ["12345"]


def test_rows_of_linked_hospitalizations_come_back_under_the_encounter(make_cfg, tmp_path):
    con = duckdb.connect()
    con.execute(f"""COPY (SELECT * FROM (VALUES ('1', 70.0), ('2', 80.0), ('9', 90.0)) t(hospitalization_id, vital_value))
                    TO '{tmp_path / "clif_vitals.parquet"}' (FORMAT parquet)""")
    emap = pd.DataFrame({"hospitalization_id": ["1", "2"], "encounter_id": ["J1", "J1"]})
    out = read_encounter_table(make_cfg(), "vitals", ["vital_value"], emap)
    assert list(out.columns) == ["encounter_id", "vital_value"]
    assert out["encounter_id"].tolist() == ["J1", "J1"] and sorted(out["vital_value"]) == [70.0, 80.0]


def test_identifier_columns_are_never_written_to_a_shared_file(make_cfg):
    with pytest.raises(ValueError, match="identifier column"):
        write_table(make_cfg(), pd.DataFrame({"encounter_id": ["J1"], "Patients": ["0"]}), "01x_test")


def test_an_empty_timestamp_column_does_not_count_for_the_mixed_storage_stop():   # buddy test round 2, 2026-12-13
    # Notebook 00 stops when the study's timestamps are stored partly with, partly without a time zone. A column
    # with no value cannot be misread: an all-empty one stored without a zone must not stop a site whose other
    # timestamps have a zone (and the only way past the stop turns the check off for every column).
    assert timestamp_storage("TIMESTAMP", 0) is None
    assert timestamp_storage("TIMESTAMP WITH TIME ZONE", 0) is None
    assert timestamp_storage("TIMESTAMP", 3) == "without zone"
    assert timestamp_storage("TIMESTAMP_NS", 3) == "without zone"
    assert timestamp_storage("TIMESTAMP WITH TIME ZONE", 3) == "with zone"
    assert timestamp_storage("TIMESTAMPTZ_NS", 3) == "with zone"
