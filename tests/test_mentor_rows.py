"""08a rows added after the mentor review (2026-12-12): year of time zero, transfer from another hospital,
comatose, inotropes, temperature and limitation-of-care orders, with their small-cell rules. Every number and
date in these tests is invented."""

import duckdb
import numpy as np
import pandas as pd
from conftest import T0, hours

from utils.characteristics import (
    ERA_COLS,
    characteristics_table,
    code_status_features,
    era_flags,
    fahrenheit_share,
    inotrope_flag,
    missingness_table,
    row_spec,
    temperature_features,
    transfer_flag,
    yes_no,
)
from utils.clif_io import read_table
from utils.disclosure_specs import audit_tables, protect_tables

NAN = np.nan
A08, B08 = "08a_characteristics_by_outcome_and_disposition", "08b_missingness"
SPEC = row_spec(65, 1)


def _t0(ids):
    return pd.DataFrame({"encounter_id": list(ids), "time_zero_dttm": [T0] * len(ids)})


def _spec_for(*cols):
    """The row_spec rows of these values, each under its section (labels exactly as notebook 08 writes them)."""
    out, section = [], None
    for r in SPEC:
        if r[2] == "section":
            section = r
        elif r[0] in cols:
            if section is not None:
                out.append(section)
                section = None
            out.append(r)
    return out


def _patients(rows):
    """rows: (group, number of patients, values) -> a patient frame like characteristics.patient_frame's."""
    recs = []
    for group, n, values in rows:
        recs += [{"group": group, "died": group == "Died", **values}] * n
    return pd.DataFrame(recs, index=pd.Index([f"P{i}" for i in range(len(recs))], name="encounter_id"))


def _tables(d, *cols):
    spec = _spec_for(*cols)
    return {A08: characteristics_table(d, spec), B08: missingness_table(d, spec)}


def _relabel(t, old_prefix, new_label):
    a = t[A08].copy()
    a.loc[a["Variable"].str.startswith(old_prefix), "Variable"] = new_label
    return {**t, A08: a}


# ---- Values per patient ---------------------------------------------------------------------------

def test_year_of_time_zero_is_counted_in_site_time_and_every_patient_has_one_bin():
    t0 = pd.DataFrame({"encounter_id": ["A", "B", "C", "D"],
                       "time_zero_dttm": pd.to_datetime(["2020-01-01 03:00", "2021-12-31 12:00", "2022-01-01 06:30",
                                                         "2015-06-01 12:00"], utc=True)})
    f = era_flags(t0, ["A", "B", "C", "D"], "America/Chicago")
    assert f.loc["A"].tolist() == [1.0, 0.0, 0.0]      # 2019-12-31 21:00 in Chicago
    assert f.loc["B"].tolist() == [0.0, 1.0, 0.0]
    assert f.loc["C"].tolist() == [0.0, 0.0, 1.0]      # 2022-01-01 00:30 in Chicago
    assert f.loc["D"].tolist() == [1.0, 0.0, 0.0]
    assert (f[list(ERA_COLS)].sum(axis=1) == 1).all()
    labels = [r[1] for r in _spec_for(*ERA_COLS)]
    assert labels == ["Year of ED arrival (site time)", "Before 2020, n (%)", "2020–2021, n (%)", "2022 or later, n (%)"]


def test_transfer_is_admission_type_osh_and_empty_when_the_site_has_no_type():
    f = transfer_flag(pd.Series({"A": " OSH", "B": "ed", "C": None}), ["A", "B", "C", "D"])
    assert f.tolist() == [1.0, 0.0, 0.0, 0.0]          # a missing type (C) or no row (D) counts as no
    assert transfer_flag(pd.Series({"A": None, "B": None}), ["A", "B"]).isna().all()


def test_comatose_is_a_first_gcs_motor_below_6_and_a_missing_score_counts_as_no():
    gcs = pd.Series([3.0, 5.0, 6.0, NAN])
    assert yes_no(gcs < 6, gcs).tolist() == [1.0, 1.0, 0.0, 0.0]
    none = pd.Series([NAN, NAN])
    assert yes_no(none < 6, none).isna().all()         # no GCS at all (no patient_assessments): row left empty


def test_inotrope_is_a_dose_above_0_charted_in_hours_0_to_72_that_is_not_a_stop():
    ids = list("ABCDEFGH")
    med = pd.DataFrame({
        "encounter_id": ids,
        "med_category": ["dobutamine", "milrinone", "milrinone", "dobutamine", "milrinone", "milrinone",
                         "norepinephrine", "milrinone"],
        "admin_dttm": [hours(2), hours(-1), hours(3), hours(5), hours(71.5), hours(72), hours(1), hours(4)],
        "med_dose": [5.0, 0.25, 0.25, 0.0, 0.375, 0.5, 0.1, 0.25],
        "med_dose_unit": ["mcg/kg/min"] * 8,
        "mar_action_category": ["start", "start", "stop", "start", "rate change", "start", "start", "start"],
        "mar_action_group": ["administered"] * 7 + ["not_administered"],
    })
    # A yes; B before time zero; C a stop; D dose 0; E yes at 71.5 h; F at 72 h (outside); G not an inotrope; H not given
    assert inotrope_flag(med, _t0(ids), ids).tolist() == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def test_temperature_follows_the_temperature_study_rules():
    v = pd.DataFrame({
        "encounter_id": ["A"] * 5 + ["B", "D"],
        "vital_category": ["temp_c"] * 7,
        "recorded_dttm": [hours(-1), hours(5), hours(10), hours(30), hours(80), hours(2), hours(3)],
        "vital_value": [32.0, 33.4, 98.6, 38.2, 39.5, 25.0, 37.7],
    })
    f = temperature_features(v, _t0("ABCD"), list("ABCD"))
    # A: before time zero, a value in °F and one after 72 h are left out
    assert f.loc["A", "temp_min_0_24"] == 33.4 and f.loc["A", "temp_max_0_72"] == 38.2
    assert f["fever_0_72"].tolist() == [1.0, 0.0, 0.0, 0.0]          # 37.7 is not above 37.7 (D)
    assert f.loc[["B", "C"], ["temp_min_0_24", "temp_max_0_72"]].isna().all().all()   # B: 25.0 is out of range
    assert temperature_features(v.iloc[:0], _t0("AB"), ["A", "B"])["fever_0_72"].isna().all()
    assert fahrenheit_share(pd.DataFrame({"vital_category": ["temp_c"] * 4,
                                          "vital_value": [98.6, 99.1, 37.0, 36.8]})) == 0.5


def test_limitation_of_care_counts_orders_from_time_zero_to_discharge_and_by_72_h():
    cohort = pd.DataFrame({"encounter_id": list("ABCDEF"), "patient_id": [f"p{i}" for i in range(1, 7)],
                           "discharge_dttm": [hours(200)] * 4 + [hours(50), pd.NaT]})
    cs = pd.DataFrame({
        "patient_id": ["p1", "p2", "p3", "p4", "p5", "p6", "p6", "p9"],
        "start_dttm": [hours(10), hours(100), hours(10), hours(-48), hours(60), hours(80), hours(5), hours(1)],
        "code_status_category": ["DNR/DNI", "AND", "Full", "DNR", "DNR", "DNI_only", "Presume Full", "DNR"],
    })
    # A by 72 h; B after 72 h, before discharge; C full code; D before time zero; E after discharge;
    # F: no discharge time, so the stay ends at 72 h (DNI_only at 80 h is not counted); p9 is not in the cohort
    f = code_status_features(cs, cohort, _t0("ABCDEF"))
    assert f["limit_72"].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert f["limit_stay"].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert code_status_features(None, cohort, _t0("ABCDEF")).isna().all().all()            # no table
    assert code_status_features(cs[cs["patient_id"] == "p9"], cohort, _t0("ABCDEF")).isna().all().all()


def test_a_table_keyed_by_patient_is_read_for_the_cohort_patients_only(make_cfg, tmp_path):
    con = duckdb.connect()
    con.execute(f"""COPY (SELECT * FROM (VALUES (1.0, 'DNR'), (2.0, 'Full')) t(patient_id, code_status_category))
                    TO '{tmp_path / "clif_code_status.parquet"}' (FORMAT parquet)""")
    out = read_table(make_cfg(), "code_status", ["patient_id", "code_status_category"], patient_ids=["1"])
    assert out["patient_id"].tolist() == ["1"] and out["code_status_category"].tolist() == ["DNR"]


# ---- Small cells (invented numbers) ---------------------------------------------------------------

def test_an_empty_yes_no_row_is_not_taken_for_a_section():
    # No admission type at the site: the transfer row is empty. The median below it must still be tied to its 08b
    # row: Hospice has 12 patients, the median is shown (>= 11 with a value), so the hidden missing count is 1.
    d = _patients([("Died", 120, {"transfer_in": NAN, "hours_arrival_to_icu": 2.0}),
                   ("Home", 150, {"transfer_in": NAN, "hours_arrival_to_icu": 3.0}),
                   ("Facility or other", 80, {"transfer_in": NAN, "hours_arrival_to_icu": 4.0}),
                   ("Hospice", 11, {"transfer_in": NAN, "hours_arrival_to_icu": 5.0}),
                   ("Hospice", 1, {"transfer_in": NAN, "hours_arrival_to_icu": NAN})])
    t = _tables(d, "transfer_in", "hours_arrival_to_icu")
    a = t[A08]
    row = a.index[a["Variable"].str.startswith("Transferred")][0]
    assert (a.loc[row, ["Overall", "Died", "Hospice"]] == "").all()
    assert a.loc[a["Variable"].str.startswith("Hours from ED"), "Hospice"].iloc[0] != "—"
    assert audit_tables(t)
    assert not audit_tables(protect_tables(t))


def test_comatose_patients_are_among_those_with_a_gcs_motor_score():
    # Home: 120 with a score, 115 comatose, so 5 with a score of 6 (not comatose) could be worked out.
    rows = []
    for group, missing, coma, awake in (("Died", 20, 80, 20), ("Home", 30, 115, 5), ("Facility or other", 20, 40, 20),
                                        ("Hospice", 12, 26, 12)):
        rows += [(group, missing, {"gcs_motor_first": NAN, "comatose": 0.0}),
                 (group, coma, {"gcs_motor_first": 3.0, "comatose": 1.0}),
                 (group, awake, {"gcs_motor_first": 6.0, "comatose": 0.0})]
    t = _tables(_patients(rows), "gcs_motor_first", "comatose")
    assert audit_tables(t)
    assert not audit_tables(_relabel(t, "Comatose", "Unlinked yes / no row, n (%)"))   # the flag comes from the link
    assert not audit_tables(protect_tables(t))


def test_fever_patients_are_among_those_with_a_temperature():
    rows = []
    for group, missing, fever, normal in (("Died", 20, 60, 40), ("Home", 30, 115, 5), ("Facility or other", 20, 40, 20),
                                          ("Hospice", 12, 26, 12)):
        rows += [(group, missing, {"temp_min_0_24": NAN, "temp_max_0_72": NAN, "fever_0_72": 0.0}),
                 (group, fever, {"temp_min_0_24": 36.0, "temp_max_0_72": 38.5, "fever_0_72": 1.0}),
                 (group, normal, {"temp_min_0_24": 36.0, "temp_max_0_72": 37.0, "fever_0_72": 0.0})]
    t = _tables(_patients(rows), "temp_min_0_24", "temp_max_0_72", "fever_0_72")
    assert audit_tables(t)
    assert not audit_tables(_relabel(t, "Fever", "Unlinked yes / no row, n (%)"))
    assert not audit_tables(protect_tables(t))


def test_limitation_of_care_by_72_h_is_among_those_during_the_stay():
    # Home: 45 during the stay, 40 by 72 h, so 5 ordered after 72 h could be worked out.
    rows = []
    for group, early, late, never in (("Died", 60, 20, 40), ("Home", 40, 5, 105), ("Facility or other", 20, 15, 45),
                                      ("Hospice", 15, 15, 20)):
        rows += [(group, early, {"limit_72": 1.0, "limit_stay": 1.0}), (group, late, {"limit_72": 0.0, "limit_stay": 1.0}),
                 (group, never, {"limit_72": 0.0, "limit_stay": 0.0})]
    t = _tables(_patients(rows), "limit_72", "limit_stay")
    assert audit_tables(t)
    assert not audit_tables(_relabel(t, "Limitation of care (a DNR, DNI or AND order) during", "Unlinked row, n (%)"))
    assert not audit_tables(protect_tables(t))


def test_the_cohort_transfers_are_among_the_transfers_kept_at_step_4b_in_01f():
    rows = [("Died", 12, {"transfer_in": 1.0}), ("Died", 108, {"transfer_in": 0.0}),
            ("Home", 13, {"transfer_in": 1.0}), ("Home", 127, {"transfer_in": 0.0}),
            ("Facility or other", 70, {"transfer_in": 0.0}), ("Hospice", 50, {"transfer_in": 0.0})]
    t = _tables(_patients(rows), "transfer_in")
    kept = "Kept at 01b step 4b (first ICU admission 0 to 24 h after ED arrival)"
    f01 = pd.DataFrame({"Admission type": ["ed", "osh", "facility", "direct", "elective", "other", "another value",
                                           "missing", "Total"],
                        kept: ["300", "30", "20", "15", "0", "0", "0", "35", "400"]})
    assert not audit_tables(t)
    both = {"01f_admission_type": f01, **t}           # 30 kept at step 4b, 25 in the cohort: 5 left out later
    assert audit_tables(both)
    assert not audit_tables(protect_tables(both))


def test_the_years_of_time_zero_add_up_to_each_column():
    # Hospice: 5 before 2020 (hidden), 20 and 25 after. Hiding a second cell in the same row is not enough: the
    # years add up to the column's N, so a second year of the Hospice column (or its N) must go too.
    rows = []
    for group, counts in (("Died", (40, 40, 40)), ("Home", (50, 50, 50)), ("Facility or other", (26, 27, 27)),
                          ("Hospice", (5, 20, 25))):
        for k, n in enumerate(counts):
            rows.append((group, n, {c: float(j == k) for j, c in enumerate(ERA_COLS)}))
    t = _tables(_patients(rows), *ERA_COLS)
    a = protect_tables(t)[A08]
    assert not audit_tables({A08: a, B08: t[B08]})
    years = a["Variable"].isin(["Before 2020, n (%)", "2020–2021, n (%)", "2022 or later, n (%)"])
    hospice_n = a.loc[a["Variable"] == "N", "Hospice"].iloc[0]
    assert (a.loc[years, "Hospice"] == "—").sum() >= 2 or hospice_n == "—"


def test_00c_lists_category_values_alphabetically_not_by_count(make_cfg, tmp_path):
    # PHI audit 2026-12-13: sorted by count, the place of a hidden row would tell its size.
    from utils.clif_io import category_counts
    con = duckdb.connect()
    con.execute(f"""COPY (SELECT * FROM (VALUES ('Home'), ('Home'), ('Home'), ('expired'), ('Hospice'), ('Hospice'),
                    (NULL), ('Acute Care Hospital')) t(discharge_category))
                    TO '{tmp_path / "clif_hospitalization.parquet"}' (FORMAT parquet)""")
    out = category_counts(make_cfg(), "hospitalization", "discharge_category")
    assert out["value"].tolist()[:4] == ["Acute Care Hospital", "expired", "Home", "Hospice"]
    assert out["value"].isna().tolist() == [False] * 4 + [True]        # an empty value last
    assert out["n_rows"].tolist() == [1, 1, 3, 2, 1]
