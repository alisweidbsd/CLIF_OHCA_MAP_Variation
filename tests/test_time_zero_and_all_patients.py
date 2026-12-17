"""Time zero = ED arrival (01, 01d), the pre-ICU rows of 08a, the all-patients course (09j) and the
prior-hypertension subgroup of 09e (user decisions 2026-12-11). Every number here is invented."""

import duckdb
import numpy as np
import pandas as pd
import pytest
from conftest import T0, hours

from utils import course as cs
from utils.hemodynamics import hourly_map
from utils.characteristics import characteristics_table, missingness_table, pre_icu_features
from utils.cohort import build_cohort, link_encounters
from utils.disclosure_specs import audit_tables, protect_tables
from utils.outputs import fmt_count
from utils.time_zero import (
    SOURCE_ED,
    SOURCE_ICU,
    SOURCE_VITAL,
    arrival_times,
    first_location_time,
    first_vitals_near_arrival,
    icu_band,
    time_zero_summary,
    time_zero_table,
)


def _s(d):
    return pd.Series({k: (hours(v) if v is not None else pd.NaT) for k, v in d.items()})


# ---- Time zero (utils/time_zero.py) --------------------------------------------------------------

def test_time_zero_is_ed_arrival_or_an_earlier_vital_sign():
    ed, icu = _s({"A": 0, "B": 0, "C": 0}), _s({"A": 3, "B": 2, "C": 30})
    vital = _s({"A": -0.5, "B": 0.25})          # A: charted before registration; B: after it; C: none
    t = time_zero_table(["A", "B", "C"], ed, icu, vital, "ed_or_first_vital").set_index("encounter_id")
    assert t.loc["A", "time_zero_dttm"] == hours(-0.5) and t.loc["A", "time_zero_source"] == SOURCE_VITAL
    assert t.loc["B", "time_zero_dttm"] == hours(0) and t.loc["B", "time_zero_source"] == SOURCE_ED
    assert t.loc["A", "hours_arrival_to_icu"] == 3.5 and t.loc["C", "hours_arrival_to_icu"] == 30
    adt_only = time_zero_table(["A"], ed, icu, vital, "adt_ed").set_index("encounter_id")
    assert adt_only.loc["A", "time_zero_dttm"] == hours(0)
    v1 = time_zero_table(["A"], ed, icu, vital, "icu_admission").set_index("encounter_id")
    assert v1.loc["A", "time_zero_dttm"] == hours(3) and v1.loc["A", "time_zero_source"] == SOURCE_ICU
    assert v1.loc["A", "hours_arrival_to_icu"] == 3.5      # ED arrival is still reported (01d, 08a)


def test_the_first_vital_ignores_old_readings_height_weight_and_empty_values(make_cfg, tmp_path):
    rows = [("1", -2.0, "heart_rate", 80.0),     # older than the 60 min look-back: ignored
            ("1", -0.75, "weight_kg", 70.0),     # not a physiologic vital sign
            ("1", -0.6, "map", None),            # no value
            ("1", -0.25, "sbp", 120.0),          # the first one
            ("1", 1.0, "spo2", 97.0),
            ("2", 0.5, "respiratory_rate", 18.0)]
    df = pd.DataFrame(rows, columns=["hospitalization_id", "h", "vital_category", "vital_value"])
    df["recorded_dttm"] = [hours(h) for h in df["h"]]
    con = duckdb.connect()
    con.register("v", df.drop(columns="h"))
    con.execute(f"COPY (SELECT * FROM v) TO '{tmp_path / 'clif_vitals.parquet'}' (FORMAT parquet)")
    emap = pd.DataFrame({"hospitalization_id": ["1", "2"], "encounter_id": ["E1", "E2"]})
    arrivals = pd.DataFrame({"encounter_id": ["E1", "E2"], "ed_arrival_dttm": [T0, T0]})
    fv = first_vitals_near_arrival(make_cfg(), arrivals, emap, 60)
    assert fv["E1"] == hours(-0.25) and fv["E2"] == hours(0.5)
    assert str(fv.dt.tz) == "UTC"


def _cohort_inputs():
    enc = pd.DataFrame({"encounter_id": ["1", "2", "3", "4"], "patient_id": ["P1", "P2", "P3", "P4"],
                        "admission_dttm": [T0] * 4, "discharge_dttm": [hours(100)] * 4,
                        "age_at_admission": [60] * 4, "discharge_category": ["Home"] * 4})
    pat = pd.DataFrame({"patient_id": ["P1", "P2", "P3", "P4"], "sex_category": "Male"})
    adt = pd.DataFrame([{"encounter_id": e, "location_category": c, "in_dttm": hours(h) if h is not None else pd.NaT}
                        for e, c, h in [("1", "ed", 0), ("1", "icu", 3),        # kept
                                        ("2", "ed", 0), ("2", "icu", 30),       # ICU 30 h after ED arrival
                                        ("3", "ed", 5), ("3", "icu", 2),        # ICU before ED arrival
                                        ("4", "ed", None), ("4", "icu", 1)]])   # no ED arrival time
    return enc, pat, adt


def test_the_cohort_keeps_icu_admission_within_24_h_of_ed_arrival():
    enc, pat, adt = _cohort_inputs()
    cohort, funnel = build_cohort(enc, pat, adt, {"1", "2", "3", "4"}, max_ed_to_icu_h=24)
    assert cohort["encounter_id"].tolist() == ["1"]
    f = dict(zip(funnel["Step"].str.strip(), funnel["Encounters"]))
    assert f["ICU admission within 24 h of ED arrival"] == 1
    assert f["excluded: first ICU admission before the ED arrival time, more than 24 h after it, or a time missing"] == 3
    _, v1 = build_cohort(enc, pat, adt, {"1", "2", "3", "4"}, max_ed_to_icu_h=None)   # v1: no such step
    assert not v1["Step"].str.contains("of ED arrival").any()


def test_step_4b_counts_from_ed_arrival_by_the_rule_so_icu_is_within_24_h_of_time_zero():
    # (code review 2026-12-12) An earlier vital sign moves ED arrival (and time zero) back, so step 4b uses it.
    enc, pat, _ = _cohort_inputs()
    adt = pd.DataFrame([{"encounter_id": e, "location_category": c, "in_dttm": hours(h)}
                        for e, c, h in [("1", "ed", 0), ("1", "icu", 23.5),   # 24.5 h after a vital at -1 h
                                        ("2", "ed", 0), ("2", "icu", 23.5),   # no earlier vital: 23.5 h
                                        ("3", "ed", 1), ("3", "icu", 0.5),    # ICU before the ADT ED time,
                                        ("4", "ed", 0), ("4", "icu", 2)]])    # but after a vital at 0 h
    vital = _s({"1": -1, "3": 0})
    ids = ["1", "2", "3", "4"]
    arrival = arrival_times(ids, first_location_time(adt, "ed"), vital, "ed_or_first_vital")
    cohort, _ = build_cohort(enc, pat, adt, set(ids), max_ed_to_icu_h=24, arrival=arrival)
    assert sorted(cohort["encounter_id"]) == ["2", "3", "4"]
    t = time_zero_table(cohort["encounter_id"], first_location_time(adt, "ed"), first_location_time(adt, "icu"),
                        vital, "ed_or_first_vital")
    assert t["hours_arrival_to_icu"].between(0, 24).all()
    adt_rule, _ = build_cohort(enc, pat, adt, set(ids), max_ed_to_icu_h=24,
                               arrival=arrival_times(ids, first_location_time(adt, "ed"), vital, "adt_ed"))
    assert sorted(adt_rule["encounter_id"]) == ["1", "2", "4"]


def test_an_encounter_takes_its_outcome_from_the_stay_with_a_discharge_at_equal_admission_times():
    # (code review 2026-12-12) Some EHRs stamp the inpatient admission with the ED arrival time.
    hosp = pd.DataFrame({"hospitalization_id": ["ed", "inp"], "patient_id": "P1", "hospitalization_joined_id": "J1",
                         "admission_dttm": [T0, T0], "discharge_dttm": [pd.NaT, hours(80)],
                         "age_at_admission": 60, "discharge_category": [None, "Expired"]})
    for order in (hosp, hosp.iloc[::-1]):
        e = link_encounters(order)[0].set_index("encounter_id")
        assert e.loc["J1", "discharge_dttm"] == hours(80) and e.loc["J1", "discharge_category"] == "Expired"
    later = hosp.assign(admission_dttm=[T0, hours(2)], discharge_dttm=[hours(2), pd.NaT],
                        discharge_category=["Home", None])     # the stay admitted last is still open
    e = link_encounters(later)[0].set_index("encounter_id")
    assert pd.isna(e.loc["J1", "discharge_dttm"]) and e.loc["J1", "discharge_category"] is None


def test_01d_sources_add_up_to_the_cohort_and_a_small_one_is_protected():
    n_ed, n_vital = 195, 5
    t0 = pd.DataFrame({"encounter_id": [str(i) for i in range(200)],
                       "time_zero_source": [SOURCE_ED] * n_ed + [SOURCE_VITAL] * n_vital,
                       "hours_arrival_to_icu": np.linspace(1, 8, 200)})
    s = time_zero_summary(t0, "ed_or_first_vital", 60, 24)
    s["Patients"] = s["Patients"].map(fmt_count)
    funnel = pd.DataFrame({"Step": ["All encounters (linked hospitalizations count once)", "  excluded: no ICU stay",
                                    "FINAL analytic cohort"], "Encounters": ["300", "100", "200"]})
    t = {"01b_cohort_funnel": funnel, "01d_time_zero": s}
    assert s.loc[s["Measure"] == f"Time zero = {SOURCE_VITAL}", "Patients"].item() == "—"
    assert audit_tables(t)                               # 200 - 195 = 5
    out = protect_tables(t)["01d_time_zero"]
    assert not audit_tables({"01b_cohort_funnel": funnel, "01d_time_zero": out})
    assert out.loc[out["Measure"] == f"Time zero = {SOURCE_ED}", "Patients"].item() == "—"
    assert s.loc[s["Measure"].str.contains("median"), "Value"].item() == "4.5 [2.8–6.2]"


def test_the_icu_band_needs_11_patients_and_an_ed_time_zero():
    t = pd.DataFrame({"time_zero_dttm": [T0] * 20, "icu_admission_dttm": [hours(h) for h in range(1, 21)]})
    q1, med, q3 = icu_band(t)
    assert (q1, med, q3) == (5.75, 10.5, 15.25)
    assert icu_band(t.head(10)) is None
    assert icu_band(t.assign(icu_admission_dttm=T0)) is None        # time zero = ICU admission


# ---- 08a rows before ICU admission (utils/characteristics.py) ------------------------------------

def test_pre_icu_rows_use_the_reading_and_rate_times_not_the_hour_that_straddles_icu_admission():
    # (code review 2026-12-12) A: no ED vital signs, ICU at 3.5 h, first ICU MAP at 3.67 h (in hour 3).
    # B: a MAP reading at 3.2 h, before ICU admission at 3.5 h, in the same straddling hour.
    # C: norepinephrine started at 20 min, ICU at 50 min: never running at an hour start before ICU.
    # D: running at time zero, ICU at 2 h. E: started after ICU admission. F: started and stopped within
    # one hour before ICU, never running at an hour start (not "Any vasopressor, 0-72 h": left out).
    ids = list("ABCDEF")
    icu_h = {"A": 3.5, "B": 3.5, "C": 50 / 60, "D": 2.0, "E": 1.0, "F": 5.0}
    t0 = pd.DataFrame({"encounter_id": ids, "time_zero_dttm": [T0] * 6,
                       "icu_admission_dttm": [hours(icu_h[i]) for i in ids],
                       "hours_arrival_to_icu": [icu_h[i] for i in ids]})
    hmap = pd.DataFrame({"encounter_id": ["A", "B"], "hour_bin": [3, 3], "map_mean": [70.0, 80.0],
                         "first_reading_h": [3 + 40 / 60, 3.2]})
    nee = {"A": [0, 0, 0], "B": [0, 0, 0], "C": [0, 0.1, 0.1], "D": [0.2, 0.2, 0.2], "E": [0, 0, 0.1], "F": [0, 0, 0]}
    hnee = pd.DataFrame([{"encounter_id": i, "hour_bin": h, "nee": v} for i in ids for h, v in enumerate(nee[i])])
    events = pd.DataFrame({"encounter_id": ["C", "D", "E", "F", "F"], "med_category": "norepinephrine",
                           "admin_dttm": [hours(20 / 60), hours(-1), hours(1.5), hours(2.2), hours(2.6)],
                           "rate_value": [0.1, 0.2, 0.1, 0.1, 0.0]})
    f = pre_icu_features(t0, hmap, hnee, ids, events)
    assert f["map_before_icu"].to_dict() == {"A": 0.0, "B": 1.0, "C": 0.0, "D": 0.0, "E": 0.0, "F": 0.0}
    assert f["vaso_before_icu"].to_dict() == {"A": 0.0, "B": 0.0, "C": 1.0, "D": 1.0, "E": 0.0, "F": 0.0}
    assert f.loc["C", "first_vaso_hour"] == 1 and f.loc["D", "first_vaso_hour"] == 0
    assert np.isnan(f.loc["A", "first_vaso_hour"])


def test_hourly_map_keeps_the_time_of_each_hours_first_reading():
    vit = pd.DataFrame({"encounter_id": "A", "vital_category": "map", "vital_value": [70.0, 80.0],
                        "recorded_dttm": [hours(3.2), hours(3.7)]})
    out, _ = hourly_map(vit, pd.DataFrame({"encounter_id": ["A"], "time_zero_dttm": [T0]}), r"\bVENT", (20, 180), 72)
    assert out[["hour_bin", "first_reading_h"]].round(6).values.tolist() == [[3, 3.2]]


def test_08b_first_vasopressor_hour_cannot_give_back_a_small_exposed_group():
    n = 200
    died = np.array([True] * 60 + [False] * 140)
    any_vaso = np.zeros(n)
    any_vaso[:5] = 1                                     # 5 of the 60 who died: hidden in 08a
    any_vaso[60:160] = 1
    d = pd.DataFrame({"died": died, "group": ["Died"] * 60 + ["Home"] * 100 + ["Facility or other"] * 40,
                      "any_vaso_0_72": any_vaso, "first_vaso_hour": np.where(any_vaso == 1, 3.0, np.nan)})
    spec = [(None, "Time zero and ICU admission", "section", 0),
            ("first_vaso_hour", "Hour of the first vasopressor after ED arrival (first hour with NEE > 0)", "cont", 0),
            (None, "Hemodynamics, hours 0–72 after ED arrival (in-hospital hours)", "section", 0),
            ("any_vaso_0_72", "Any vasopressor, n (%)", "bin", 0)]
    t = {"08a_characteristics_by_outcome_and_disposition": characteristics_table(d, spec),
         "08b_missingness": missingness_table(d, spec)}
    assert audit_tables(t)                               # 60 died - 55 missing the first-vasopressor hour = 5
    assert not audit_tables(protect_tables(t))


# ---- 09j all patients (utils/course.py) ----------------------------------------------------------

def test_all_patient_groups_split_deaths_at_72_h_and_day_30():
    surv = pd.DataFrame({"encounter_id": list("ABCDE"), "duration_h": [30.0, 72.0, 500.0, 800.0, 40.0],
                         "event": [1, 1, 1, 1, 0]})
    g = cs.all_patient_groups(surv, 720)
    assert g.tolist() == [cs.GROUP_EARLY_DEATH, cs.GROUP_LATER_DEATH, cs.GROUP_LATER_DEATH, cs.GROUP_ALIVE,
                          cs.GROUP_ALIVE]                # a death after day 30 is alive at day 30, as in 09a


def test_the_all_patients_course_counts_in_hospital_hours_and_hides_small_blocks():
    ids = [f"e{i}" for i in range(36)]
    groups = pd.Series([cs.GROUP_EARLY_DEATH] * 12 + [cs.GROUP_LATER_DEATH] * 12 + [cs.GROUP_ALIVE] * 12,
                       index=pd.Index(ids, name="encounter_id"))
    last = {e: (30 if i < 12 else 72) for i, e in enumerate(ids)}   # early deaths: in hospital to 30 h
    hmap = pd.DataFrame([{"encounter_id": e, "hour_bin": h, "map_mean": 60.0 if h < 6 else 75.0}
                         for e in ids for h in range(last[e])])
    hnee = pd.DataFrame([{"encounter_id": e, "hour_bin": h, "nee": (0.2 if h < last[e] else np.nan)}
                         for e in ids for h in range(72)])
    t = cs.course_table(hmap, hnee, None, 65, groups=groups)
    assert list(dict.fromkeys(t["Group"])) == [cs.GROUP_EARLY_DEATH, cs.GROUP_LATER_DEATH, cs.GROUP_ALIVE]
    early = t[(t["Group"] == cs.GROUP_EARLY_DEATH) & t["Measure"].str.startswith("Hypotension")].set_index(
        "Hours after time zero")
    assert early.loc["0–24 h", "Median"] == 25.0          # 6 of 24 observed hours below 65 mmHg
    assert early.loc["24–48 h", "Median"] == 0.0          # only the 6 in-hospital hours count
    assert early.loc["48–72 h", "Median"] == "—"          # nobody of the group in hospital
    # every median of the table is tied to its group's size (disclosure spec: labels must match utils.course)
    from utils.disclosure_specs import build_grid
    g = build_grid({"09j_hemodynamic_course_all_patients": t})
    assert len(g.bounds) == len(t)
    g = build_grid({"09a_hemodynamic_course": t[t["Group"] == cs.GROUP_ALIVE].assign(Group=cs.GROUP_DIED)})
    assert len(g.bounds) == len(t) // 3


# ---- 09e prior-hypertension subgroup ---------------------------------------------------------------

def _cox_data(n=600, seed=4):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"early": rng.uniform(0, 60, n), "late": rng.uniform(0, 60, n), "age_per10": rng.uniform(4, 8, n),
                      "male": rng.integers(0, 2, n).astype(float), "charlson": rng.integers(0, 6, n).astype(float),
                      "htn": rng.integers(0, 2, n).astype(float)})
    rate = np.exp(-5.5 + 0.02 * d["late"] + 0.1 * d["age_per10"])
    tt = rng.exponential(1 / rate)
    d["lm_event"] = (tt <= 648).astype(int)
    d["lm_time_h"] = np.minimum(tt, 648).clip(0.01)
    return d


def test_hypertension_subgroups_split_the_main_model_and_report_the_interaction():
    d = _cox_data()
    exp = [("early", cs.TERM_EARLY, 10.0, "per 10 points"), ("late", cs.TERM_LATE, 10.0, "per 10 points")]
    main = cs.two_window_rows(cs.HYPO_MODEL, cs.PRIMARY, d, exp, cs.BASE_COVARIATES, 10)
    rows = cs.subgroup_rows(cs.HYPO_MODEL, d, exp, cs.BASE_COVARIATES, 10)
    yes = [r for r in rows if r["Analysis"] == cs.HTN_YES]
    no = [r for r in rows if r["Analysis"] == cs.HTN_NO]
    assert int(yes[0]["Patients"]) + int(no[0]["Patients"]) == int(main[0]["Patients"])
    assert int(yes[0]["Deaths"]) + int(no[0]["Deaths"]) == int(main[0]["Deaths"])
    p = cs.interaction_p(d, exp, cs.BASE_COVARIATES, "htn", 10)
    assert 0 < p < 1 and "interaction p" in yes[0]["Note"]


def test_subgroups_are_not_fitted_when_prior_hypertension_hardly_varies():
    # (code review 2026-12-12) a site that never codes hypertension as present on admission: without this
    # rule "No prior hypertension" would be the main model again, and be pooled as a subgroup estimate.
    exp = [("early", cs.TERM_EARLY, 10.0, "per 10 points"), ("late", cs.TERM_LATE, 10.0, "per 10 points")]
    for htn in (np.zeros(600), np.r_[np.ones(8), np.zeros(592)]):
        d = _cox_data().assign(htn=htn)
        rows = cs.subgroup_rows(cs.HYPO_MODEL, d, exp, cs.BASE_COVARIATES, 10)
        assert all("HR" not in r and r["Note"].startswith(cs.NOT_FITTED) for r in rows)
        # the large subgroup (= the main model) carries the subgroup rule; the tiny one its own reason
        assert all(r["Note"] == cs.SUBGROUP_NOT_FITTED for r in rows if r["Analysis"] == cs.HTN_NO)
        if not htn.any():                                  # counts still shown (and adding up)
            assert [r["Patients"] for r in rows if r["Term"] == cs.TERM_EARLY] == ["0", "600"]


def test_a_separated_interaction_model_gives_no_interaction_p(monkeypatch):
    # (code review 2026-12-12) the larger model's convergence is checked like every other model's.
    fit, why = cs._fit_checked(pd.DataFrame({"t": [1.0, 2, 3, 4, 5, 6], "e": [1, 1, 1, 0, 0, 0],
                                             "x": [1.0, 1, 1, 0, 0, 0]}), "t", "e", ["x"])
    assert fit is None and "separation" in why
    exp = [("early", cs.TERM_EARLY, 10.0, "per 10 points"), ("late", cs.TERM_LATE, 10.0, "per 10 points")]
    real, calls = cs._fit_checked, []

    def second_fails(data, t, e, check):
        calls.append(check)
        return (None, "model did not converge (separation)") if len(calls) == 2 else real(data, t, e, check)

    monkeypatch.setattr(cs, "_fit_checked", second_fails)
    assert np.isnan(cs.interaction_p(_cox_data(), exp, cs.BASE_COVARIATES, "htn", 10))
    assert calls[1] == ["early", "late", "_x_early", "_x_late"]


def _09e(rows):
    out = []
    for model, analysis, p, dth in rows:
        for term in (cs.TERM_EARLY, cs.TERM_LATE):
            out.append({"Model": model, "Analysis": analysis, "Term": term, "Unit": "u", "Patients": p, "Deaths": dth,
                        "HR": 1.1, "95% CI low": 0.9, "95% CI high": 1.3, "Note": "main analysis"})
    return pd.DataFrame(out).reindex(columns=cs.COX_COLUMNS)


def test_09e_a_small_hypertension_subgroup_cannot_be_worked_out_from_the_main_model():
    t = {"09e_two_window_cox": _09e([(cs.VASO_MODEL, cs.PRIMARY, "300", "60"),
                                     (cs.VASO_MODEL, cs.HTN_YES, "294", "55"),
                                     (cs.VASO_MODEL, cs.HTN_NO, "—", "—")])}
    assert audit_tables(t)                               # 300 - 294 = 6 without prior hypertension
    out = protect_tables(t)
    assert not audit_tables(out)


@pytest.mark.parametrize("rule", ["ed_or_first_vital", "icu_admission"])
def test_the_08a_rows_follow_the_time_zero(rule):
    from utils.characteristics import row_spec
    labels = [r[1] for r in row_spec(65, 1, "ICU admission" if rule == "icu_admission" else "ED arrival")]
    assert "Hours from ED arrival to ICU admission" in labels
    assert ("Vasopressor running before ICU admission, n (%)" in labels) == (rule != "icu_admission")


def test_08a_shows_no_chi_square_p_next_to_a_hidden_count():
    d = pd.DataFrame({"died": [True] * 60 + [False] * 140,
                      "group": ["Died"] * 60 + ["Home"] * 100 + ["Facility or other"] * 25 + ["Hospice"] * 15,
                      "female": [1.0] * 30 + [0.0] * 30 + [1.0] * 50 + [0.0] * 50 + [1.0] * 20 + [0.0] * 5
                                + [1.0] * 4 + [0.0] * 11})           # 4 women among the hospice patients
    t = characteristics_table(d, [("female", "Female sex, n (%)", "bin", 0)])
    row = t.iloc[1]
    assert row["Hospice"] == "—" and row["P, across the four groups"] == "—"
    assert row["P, died vs survived"] not in ("", "—")   # Died and Survived are shown
    out = protect_tables({"08a_characteristics_by_outcome_and_disposition": t})
    row = out["08a_characteristics_by_outcome_and_disposition"].iloc[1]
    assert row["Facility or other"] == "—"               # 74 - 50 - 20 would give the 4 back
    assert row["P, across the four groups"] == "—"


def test_08a_shows_no_chi_square_p_under_a_hidden_column_total():
    # (code review 2026-12-12) Hospice N of 7 is hidden; with Died, Home and Facility shown and Hospice 0 in a
    # row, the chi-square p across the four groups matched only one Hospice N.
    d = pd.DataFrame({"died": [True] * 120 + [False] * 180,
                      "group": ["Died"] * 120 + ["Home"] * 140 + ["Facility or other"] * 33 + ["Hospice"] * 7,
                      "female": [1.0] * 50 + [0.0] * 70 + [1.0] * 60 + [0.0] * 80 + [1.0] * 15 + [0.0] * 18 + [0.0] * 7})
    t = characteristics_table(d, [("female", "Female sex, n (%)", "bin", 0)])
    assert t.iloc[0]["Hospice"] == "—" and t.iloc[1]["Hospice"].startswith("0 ")
    assert t.iloc[1]["P, across the four groups"] == "—" and t.iloc[1]["P, died vs survived"] not in ("", "—")
    # a column total hidden later, for protection, blanks the p values of every yes / no row with it
    from utils.disclosure_specs import build_grid
    name = "08a_characteristics_by_outcome_and_disposition"
    g = build_grid({name: t})
    assert (name, 1, "P, across the four groups") in g.cells[(name, 0, "Facility or other")].links
    assert (name, 1, "P, died vs survived") in g.cells[(name, 0, "Survived")].links
