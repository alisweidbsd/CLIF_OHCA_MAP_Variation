"""Survival time, outcome status over time (05b), landmark sets, exposures and the Cox events rule (invented data)."""

import numpy as np
import pandas as pd
import pytest
from conftest import T0, hours

from utils.charlson import comorbidities, poa_recorded_share
from utils.survival import (
    burden_table,
    cox_rows,
    fit_cox,
    landmark_frame,
    status_table,
    status_times,
    survival_data,
    window_exposures,
)


def test_survival_time_and_invalid_times_are_counted_by_reason():
    cohort = pd.DataFrame({"encounter_id": list("ABCD"), "survived_to_discharge": [True, False, True, True],
                           "discharge_dttm": [hours(30), hours(10), hours(-1), hours(24 * 400)]})
    icu = pd.DataFrame({"encounter_id": list("ABCD"), "time_zero_dttm": [T0] * 4})
    valid, excl = survival_data(cohort, icu, 365)
    assert list(valid["encounter_id"]) == ["A", "B"] and list(valid["event"]) == [0, 1]
    assert excl.set_index("Reason")["Patients"].to_dict() == {
        "Missing time zero or discharge/death time": 0, "Discharge/death before time zero": 1,
        "Recorded stay over 365 days": 1, "Total excluded": 2}


def _status(rows):
    """Invented survival times: (duration_h, event) repeated n times."""
    d = [x for dur, ev, n in rows for x in [(dur, ev)] * n]
    return pd.DataFrame({"encounter_id": [str(i) for i in range(len(d))], "duration_h": [x[0] for x in d],
                         "event": [x[1] for x in d]})


def test_status_table_time_points_and_definitions():   # 2026-12-12: replaces the Kaplan-Meier grid
    assert status_times((24, 72), 720) == [24, 72, 168, 336, 720]
    surv = _status([(10, 1, 20), (24, 1, 15), (30, 0, 30), (72, 0, 12), (168, 1, 14), (500, 0, 40), (900, 1, 25),
                    (900, 0, 30)])                             # 186 patients
    t = status_table(surv, (24, 72), 720)
    assert t.iloc[0]["Patients"] == "186" and t.iloc[0]["Status"].startswith("All patients")
    got = {(r["Hours since time zero"], r["Status"]): r["Patients"] for _, r in t.iloc[1:].iterrows()}
    # At a landmark: died / discharged BEFORE the hour, still in hospital AT it (07a); a death at 24.0 h is kept.
    assert (got[(24, "Died in hospital")], got[(24, "Still in hospital")]) == ("20", "166")
    assert (got[(72, "Died in hospital")], got[(72, "Discharged alive")]) == ("35", "30")
    # At day 7 / 30: up to and including the hour (07b, 09g): the deaths at 168.0 h count by day 7.
    assert (got[(168, "Died in hospital")], got[(168, "Discharged alive")]) == ("49", "42")
    assert (got[(720, "Died in hospital")], got[(720, "Discharged alive")], got[(720, "Still in hospital")]) == (
        "49", "82", "55")
    assert set(t["Time point"].iloc[1:]) == {"24 h (landmark)", "72 h (landmark)", "Day 7", "Day 14", "Day 30"}


def test_status_table_hides_a_small_count_with_its_percent_and_ci():
    surv = _status([(10, 1, 5), (30, 0, 40), (900, 0, 60)])
    t = status_table(surv, (24, 72), 720)
    row = t[(t["Hours since time zero"] == 24) & (t["Status"] == "Died in hospital")].iloc[0]
    assert list(row[["Patients", "%", "95% CI low (%)", "95% CI high (%)"]]) == ["—"] * 4
    shown = t[(t["Hours since time zero"] == 72) & (t["Status"] == "Discharged alive")].iloc[0]
    assert shown["Patients"] == "40" and shown["%"] == 38.1 and shown["95% CI low (%)"] < 38.1 < shown["95% CI high (%)"]


def test_landmark_keeps_the_risk_set_at_L_and_follows_to_the_horizon():
    s = pd.DataFrame({"encounter_id": list("ABCDE"), "duration_h": [10, 20, 24, 100, 900],
                      "event": [1, 0, 1, 1, 1]})
    excl, kept = landmark_frame(s, 24, 720)
    assert excl["Patients"].tolist() == [3, 1, 1]
    k = kept.set_index("encounter_id")
    assert k.loc["C", "lm_event"] == 1 and k.loc["C", "lm_time_h"] > 0   # died exactly at L: kept
    assert (k.loc["D", "lm_event"], k.loc["D", "lm_time_h"]) == (1, 76)
    assert (k.loc["E", "lm_event"], k.loc["E", "lm_time_h"]) == (0, 696)  # death after day 30: censored


def test_exposures_use_only_hours_before_the_landmark():
    hmap = pd.DataFrame({"encounter_id": ["A"] * 3 + ["B"], "hour_bin": [0, 1, 30, 40],
                         "map_mean": [60, 70, 50, 80], "map_source": ["measured", "derived", "measured", "measured"]})
    hnee = pd.DataFrame({"encounter_id": ["A"] * 24 + ["B"] * 24, "hour_bin": list(range(24)) * 2,
                         "nee": [0.0] * 23 + [0.2] + [0.0] * 24})
    x = window_exposures(hmap, hnee, ["A", "B"], 24, 65)
    assert x.loc["A", "hypotension_burden_pct"] == pytest.approx(100 / 24)   # 1 of 24 hours, fixed denominator
    assert x.loc["A", "mean_map"] == 65 and x.loc["A", "pct_hours_measured_map"] == pytest.approx(100 / 24)
    assert x.loc["A", "any_vasopressor"] == 1 and x.loc["B", "any_vasopressor"] == 0
    assert np.isnan(x.loc["B", "mean_map"]) and x.loc["B", "map_hours"] == 0   # hour 40 is after L


def test_burden_bins_hide_survival_unless_11_survivors_and_11_deaths():
    burden = pd.Series([5.0] * 30 + [30.0] * 15)
    survived = pd.Series([True] * 15 + [False] * 15 + [True] * 10 + [False] * 5)
    t = burden_table(burden, survived).set_index(burden_table(burden, survived).columns[0])
    assert burden_table(burden, survived, 70).columns[0] == "% of hours with MAP < 70 mmHg (0–72 h)"
    assert t.loc["0-10%", "Survival to discharge (%)"] == 50.0
    assert t.loc["25-50%", "Survival to discharge (%)"] == "—" and t.loc["25-50%", "Patients"] == "15"
    assert t.loc[">50%", "Patients"] == "0"


def _cox_data(n=600, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(70, 10, n)
    t = rng.exponential(300 / np.exp(0.05 * (x - 70)), n)            # higher x -> higher hazard
    return pd.DataFrame({"lm_time_h": np.minimum(t, 696), "lm_event": (t < 696).astype(int), "mean_map": x,
                         "hypotension_burden_pct": rng.uniform(0, 50, n), "mean_nee": rng.uniform(0, 0.3, n),
                         "any_vasopressor": rng.integers(0, 2, n).astype(float), "age_per10": rng.normal(6, 1.5, n),
                         "male": rng.integers(0, 2, n).astype(float), "charlson": rng.integers(0, 8, n).astype(float),
                         "pct_hours_measured_map": rng.uniform(0, 100, n)})


def test_cox_recovers_a_known_effect_and_reports_its_unit():
    rows = {r["Exposure"]: r for r in cox_rows(_cox_data(), 24, 65, 10)}
    m = rows["Mean MAP (0–24 h)"]
    assert m["HR"] == pytest.approx(np.exp(0.5), rel=0.2)              # per 10 mmHg
    assert m["95% CI low"] < m["HR"] < m["95% CI high"] and "any vasopressor 0–24 h" in m["Adjusted for"]
    assert "any vasopressor" not in rows["Mean NEE (0–24 h)"]["Adjusted for"]


def test_cox_is_not_fitted_without_10_deaths_per_term():
    d = _cox_data(n=60)
    d["lm_event"] = 0
    d.loc[:20, "lm_event"] = 1                                          # 21 deaths, 6 terms -> needs 60
    _, model, note, _ = fit_cox(d, "mean_map", 10, ["age_per10", "male", "charlson", "pct_hours_measured_map",
                                                     "any_vasopressor"], 10)
    assert model is None and note.startswith("not fitted")


def test_a_constant_exposure_is_summarised_correctly_and_not_fitted():   # code review item 8
    d = _cox_data().assign(any_vasopressor=1.0)
    row = {r["Exposure"]: r for r in cox_rows(d, 72, 65, 10)}["Any vasopressor (0–72 h)"]
    assert row["Exposure in these patients"] == "600 (100.0%)" and "same for every patient" in row["Note"]
    mean_map = {r["Exposure"]: r for r in cox_rows(d, 72, 65, 10)}["Mean MAP (0–72 h)"]
    assert "HR" in mean_map and "any vasopressor" not in mean_map["Adjusted for"]   # constant covariate left out


def test_no_complete_case_gives_the_right_not_fitted_reason():   # buddy test 2026-12-12
    from utils.course import fit_cox_multi
    d = _cox_data().assign(charlson=np.nan)                            # no patient has every covariate
    covs = ["age_per10", "male", "charlson"]
    _, model, note, _ = fit_cox(d, "mean_map", 10, covs, 10)
    assert model is None and "fewer than 11 patients have every value" in note
    _, model, note, _ = fit_cox_multi(d, {"mean_map": 10}, covs, 10)
    assert model is None and "fewer than 11 patients have every value" in note


def test_a_separated_model_is_not_fitted_instead_of_a_huge_hr():   # code review item 9
    d = _cox_data(seed=5)
    d.loc[d["any_vasopressor"] == 0, "lm_event"] = 0                   # no deaths among the unexposed
    row = {r["Exposure"]: r for r in cox_rows(d, 24, 65, 10)}["Any vasopressor (0–24 h)"]
    assert "HR" not in row and row["Note"].startswith("not fitted")


def test_full_precision_log_hr_and_se_are_written_for_pooling():
    m = {r["Exposure"]: r for r in cox_rows(_cox_data(), 24, 65, 10)}["Mean MAP (0–24 h)"]
    assert np.exp(m["log HR"]) == pytest.approx(m["HR"], abs=1e-3)
    assert np.exp(m["log HR"] + 1.959964 * m["SE of log HR"]) == pytest.approx(m["95% CI high"], abs=2e-3)


def test_charlson_superseding_and_patients_without_codes():
    dx = pd.DataFrame({"encounter_id": ["A", "A", "A", "A", "A"],
                       "diagnosis_code": ["I21.4", "I50.9", "E11.9", "E11.21", "C78.0"],
                       "diagnosis_code_format": ["ICD10CM"] * 5, "poa_present": [1] * 5})
    out = comorbidities(dx, ["A", "B"]).set_index("encounter_id")
    # MI 1 + CHF 1 + diabetes with complications 2 (supersedes uncomplicated) + metastatic 6
    assert out.loc["A", "comorbidity_score_manual"] == 10 and out.loc["A", "diab"] == 0
    assert out.loc["A", "diabetes_any"] == 1 and out.loc["A", "chf"] == 1
    assert out.loc["B", "comorbidity_score_manual"] == 0


def test_charlson_strips_spaces_and_ignores_other_code_formats():
    dx = pd.DataFrame({"encounter_id": ["A", "B"], "diagnosis_code": [" I21.4 ", "410.1"],
                       "diagnosis_code_format": ["ICD10CM", "ICD10PCS"], "poa_present": [1, 1]})  # B: not CM
    out = comorbidities(dx, ["A", "B"]).set_index("encounter_id")
    assert out.loc["A", "mi"] == 1 and out.loc["B", "comorbidity_score_manual"] == 0


def test_charlson_counts_only_codes_present_on_admission():   # study decision 2026-12-10 (open question I)
    dx = pd.DataFrame({"encounter_id": ["A", "A", "B", "C", "D"],
                       "diagnosis_code": ["I50.9", "K72.90", "I50.9", "I50.9", "I50.9"],
                       "diagnosis_code_format": ["ICD10CM"] * 5,
                       "poa_present": pd.array([1, 0, None, "Y", 1.0], dtype=object)})
    out = comorbidities(dx, list("ABCD")).set_index("encounter_id")
    # A: heart failure on admission counts; shock liver (K72.9) arising in the stay does not
    assert out.loc["A", "chf"] == 1 and out.loc["A", "msld"] == 0 and out.loc["A", "comorbidity_score_manual"] == 1
    assert out.loc["B", "chf"] == 0                       # POA not recorded: not counted
    assert out.loc["C", "chf"] == 1 and out.loc["D", "chf"] == 1   # text 'Y' and 1.0 mean present
    assert poa_recorded_share(dx) == 0.8
