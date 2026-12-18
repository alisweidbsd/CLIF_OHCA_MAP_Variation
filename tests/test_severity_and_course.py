"""Notebooks 08 and 09 (added after the PI meeting of 2026-12-11): severity extraction, the hemodynamic
windows, early-to-late patterns, two-window Cox models, cumulative incidence, pooling of 09e and their
small-cell rules. Every number in these tests is invented."""

import numpy as np
import pandas as pd
import pytest
from conftest import T0, hours

from utils import course as cs
from utils import pooling
from utils.characteristics import characteristics_table, disposition_group, row_spec, window_summary
from utils.disclosure_specs import audit_tables, protect_tables
from utils.hemodynamics import map_readings
from utils.severity import (
    NO_UNIT,
    SOFA_DRUGS,
    canonical,
    clean_fio2,
    clean_labs,
    gcs_features,
    imv_feature,
    lab_features,
    lab_unit_table,
    max_rate_in_window,
    sofa_inputs,
    sofa_scores,
    unit_matches,
    windows,
)

NAN = np.nan


# ---- Severity extraction (utils/severity.py) ------------------------------------------------------

def _win(lookback=6):
    return windows(pd.DataFrame({"encounter_id": ["A", "B"], "time_zero_dttm": [T0, T0]}), lookback)


def test_day_windows_start_lookback_hours_before_time_zero():
    w = _win(6).set_index("encounter_id")
    assert w.loc["A", "d1_start"] == hours(-6) and w.loc["A", "d1_end"] == hours(24)
    assert w.loc["A", "d2_start"] == hours(24) and w.loc["A", "d2_end"] == hours(48)


def test_labs_first_value_in_day_1_and_highest_lactate_with_any_spelling():
    labs = pd.DataFrame({
        "encounter_id": ["A"] * 5 + ["B"],
        "lab_category": ["Lactate ", "lactate", "LACTATE", "lactate", "creatinine", "lactate"],
        "lab_result_dttm": [hours(-7), hours(1), hours(3), hours(30), hours(2), hours(5)],
        "lab_value_numeric": [9.0, 4.0, 6.5, 12.0, 1.4, 500.0],   # 9.0 before day 1, 12.0 on day 2, 500 implausible
    })
    f = lab_features(clean_labs(labs), _win())
    assert f.loc["A", "lab_lactate_first"] == 4.0 and f.loc["A", "lab_lactate_max"] == 6.5
    assert f.loc["A", "lab_creatinine_first"] == 1.4
    assert "B" not in f.index or pd.isna(f.loc["B", "lab_lactate_first"])


def test_lactate_and_ph_24_h_after_time_zero_are_the_first_values_of_day_2():
    labs = pd.DataFrame({
        "encounter_id": ["A"] * 6 + ["B"],
        "lab_category": ["lactate", "lactate", "lactate", "ph_arterial", "ph_arterial", "creatinine", "lactate"],
        "lab_result_dttm": [hours(1), hours(30), hours(26), hours(2), hours(47), hours(28), hours(50)],
        "lab_value_numeric": [9.0, 2.0, 3.1, 7.05, 7.38, 1.1, 1.5],   # B: 50 h is after day 2
    })
    f = lab_features(clean_labs(labs), _win())
    assert f.loc["A", "lab_lactate_d2"] == 3.1 and f.loc["A", "lab_ph_arterial_d2"] == 7.38   # first in 24-48 h
    assert f.loc["A", "lab_lactate_first"] == 9.0 and f.loc["A", "lab_ph_arterial_first"] == 7.05
    assert "lab_creatinine_d2" not in f.columns                                         # lactate and pH only
    assert "B" not in f.index or pd.isna(f.loc["B", "lab_lactate_d2"])
    spec = row_spec(65, 1)
    d2 = [r for r in spec if r[0] in ("lab_lactate_d2", "lab_ph_arterial_d2")]
    assert [r[1] for r in d2] == ["Lactate (mmol/L)", "pH, arterial"]                  # same labels as day 1 ...
    sections = [r[1] for r in spec if r[2] == "section"]
    assert "Laboratory values 24 h after ED arrival (first value 24–48 h after it)" in sections   # ... own section


def test_collection_time_is_used_when_filled():
    labs = pd.DataFrame({"encounter_id": ["A", "A"], "lab_category": ["lactate", "lactate"],
                         "lab_collect_dttm": [hours(2), pd.NaT], "lab_result_dttm": [hours(25), hours(4)],
                         "lab_value_numeric": [3.0, 5.0]})
    f = lab_features(clean_labs(labs), _win())
    assert f.loc["A", "lab_lactate_first"] == 3.0     # collected at 2 h (resulted on day 2)


def test_values_charted_at_the_same_first_time_are_averaged_whatever_the_row_order():
    # A point-of-care and a laboratory glucose charted at the same time (invented): their average, in any row order
    labs = pd.DataFrame({"encounter_id": ["A"] * 4,
                         "lab_category": ["glucose_serum", "glucose_serum", "glucose_serum", "ph_arterial"],
                         "lab_result_dttm": [hours(2), hours(2), hours(5), hours(2)],
                         "lab_value_numeric": [200.0, 240.0, 100.0, 7.30]})
    for order in ([0, 1, 2, 3], [1, 0, 3, 2], [3, 2, 1, 0]):
        f = lab_features(clean_labs(labs.iloc[order].reset_index(drop=True)), _win())
        assert f.loc["A", "lab_glucose_serum_first"] == 220.0 and f.loc["A", "lab_ph_arterial_first"] == 7.30
    a = pd.DataFrame({"encounter_id": ["A"] * 3, "assessment_category": ["gcs_total"] * 3,
                      "recorded_dttm": [hours(1), hours(1), hours(4)], "numerical_value": [6, 8, 15]})
    for order in ([0, 1, 2], [1, 0, 2], [2, 1, 0]):
        assert gcs_features(a.iloc[order].reset_index(drop=True), _win()).loc["A", "gcs_total_first"] == 7


def test_gcs_first_value_and_imv_on_day_1():
    a = pd.DataFrame({"encounter_id": ["A", "A", "A"], "assessment_category": ["gcs_total", "GCS_Total", "gcs_motor"],
                      "recorded_dttm": [hours(2), hours(1), hours(3)], "numerical_value": [9, 5, 2]})
    g = gcs_features(a, _win())
    assert g.loc["A", "gcs_total_first"] == 5 and g.loc["A", "gcs_motor_first"] == 2
    r = pd.DataFrame({"encounter_id": ["A", "B"], "device_category": ["imv", "IMV"], "recorded_dttm": [hours(3), hours(30)]})
    assert imv_feature(r, _win()).index.tolist() == ["A"]   # B's IMV starts on day 2


def test_fio2_charted_as_a_percentage_is_a_fraction_and_implausible_values_go():
    f = clean_fio2(pd.DataFrame({"fio2_set": [0.4, 40, 21, 100, 0.1, 150, None]}))
    assert f.tolist()[:4] == [0.4, 0.4, 0.21, 1.0] and f.iloc[4:].isna().all()


def test_category_spelling_is_matched_whatever_the_case():
    assert canonical(pd.Series(["High flow nc", "imv", "Nope"]), ["IMV", "High Flow NC"]).tolist()[:2] == ["High Flow NC", "IMV"]


def _wide(rows):
    w = pd.DataFrame(rows)
    for c in ["creatinine", "bilirubin_total", "platelet_count", "po2_arterial", "gcs_total", "fio2_set", "map", "spo2",
              *[f"{d}_mcg_kg_min" for d in SOFA_DRUGS], "device_category"]:
        if c not in w:
            w[c] = NAN
    w["device_category"] = w["device_category"].astype("string")
    return w


def test_sofa_components_from_clifpy_and_a_missing_drug_is_not_a_zero_rate():
    w = _wide([dict(encounter_id="A", creatinine=2.5, bilirubin_total=1.5, platelet_count=40, po2_arterial=80,
                    gcs_total=8, fio2_set=0.5, map=60, device_category="IMV"),
               dict(encounter_id="B", map=75, norepinephrine_mcg_kg_min=0.05),
               dict(encounter_id="C", map=75)])
    s = sofa_scores(w, ["A", "B", "C", "D"])
    assert s.loc["A", ["sofa_renal", "sofa_coag", "sofa_liver", "sofa_cns", "sofa_cv_97", "sofa_resp"]].tolist() == [2, 3, 1, 3, 1, 3]
    assert s.loc["A", "sofa_total"] == 13 and s.loc["A", "sofa_noncv"] == 12
    assert s.loc["B", "sofa_cv_97"] == 3 and s.loc["C", "sofa_cv_97"] == 0   # C: no drug -> scored by MAP
    # only cardiovascular data -> no non-cardiovascular SOFA (not a "normal" 0); no data at all -> all missing
    assert pd.isna(s.loc["B", "sofa_noncv"]) and s.loc["B", "sofa_total"] == 3
    assert s.loc["D"].drop("sofa_components_measured").isna().all()


def test_highest_rate_in_the_window_counts_the_infusion_running_when_it_opens_never_a_zero():
    ev = pd.DataFrame({"encounter_id": ["A", "A", "A", "B", "B"],
                       "med_category": ["norepinephrine"] * 3 + ["epinephrine"] * 2,
                       "admin_dttm": [hours(-8), hours(2), hours(30), hours(-9), hours(-8)],
                       "rate_value": [0.2, 0.1, 0.5, 0.05, 0.0]})
    r = max_rate_in_window(ev, _win(6), "d1")
    assert r.loc["A", "norepinephrine"] == 0.2           # running at -6 h, higher than inside
    assert "B" not in r.index                            # stopped (rate 0) before the window: no drug, not 0


def test_sofa_cardiovascular_component_uses_derived_map_too():   # review of the first real run, 2026-12-12
    utc = "datetime64[us, UTC]"
    vit = pd.DataFrame([{"encounter_id": "A", "recorded_dttm": hours(1), "vital_category": c, "vital_value": v,
                         "vital_name": "NIBP", "meas_site_name": "cuff"} for c, v in (("sbp", 90.0), ("dbp", 50.0))])
    t0 = pd.DataFrame({"encounter_id": ["A", "B"], "time_zero_dttm": [T0, T0]})
    mv = map_readings(vit, t0, r"\bVENT", (20, 180))[["encounter_id", "recorded_dttm", "vital_value"]]
    labs = pd.DataFrame({"encounter_id": pd.Series(dtype=str), "lab_category": pd.Series(dtype=str),
                         "value": pd.Series(dtype=float), "time": pd.Series(dtype=utc)})
    ga = pd.DataFrame({"encounter_id": pd.Series(dtype=str), "assessment_category": pd.Series(dtype=str),
                       "numerical_value": pd.Series(dtype=float), "recorded_dttm": pd.Series(dtype=utc)})
    resp = pd.DataFrame({"encounter_id": pd.Series(dtype=str), "device_category": pd.Series(dtype=str),
                         "fio2_set": pd.Series(dtype=float), "recorded_dttm": pd.Series(dtype=utc)})
    ev = pd.DataFrame({"encounter_id": pd.Series(dtype=str), "med_category": pd.Series(dtype=str),
                       "admin_dttm": pd.Series(dtype=utc), "rate_value": pd.Series(dtype=float)})
    s = sofa_scores(sofa_inputs(labs, ga, resp, mv, ev, _win(1), "d1"), ["A", "B"])
    assert s.loc["A", "sofa_cv_97"] == 1                 # derived MAP (90 + 2 x 50) / 3 = 63 < 70, no vasopressor
    assert pd.isna(s.loc["B", "sofa_cv_97"])             # no MAP and no vasopressor: still missing


def test_ph_charted_without_a_unit_is_in_the_clif_unit():   # review of the first real run, 2026-12-12
    assert unit_matches(pd.Series([None, "", " ", "(no units)", "unitless", "mmHg"]), NO_UNIT).tolist() == [
        True, True, True, True, True, False]
    assert not unit_matches(pd.Series([None, ""]), "mmol/l").any()   # an empty unit is not a lab's real unit
    labs = pd.DataFrame({"encounter_id": ["A", "A"], "lab_category": ["ph_arterial", "lactate"],
                         "value": [7.2, 3.0], "unit": [None, None], "time": [hours(1), hours(1)]})
    t = lab_unit_table(labs).set_index("Lab (lab_category)")["% of records in the CLIF 2.1 unit"]
    assert t["ph_arterial"] == 100.0 and t["lactate"] == 0.0


def test_disposition_groups():
    g = disposition_group(pd.Series(["Expired", "home ", "Hospice", "Skilled Nursing Facility", None]))
    assert g.tolist() == ["Died", "Home", "Hospice", "Facility or other", "Facility or other"]


# ---- Hemodynamic windows, patterns (utils/characteristics.py, utils/course.py) --------------------

def _hourly(map_by_hour, nee_by_hour, enc="A"):
    m = pd.DataFrame({"encounter_id": enc, "hour_bin": list(map_by_hour), "map_mean": list(map_by_hour.values())})
    n = pd.DataFrame({"encounter_id": enc, "hour_bin": list(nee_by_hour), "nee": list(nee_by_hour.values())})
    return m, n


def test_burden_is_a_share_of_observed_hours_and_coverage_of_all_hours():
    m, n = _hourly({0: 60, 1: 70, 2: 62, 3: 80}, {h: (0.1 if h < 6 else 0.0) for h in range(24)})
    w = window_summary(m, n, ["A", "Z"], 0, 24, 65).loc["A"]
    assert w["map_hours"] == 4 and w["burden_pct"] == 50 and w["coverage_pct"] == pytest.approx(100 * 4 / 24)
    assert w["any_vaso"] == 1 and w["vaso_hours"] == 6 and w["mean_nee"] == pytest.approx(0.6 / 24)
    z = window_summary(m, n, ["A", "Z"], 0, 24, 65).loc["Z"]
    assert z["map_hours"] == 0 and pd.isna(z["burden_pct"]) and pd.isna(z["mean_nee"])


def test_patterns_need_values_in_both_windows():
    e, lt = pd.Series([5.0, 5.0, 20.0, 20.0, NAN]), pd.Series([5.0, 20.0, 5.0, 10.0, 5.0])
    assert cs.hypotension_pattern(e, lt, 10).tolist()[:4] == ["Remained lower", "Became higher", "Became lower", "Became lower"]
    assert pd.isna(cs.hypotension_pattern(e, lt, 10).iloc[4])      # 10% is not above the 10% cut-off
    v = cs.vasopressor_pattern(pd.Series([0.0, 1.0, 0.0, 1.0]), pd.Series([0.0, 0.0, 1.0, 1.0]))
    assert v.tolist() == ["Neither window", "Early window only", "Later window only", "Both windows"]


# ---- Cumulative incidence and the two-window Cox models -------------------------------------------

def test_aalen_johansen_equals_the_proportion_dead_without_censoring():
    t = np.array([1, 2, 2, 3, 4, 5, 6, 7.0])
    e = np.array([1, 2, 1, 1, 2, 2, 1, 2])            # 1 death, 2 discharged alive
    got = cs.aalen_johansen(t, e, [0, 2, 3, 6, 10])
    assert got == pytest.approx([0, 2 / 8, 3 / 8, 4 / 8, 4 / 8])


def test_aalen_johansen_matches_lifelines_with_censoring():
    from lifelines import AalenJohansenFitter
    rng = np.random.default_rng(1)
    t = rng.permutation(np.arange(1, 61)).astype(float) + rng.uniform(0, 0.5, 60)   # untied
    e = rng.choice([0, 1, 2], 60, p=[0.2, 0.4, 0.4])
    ajf = AalenJohansenFitter(calculate_variance=False).fit(t, e, event_of_interest=1)
    at = [10.0, 30.0, 50.0]
    ref = [float(ajf.cumulative_density_.loc[:a].iloc[-1, 0]) for a in at]
    assert cs.aalen_johansen(t, e, at) == pytest.approx(ref, abs=1e-9)


def test_cif_table_starts_at_zero_on_day_3_and_hides_small_steps():
    n = 40
    kept = pd.DataFrame({"encounter_id": [f"P{i}" for i in range(n)],
                         "duration_h": [72.0] * 12 + [100.0] * 3 + [800.0] * 25,   # 12 die at exactly 72 h
                         "event": [1] * 15 + [0] * 25})
    pattern = pd.Series("Remained higher", index=kept["encounter_id"])
    t = cs.cif_table(kept, pattern, 720)
    t = t[t["Pattern"] == "Remained higher"].set_index("Day after time zero")
    assert t.loc[3, "Cumulative incidence of death (%)"] == 0.0
    assert t.loc[4, "Cumulative incidence of death (%)"] == 30.0      # 12 of 40
    assert t.loc[5, "Cumulative incidence of death (%)"] == "—"       # 3 more: a step of 1-10


def _cox_data(n=400, seed=2):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"early": rng.uniform(0, 60, n), "late": rng.uniform(0, 60, n), "age_per10": rng.uniform(4, 8, n),
                      "male": rng.integers(0, 2, n).astype(float), "charlson": rng.integers(0, 6, n).astype(float)})
    rate = np.exp(-6 + 0.02 * d["late"] + 0.1 * d["age_per10"])
    tt = rng.exponential(1 / rate)
    d["lm_event"] = (tt <= 648).astype(int)
    d["lm_time_h"] = np.minimum(tt, 648).clip(0.01)
    return d


def test_two_window_model_matches_lifelines_and_reports_per_unit():
    from lifelines import CoxPHFitter
    d = _cox_data()
    rows = cs.two_window_rows("Hypotension burden", cs.PRIMARY, d,
                              [("early", cs.TERM_EARLY, 10.0, "per 10 points"), ("late", cs.TERM_LATE, 10.0, "per 10 points")],
                              cs.BASE_COVARIATES, 10, diagnostics=True)
    m = d.assign(early=d["early"] / 10, late=d["late"] / 10)
    ref = CoxPHFitter().fit(m[["lm_time_h", "lm_event", "early", "late", *cs.BASE_COVARIATES]], "lm_time_h", "lm_event")
    assert [r["Term"] for r in rows] == [cs.TERM_EARLY, cs.TERM_LATE]
    assert rows[1]["HR"] == pytest.approx(float(np.exp(ref.params_["late"])), abs=1e-3)
    assert rows[0]["Patients"] == rows[1]["Patients"] == "400" and rows[1]["PH test p"] != ""


def test_too_few_deaths_for_the_terms_means_not_fitted():
    d = _cox_data(n=60)
    d["lm_event"] = 0
    d.loc[:11, "lm_event"] = 1                           # 12 deaths, 5 terms x 10 needed
    rows = cs.two_window_rows("Vasopressor dose (NEE)", cs.PRIMARY, d,
                              [("early", cs.TERM_EARLY, 0.1, "u"), ("late", cs.TERM_LATE, 0.1, "u")], cs.BASE_COVARIATES, 10)
    assert "HR" not in rows[0] and rows[0]["Note"].startswith("not fitted: needs >= 50 deaths")


def test_hospice_discharge_by_day_30_counts_as_death():
    kept = pd.DataFrame({"encounter_id": ["A", "B", "C"], "duration_h": [100.0, 200.0, 900.0], "event": [0, 1, 0]})
    k = cs.hospice_outcome(kept, pd.Series({"A": "Hospice", "B": "Expired", "C": "Hospice"}), 720)
    assert k["lm_event"].tolist() == [1, 1, 0] and k["lm_time_h"].tolist() == [28.0, 128.0, 648.0]


# ---- Small cells: 08 and 09 (invented numbers) ----------------------------------------------------

def test_08a_a_small_disposition_group_cannot_be_worked_out_from_the_survivors():
    d = pd.DataFrame({"died": [True] * 60 + [False] * 140,
                      "group": ["Died"] * 60 + ["Home"] * 100 + ["Facility or other"] * 33 + ["Hospice"] * 7,
                      "female": [1.0, 0.0] * 100})
    t = {"08a_characteristics_by_outcome": characteristics_table(d, [("female", "Female sex, n (%)", "bin", 0)])}
    assert t["08a_characteristics_by_outcome"].loc[0, "Hospice"] == "—"
    assert audit_tables(t)                               # 140 - 100 - 33 = 7
    out = protect_tables(t)
    assert not audit_tables(out)


def _09c(hypo, vaso):
    return cs.transition_table(pd.Series(hypo), pd.Series(vaso), 10, 65)


def _09e(rows):
    out = []
    for model, analysis, p, dth in rows:
        for term in (cs.TERM_EARLY, cs.TERM_LATE):
            out.append({"Model": model, "Analysis": analysis, "Term": term, "Unit": "u", "Patients": p, "Deaths": dth,
                        "HR": 1.1, "95% CI low": 0.9, "95% CI high": 1.3, "Note": "main analysis"})
    return pd.DataFrame(out).reindex(columns=cs.COX_COLUMNS)


def _09g(day30):
    rows = []
    for name, (n, pct) in day30.items():
        rows += [{"Pattern": name, "Patients": str(n), "Day after time zero": 3,
                  "Cumulative incidence of death (%)": 0.0, "95% CI low (%)": 0.0, "95% CI high (%)": 3.7},
                 {"Pattern": name, "Patients": str(n), "Day after time zero": 30,
                  "Cumulative incidence of death (%)": pct, "95% CI low (%)": "—" if pct == "—" else 10.0,
                  "95% CI high (%)": "—" if pct == "—" else 40.0}]
    return pd.DataFrame(rows)


def _patterns(counts):
    return [name for name, k in counts.items() for _ in range(k)]


def test_09c_a_small_pattern_cannot_be_worked_out_from_the_panel_total():
    hypo = _patterns({"Remained lower": 150, "Became higher": 6, "Became lower": 100, "Remained higher": 144})
    vaso = _patterns({"Neither window": 100, "Early window only": 100, "Later window only": 100, "Both windows": 100})
    t = {"09c_burden_transitions": _09c(hypo, vaso)}
    assert audit_tables(t)                               # 400 - 150 - 100 - 144 = 6
    assert not audit_tables(protect_tables(t))


def test_09g_the_last_pattern_s_deaths_cannot_be_worked_out_from_the_cox_deaths():
    hypo = _patterns({"Remained lower": 100, "Became higher": 100, "Became lower": 100, "Remained higher": 100})
    vaso = _patterns({"Neither window": 100, "Early window only": 100, "Later window only": 100, "Both windows": 100})
    t = {"09c_burden_transitions": _09c(hypo, vaso),
         # the base models use every patient with MAP in both windows / every kept patient (09 asserts it)
         "09e_two_window_cox": _09e([(cs.HYPO_MODEL, cs.PRIMARY, "300", "60"),
                                     (cs.HYPO_MODEL, "Base adjustment (age, sex, Charlson, MAP coverage)", "400", "80"),
                                     (cs.VASO_MODEL, cs.PRIMARY, "300", "60"),
                                     (cs.VASO_MODEL, "Base adjustment (age, sex, Charlson)", "400", "80")]),
         "09g_cumulative_incidence": _09g({"Remained lower": (100, 20.0), "Became higher": (100, 30.0),
                                           "Became lower": (100, 25.0), "Remained higher": (100, "—")})}
    assert audit_tables(t)                               # 80 - 20 - 30 - 25 = 5 deaths by day 30
    out = protect_tables(t)
    assert not audit_tables(out)


def test_09g_curve_of_a_hidden_pattern_is_hidden_with_it():   # review of the first real run, 2026-12-12
    # 5 patients kept at 72 h have no MAP value in a window, so 09c hides its panel total and one pattern. Nobody
    # is censored before day 30: that pattern's % and Wilson CI over a few days would give its size back.
    hypo = _patterns({"Remained lower": 300, "Became higher": 100, "Became lower": 100, "Remained higher": 100}) + [None] * 5
    vaso = _patterns({"Neither window": 200, "Early window only": 100, "Later window only": 100, "Both windows": 205})
    lm = pd.DataFrame({"Landmark (h)": [72] * 3, "Patients": ["605", "300", "95"],   # 07a shows the kept patients
                       "Group": ["Kept: alive and in hospital at the landmark", "Died before the landmark",
                                 "Discharged alive before the landmark"]})
    t = {"07a_landmark_exclusions": lm, "09c_burden_transitions": _09c(hypo, vaso),
         "09g_cumulative_incidence": _09g({"Remained lower": (300, 20.0), "Became higher": (100, 30.0),
                                           "Became lower": (100, 25.0), "Remained higher": (100, 40.0)})}
    assert audit_tables(t)                               # 605 - 600 = 5
    out = protect_tables(t)
    assert not audit_tables(out)
    g = out["09g_cumulative_incidence"]
    hidden = g["Patients"] == "—"
    assert hidden.any()
    curve = ["Cumulative incidence of death (%)", "95% CI low (%)", "95% CI high (%)"]
    assert (g.loc[hidden, curve] == "—").all().all()
    assert (g.loc[~hidden, "Cumulative incidence of death (%)"] != "—").all()
    # A curve still shown next to its hidden size (edited by hand, or an older kit) is reported by the audit.
    old = {**out, "09g_cumulative_incidence": t["09g_cumulative_incidence"].assign(Patients=g["Patients"])}
    assert any("shown next to the hidden" in m for m in audit_tables(old))


def test_09e_hospice_deaths_cannot_give_back_a_small_number_of_hospice_discharges():
    hypo = _patterns({"Remained lower": 100, "Became higher": 100, "Became lower": 100, "Remained higher": 100})
    vaso = _patterns({"Neither window": 100, "Early window only": 100, "Later window only": 100, "Both windows": 100})
    t = {"09c_burden_transitions": _09c(hypo, vaso),
         "09e_two_window_cox": _09e([(cs.VASO_MODEL, cs.PRIMARY, "300", "60"),
                                     (cs.VASO_MODEL, "Hospice discharge counted as death", "300", "65")])}
    assert audit_tables(t)                               # 65 - 60 = 5 hospice discharges
    out = protect_tables(t)
    assert not audit_tables(out)
    assert (out["09e_two_window_cox"]["Deaths"] == "—").any()


def test_09e_second_term_row_is_hidden_with_the_first():
    hypo = _patterns({"Remained lower": 100, "Became higher": 100, "Became lower": 100, "Remained higher": 100})
    vaso = _patterns({"Neither window": 100, "Early window only": 100, "Later window only": 100, "Both windows": 100})
    t = {"09c_burden_transitions": _09c(hypo, vaso),
         "09e_two_window_cox": _09e([(cs.VASO_MODEL, cs.PRIMARY, "300", "60"),
                                     (cs.VASO_MODEL, "Hospice discharge counted as death", "300", "65")])}
    e = protect_tables(t)["09e_two_window_cox"]
    for _, g in e.groupby("Analysis"):
        assert g["Deaths"].nunique() == 1 and g["Patients"].nunique() == 1


# ---- Pooling 09e (coordinating center) ------------------------------------------------------------

def test_09e_is_pooled_per_model_analysis_and_term_and_the_site_forest_draws():
    from utils.figures import site_forest
    keys = ["Model", "Analysis", "Term", "Unit"]
    sites = {}
    for s, lhr in (("SITEA", 0.10), ("SITEB", 0.30)):
        e = _09e([(cs.VASO_MODEL, cs.PRIMARY, "300", "60")])
        e["log HR"], e["SE of log HR"] = lhr, 0.1
        e["HR"], e["95% CI low"], e["95% CI high"] = np.exp(lhr), np.exp(lhr - 0.196), np.exp(lhr + 0.196)
        sites[s] = {"09e": e}
    by = pooling.meta_rows(sites, "09e", keys, "HR")
    po = pooling.pool_hrs(by, keys, min_sites=2)
    assert len(po) == 2 and set(po["Term"]) == {cs.TERM_EARLY, cs.TERM_LATE}
    assert po["Pooled HR"].iloc[1] == pytest.approx(np.exp(0.2), abs=1e-3) and po["Deaths"].iloc[1] == 120
    fig = site_forest(by, po, cs.PRIMARY, cs.TERM_LATE, "t")
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)
