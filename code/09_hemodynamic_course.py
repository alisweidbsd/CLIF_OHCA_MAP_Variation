import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="09 · Hemodynamic course, early-to-late patterns and two-window Cox models")

with app.setup:
    import marimo as mo
    import numpy as np
    import pandas as pd

    from utils import course as cs
    from utils.characteristics import window_summary
    from utils.clif_io import read_intermediate
    from utils.config import load_config
    from utils.figures import (burden_vaso_figure, cif_figure, course_figure, severity_forest, transition_figure,
                               two_window_forest)
    from utils.hemodynamics import hourly_nee
    from utils.outputs import fmt_count, published_tables, save_figure, synthetic_banner, update_manifest, write_tables
    from utils.survival import BASE_COVARIATES as LM_BASE_COVARIATES
    from utils.survival import cox_rows, landmark_frame, window_exposures


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 09 · Hemodynamic course over the first three days, early-to-late patterns and two-window Cox models (new)

    **Purpose.** Added after the PI meeting of 2026-12-11. Do patients who subsequently die show less
    improvement in hypotension burden or vasopressor requirement, and is *later* exposure associated
    with subsequent death after accounting for first-day exposure?

    **Cohort.** The 72 h landmark cohort of notebook 07: alive and in hospital 72 h after time zero
    (ED arrival; 01d), with a valid survival time. The same patients in every output, so a changing population
    cannot create an apparent improvement over time. **Outcome:** in-hospital death from 72 h to day 30
    after time zero ("subsequent death").

    **All patients** (09j / 09k, user decision 2026-12-11): Figure 1 again for every patient with a valid
    survival time, in three groups: died before 72 h, died 72 h to day 30, alive at day 30 or discharged
    alive. Each block counts the patients in hospital during it (a patient who died at 30 h counts in
    0–24 h and, for its 6 in-hospital hours, in 24–48 h). Descriptive only: it shows the early deaths
    that the 72 h landmark leaves out; the models stay on the landmark cohort (no immortal time, no
    exposure measured after the outcome).

    **Exposures** (hour bins after time zero): early 0–24 h, later 24–72 h (09a: 0–24, 24–48,
    48–72 h). Hypotension burden = % of the *observed* hours (hours with a MAP value) with MAP < 65 mmHg;
    no MAP hour in a window = no burden for it. Mean NEE over the window. Vasopressor exposure = NEE > 0 in
    any hour of the window ("both windows" does not mean an uninterrupted infusion).

    | Output | What it answers |
    |---|---|
    | `09a` / `09b` hemodynamic course | median [IQR] burden and NEE per block, by subsequent death: less improvement in those who die? |
    | `09c` / `09d` early-to-late patterns | how common are improvement, worsening and continued exposure (higher burden = more than `burden_pattern_threshold_pct`, 10%, of observed hours; a descriptive cut-off fixed before the multicenter analysis) |
    | `09e` / `09f` two-window Cox models (main inferential result) | HR of early and later exposure entered together; hypotension model per 10 percentage points (adjusted for the clinical covariates and MAP coverage 0–72 h), vasopressor model per 0.1 mcg/kg/min (clinical covariates) |
    | `09e` / `09i` sensitivity analyses and diagnostics | base adjustment; MAP < 75 / 85 mmHg; hospice = death; rates carried forward at most 12 h; day-2 SOFA added; prior hypertension yes / no (subgroups, interaction p in the Note); proportional-hazards and non-linearity tests of the main models |
    | `09g` / `09h` cumulative incidence | subsequent death by hypotension pattern, day 3 to 30, discharge alive as a competing event (Aalen–Johansen) |
    | `09j` / `09k` hemodynamic course, all patients | Figure 1 for every patient: died before 72 h / died 72 h to day 30 / alive |
    | `09l` / `09m` burden and vasopressor use by outcome (added 2026-12-14) | the 72 h cohort by subsequent death: A, mean hypotension burden per interval (0–24, 24–48, 48–72 h; 95% CI from a patient bootstrap); B, % receiving a vasopressor at exactly 24, 48 and 72 h (95% Wilson CI) |
    | `09n` / `09o` severity-adjusted landmark Cox models (added 2026-12-14) | 07b's landmark models (24 h and 72 h, one exposure each) with non-cardiovascular SOFA and first lactate on day 1 added; complete cases; exploratory |

    Clinical covariates: age (per 10 years), male sex, Charlson score, non-cardiovascular SOFA day 1 and
    first lactate day 1 (notebook 08); complete cases. The cardiovascular SOFA component is left out: it is
    defined by the vasopressor dose and MAP. A later-window association supports additional prognostic
    association; better prediction would need a separate model-performance comparison. Associations, not
    causal effects. Sites send 09e; the coordinating center pools the later-window HRs.

    **Inputs.** `intermediate/cohort, time_zero, comorbidities, severity, hourly_map, hourly_nee,
    pressor_events, survival .parquet`.

    **Outputs.** `09a_hemodynamic_course.csv`, `09b_hemodynamic_course.svg/.png`,
    `09c_burden_transitions.csv`, `09d_burden_transitions.svg/.png`, `09e_two_window_cox.csv`,
    `09f_two_window_forest.svg/.png`, `09g_cumulative_incidence.csv`, `09h_cumulative_incidence.svg/.png`,
    `09i_two_window_sensitivity.svg/.png`, `09j_hemodynamic_course_all_patients.csv`,
    `09k_hemodynamic_course_all_patients.svg/.png`, `09l_burden_and_vasopressors_by_outcome.csv`,
    `09m_burden_and_vasopressors_by_outcome.svg/.png`, `09n_cox_hazard_ratios_severity_adjusted.csv`,
    `09o_cox_forest_severity_adjusted.svg/.png`.
    """)
    return


@app.cell
def _():
    cfg = load_config()
    synthetic_banner(cfg)
    return (cfg,)


@app.cell
def _(cfg):
    cohort = read_intermediate(cfg, "cohort")
    hmap = read_intermediate(cfg, "hourly_map")
    hnee = read_intermediate(cfg, "hourly_nee")
    surv = read_intermediate(cfg, "survival")
    _, kept = landmark_frame(surv, cs.LANDMARK_H, cfg.horizon_h)
    kept["encounter_id"] = kept["encounter_id"].astype(str)
    ids = pd.Index(kept["encounter_id"], name="encounter_id")
    return cohort, hmap, hnee, ids, kept, surv


@app.cell
def _(cfg, cohort, hmap, hnee, ids, kept):
    # Exposures per kept patient (index encounter_id).
    thr = cfg.hypotension_threshold_mmhg
    _e = window_summary(hmap, hnee, ids, *cs.EARLY, thr)
    _l = window_summary(hmap, hnee, ids, *cs.LATE, thr)
    x = pd.DataFrame(index=ids)
    x["nee_early"], x["nee_late"] = _e["mean_nee"], _l["mean_nee"]
    x["vaso_early"], x["vaso_late"] = _e["any_vaso"], _l["any_vaso"]
    x["coverage_0_72"] = window_summary(hmap, hnee, ids, 0, 72, thr)["coverage_pct"]
    for _t in (thr, *cfg.sensitivity_thresholds_mmhg):
        x[f"burden_early_{_t:g}"] = window_summary(hmap, hnee, ids, *cs.EARLY, _t)["burden_pct"]
        x[f"burden_late_{_t:g}"] = window_summary(hmap, hnee, ids, *cs.LATE, _t)["burden_pct"]
    # Sensitivity: charted rates carried forward at most sensitivity_carry_forward_h (open question C).
    _capped, _ = hourly_nee(cohort, read_intermediate(cfg, "time_zero"), read_intermediate(cfg, "pressor_events"),
                            cfg.window_hours, cfg.sensitivity_carry_forward_h)
    x["nee_early_cap"] = window_summary(hmap, _capped, ids, *cs.EARLY, thr)["mean_nee"]
    x["nee_late_cap"] = window_summary(hmap, _capped, ids, *cs.LATE, thr)["mean_nee"]
    # Design facts the small-cell rules rely on (utils/disclosure_specs.py, spec_09): every kept patient
    # is in hospital for all 72 hours, so has both NEE windows (also with the carry-forward cap), and
    # MAP coverage is known for everyone with MAP values in both windows.
    _need = ["nee_early", "nee_late", "vaso_early", "vaso_late", "nee_early_cap", "nee_late_cap"]
    assert x[_need].notna().all().all(), "a kept patient lacks NEE"
    _both = x[f"burden_early_{thr:g}"].notna() & x[f"burden_late_{thr:g}"].notna()
    assert x.loc[_both, "coverage_0_72"].notna().all()
    assert (kept["duration_h"] >= cs.LANDMARK_H).all()
    return thr, x


@app.cell
def _(cfg, cohort, ids, kept, thr, x):
    # Covariates and the analysis frame (one row per kept patient).
    _c = cohort.assign(encounter_id=cohort["encounter_id"].astype(str)).set_index("encounter_id")
    _cm = read_intermediate(cfg, "comorbidities")
    _cm = _cm.assign(encounter_id=_cm["encounter_id"].astype(str)).set_index("encounter_id")
    _sev = read_intermediate(cfg, "severity")
    _sev = _sev.assign(encounter_id=_sev["encounter_id"].astype(str)).set_index("encounter_id")
    cov = pd.DataFrame({
        "age_per10": _c["age_at_admission"] / 10,
        "male": (_c["sex_category"] == "Male").astype(float),
        "charlson": _cm["comorbidity_score_manual"].astype(float),
        "sofa_noncv_d1": _sev["sofa_noncv_d1"], "sofa_noncv_d2": _sev["sofa_noncv_d2"],
        "lactate_first": _sev["lab_lactate_first"],
        "htn": _cm["hypertension"].astype(float),   # prior hypertension (present on admission, notebook 02)
    }).reindex(ids)
    # Every kept patient has the base covariates (as 07 checks), so the base-adjustment models use
    # all kept patients (NEE) / all with MAP values in both windows (hypotension): spec_09 relies on it.
    assert cov[cs.BASE_COVARIATES + ["htn"]].notna().all().all(), "a kept patient lacks age, sex, Charlson or the hypertension flag"
    data = kept.set_index("encounter_id").join(x).join(cov).reset_index()
    data_hospice = cs.hospice_outcome(kept, _c["discharge_category"], cfg.horizon_h).set_index("encounter_id")
    data_hospice = data_hospice.join(x).join(cov).reset_index()
    hypo = cs.hypotension_pattern(x[f"burden_early_{thr:g}"], x[f"burden_late_{thr:g}"], cfg.burden_pattern_threshold_pct)
    vaso = cs.vasopressor_pattern(x["vaso_early"], x["vaso_late"])
    return data, data_hospice, hypo, vaso


@app.cell
def _(cfg, cohort, hnee, ids, x):
    # 09l panel B: NEE at exactly 24, 48 and 72 h after time zero. utils.hemodynamics.hourly_nee gives the rate at
    # the start of each hour, so hour h IS the rate at h hours. 72 h lies past the stored hours 0-71, so the same
    # reconstruction (notebook 03's carry-forward setting) is run one hour further on the full medication record
    # (pressor_events is not cut at 72 h); nothing is shifted to hours 23, 47 or 71. It must reproduce the stored
    # hourly NEE exactly, so 24 h and 48 h are the values behind 07b's and 09c's exposures. A stay that ends exactly
    # at a checkpoint has no NEE there and counts as not receiving.
    _ext, _ = hourly_nee(cohort, read_intermediate(cfg, "time_zero"), read_intermediate(cfg, "pressor_events"),
                         max(cs.CHECKPOINTS) + 1, cfg.nee_max_carry_forward_h)
    _ext = _ext.astype({"encounter_id": str})
    _key = ["encounter_id", "hour_bin"]
    _mine = _ext[_ext["hour_bin"] < cfg.window_hours].sort_values(_key).reset_index(drop=True)
    _stored = hnee.astype({"encounter_id": str}).sort_values(_key).reset_index(drop=True)
    assert (len(_mine) == len(_stored) and list(_mine.columns) == list(_stored.columns)
            and all((_mine[_c].to_numpy() == _stored[_c].to_numpy()).all() for _c in _key)
            and all(np.array_equal(_mine[_c].to_numpy(float), _stored[_c].to_numpy(float), equal_nan=True)
                    for _c in _mine.columns if _c not in _key)), (
        "the NEE reconstruction run to 72 h does not reproduce the stored hourly NEE of notebook 03 (was config.json "
        "changed after notebook 03 ran?): run the kit again from notebook 03")
    nee_at = (_ext[_ext["hour_bin"].isin(cs.CHECKPOINTS)]
              .pivot(index="encounter_id", columns="hour_bin", values="nee")
              .reindex(index=ids, columns=list(cs.CHECKPOINTS)))
    # Design facts spec_09 relies on: a vasopressor running at 24 or 48 h is NEE > 0 in an hour of 24-72 h (09c's
    # later window, inside 07b's 0-72 h).
    for _h in cs.CHECKPOINTS:
        if cs.LATE[0] <= _h < cs.LATE[1]:
            assert not ((nee_at[_h] > 0) & (x["vaso_late"] != 1)).any()
    return (nee_at,)


@app.cell
def _(cfg, cohort, data, hmap, hnee, surv, thr):
    # 09n: 07b's landmark Cox models (utils.survival.cox_rows: one exposure per model, 0 h to the landmark) with the
    # two severity covariates of 09e's main models added (non-cardiovascular SOFA and first lactate on day 1,
    # notebook 08). Complete cases: patients without these values are left out.
    _c = cohort.assign(encounter_id=cohort["encounter_id"].astype(str)).set_index("encounter_id")
    _cm = read_intermediate(cfg, "comorbidities")
    _cm = _cm.assign(encounter_id=_cm["encounter_id"].astype(str)).set_index("encounter_id")
    _sev = read_intermediate(cfg, "severity")
    _sev = _sev.assign(encounter_id=_sev["encounter_id"].astype(str)).set_index("encounter_id")
    _cov = pd.DataFrame({
        "age_per10": _c["age_at_admission"] / 10,
        "male": (_c["sex_category"] == "Male").astype(float),
        "charlson": _cm["comorbidity_score_manual"].astype(float),
        "sofa_noncv_d1": _sev["sofa_noncv_d1"], "lactate_first": _sev["lab_lactate_first"],
    })
    _rows, _nee_ids, _map_ids, _events = [], {}, {}, {}
    for _L in cfg.landmark_hours:
        _, _kept = landmark_frame(surv, _L, cfg.horizon_h)
        _kept["encounter_id"] = _kept["encounter_id"].astype(str)
        _x = window_exposures(hmap, hnee, _kept["encounter_id"], _L, thr)
        _d = (_kept.merge(_cov, left_on="encounter_id", right_index=True, how="left")
              .merge(_x, left_on="encounter_id", right_index=True, how="left"))
        # Design facts spec_09 relies on (as 07 checks for 07b): every kept patient has the base covariates and
        # NEE, so the NEE models' patients = the kept with both severity values, the MAP models' = those of them
        # with >= 1 MAP hour; the two models of each family share their patients.
        assert _d[[*LM_BASE_COVARIATES, "mean_nee", "any_vasopressor"]].notna().all().all(), \
            f"{_L} h: a kept patient lacks a covariate or NEE value"
        assert (_d["mean_map"].notna() == (_d["map_hours"] > 0)).all()
        assert (_d["hypotension_burden_pct"].notna() == (_d["map_hours"] > 0)).all()
        _cc = _d[list(cs.SEVERITY_COVARIATES)].notna().all(axis=1)
        _nee_ids[_L] = set(_d.loc[_cc, "encounter_id"])
        _map_ids[_L] = set(_d.loc[_cc & (_d["map_hours"] > 0), "encounter_id"])
        _events[_L] = _d.set_index("encounter_id")["lm_event"]
        _new = cox_rows(_d, _L, thr, cfg.min_events_per_term, extra=cs.SEVERITY_COVARIATES)
        for _r in _new:
            _ids = _map_ids[_L] if _r["Exposure"].startswith(("Hypotension burden", "Mean MAP")) else _nee_ids[_L]
            assert _r["Patients"] == fmt_count(len(_ids)), f"{_L} h: complete cases differ from the model's"
        _rows += _new
    # The NEE models of a later landmark are a part of an earlier one's, with the same outcome; at 72 h they are
    # 09e's main vasopressor model, and 09e's main hypotension model is a part of the MAP models.
    _lms = sorted(_nee_ids)
    for _a, _b in zip(_lms, _lms[1:]):
        assert _nee_ids[_b] <= _nee_ids[_a]
        assert (_events[_b].loc[list(_nee_ids[_b])] == _events[_a].loc[list(_nee_ids[_b])]).all()
    for _L in _lms:
        assert _map_ids[_L] <= _nee_ids[_L]
    if cs.LANDMARK_H in _nee_ids:
        _vmain = data.dropna(subset=["nee_early", "nee_late", *cs.CLINICAL_COVARIATES])
        _hmain = data.dropna(subset=[f"burden_early_{thr:g}", f"burden_late_{thr:g}", "coverage_0_72",
                                     *cs.CLINICAL_COVARIATES])
        assert set(_vmain["encounter_id"]) == _nee_ids[cs.LANDMARK_H]
        assert set(_hmain["encounter_id"]) <= _map_ids[cs.LANDMARK_H]
        # 09e's main hypotension model: exactly those of them with MAP values in both windows (spec_09, 2026-12-14)
        _both = data[f"burden_early_{thr:g}"].notna() & data[f"burden_late_{thr:g}"].notna()
        assert set(_hmain["encounter_id"]) == set(data.loc[_both, "encounter_id"]) & _nee_ids[cs.LANDMARK_H]
    severity_cox = pd.DataFrame(_rows).reindex(columns=cs.SEVERITY_COX_COLUMNS)
    return (severity_cox,)


@app.cell
def _(cfg, data, data_hospice, thr):
    def _hyp(t):
        u = f"per 10 percentage points of observed hours with MAP < {t:g} mmHg"
        return [(f"burden_early_{t:g}", cs.TERM_EARLY, 10.0, u), (f"burden_late_{t:g}", cs.TERM_LATE, 10.0, u)]

    _nee = [("nee_early", cs.TERM_EARLY, 0.1, "per 0.1 mcg/kg/min"), ("nee_late", cs.TERM_LATE, 0.1, "per 0.1 mcg/kg/min")]
    _cap = [(c + "_cap", term, s, u) for c, term, s, u in _nee]
    _clin, _base, _k = cs.CLINICAL_COVARIATES, cs.BASE_COVARIATES, cfg.min_events_per_term
    _cov = ["coverage_0_72"]
    _rows = []
    _rows += cs.two_window_rows(cs.HYPO_MODEL, cs.PRIMARY, data, _hyp(thr), _clin + _cov, _k, diagnostics=True)
    _rows += cs.two_window_rows(cs.HYPO_MODEL, "Base adjustment (age, sex, Charlson, MAP coverage)", data, _hyp(thr),
                                _base + _cov, _k)
    for _t in cfg.sensitivity_thresholds_mmhg:
        _rows += cs.two_window_rows(cs.HYPO_MODEL, f"Threshold MAP < {_t:g} mmHg", data, _hyp(_t), _clin + _cov, _k)
    _rows += cs.two_window_rows(cs.HYPO_MODEL, "Hospice discharge counted as death", data_hospice, _hyp(thr),
                                _clin + _cov, _k)
    _rows += cs.two_window_rows(cs.HYPO_MODEL, "Day-2 non-cardiovascular SOFA added", data, _hyp(thr),
                                _clin + _cov + ["sofa_noncv_d2"], _k)
    _rows += cs.subgroup_rows(cs.HYPO_MODEL, data, _hyp(thr), _clin + _cov, _k)
    _rows += cs.two_window_rows(cs.VASO_MODEL, cs.PRIMARY, data, _nee, _clin, _k, diagnostics=True)
    _rows += cs.two_window_rows(cs.VASO_MODEL, "Base adjustment (age, sex, Charlson)", data, _nee, _base, _k)
    _rows += cs.two_window_rows(cs.VASO_MODEL, f"Rates carried forward at most {cfg.sensitivity_carry_forward_h:g} h",
                                data, _cap, _clin, _k)
    _rows += cs.two_window_rows(cs.VASO_MODEL, "Hospice discharge counted as death", data_hospice, _nee, _clin, _k)
    _rows += cs.two_window_rows(cs.VASO_MODEL, "Day-2 non-cardiovascular SOFA added", data, _nee,
                                _clin + ["sofa_noncv_d2"], _k)
    _rows += cs.subgroup_rows(cs.VASO_MODEL, data, _nee, _clin, _k)
    cox = pd.DataFrame(_rows).reindex(columns=cs.COX_COLUMNS)
    return (cox,)


@app.cell
def _(cfg, cox, data, hmap, hnee, hypo, kept, nee_at, severity_cox, surv, thr, vaso):
    course = cs.course_table(hmap, hnee, kept, thr)
    course_all = cs.course_table(hmap, hnee, None, thr, groups=cs.all_patient_groups(surv, cfg.horizon_h))
    transitions = cs.transition_table(hypo, vaso, cfg.burden_pattern_threshold_pct, thr)
    cif = cs.cif_table(data, hypo, cfg.horizon_h)
    burden_vaso = cs.burden_vaso_table(hmap, hnee, kept, nee_at, thr, cfg.cox_horizon_days)
    context = published_tables(cfg, before="09")
    tables, written = write_tables(cfg, {
        "09a_hemodynamic_course": course,
        "09c_burden_transitions": transitions,
        "09e_two_window_cox": cox,
        "09g_cumulative_incidence": cif,
        "09j_hemodynamic_course_all_patients": course_all,
        "09l_burden_and_vasopressors_by_outcome": burden_vaso,
        "09n_cox_hazard_ratios_severity_adjusted": severity_cox,
    }, public={"landmark_hours": cfg.landmark_hours}, context=context)
    return context, tables, written


@app.cell
def _(cfg, context, tables, thr, written):
    _t = tables
    _tz = cfg.time_zero_label
    _cohort = (f"Patients alive and in hospital 72 h after {_tz} (time zero); subsequent death = in-hospital "
               f"death from 72 h to day {cfg.cox_horizon_days}.")
    _figs = save_figure(cfg, course_figure(_t["09a_hemodynamic_course"], t0_label=_tz, footnote=(
        _cohort + f" A: % of observed hours with MAP < {thr:g} mmHg (patients without a MAP value in a block are left "
        "out of that block). B: mean norepinephrine-equivalent dose. Points: median; bars: interquartile range; "
        "shown only from 11 or more patients.")), "09b_hemodynamic_course")
    _figs += save_figure(cfg, course_figure(_t["09j_hemodynamic_course_all_patients"], t0_label=_tz, footnote=(
        f"All patients with a valid survival time, by outcome: died in hospital before 72 h, died 72 h to day "
        f"{cfg.cox_horizon_days}, alive at day {cfg.cox_horizon_days} or discharged alive. Each block counts the "
        "patients in hospital during it (in-hospital hours only), so later blocks hold fewer patients. "
        f"A: % of observed hours with MAP < {thr:g} mmHg. B: mean norepinephrine-equivalent dose. Points: median; "
        "bars: interquartile range; shown only from 11 or more patients. Descriptive: the models (09e) use the "
        "72 h landmark cohort.")), "09k_hemodynamic_course_all_patients")
    _figs += save_figure(cfg, transition_figure(_t["09c_burden_transitions"], footnote=(
        _cohort + f" A: higher burden = more than {cfg.burden_pattern_threshold_pct:g}% of observed hours with MAP < "
        f"{thr:g} mmHg (a descriptive cut-off, not a clinical one); patients with MAP values in both windows. "
        "B: vasopressor = NEE > 0 in any hour of the window; 'both' does not mean an uninterrupted infusion. "
        "% of the panel's patients; — = hidden (small-cell rule).")), "09d_burden_transitions")
    _cox = _t["09e_two_window_cox"]
    _figs += save_figure(cfg, two_window_forest(_cox[_cox["Analysis"] == cs.PRIMARY],
                                                "Early and later exposure and subsequent in-hospital death (two-window Cox models)",
                                                footnote=(_cohort + " Early (0–24 h) and later (24–72 h) exposure entered together. "
                                                          "Adjusted for age, sex, Charlson score, non-cardiovascular SOFA and first "
                                                          "lactate on day 1 (hypotension model: also MAP coverage). Discharged alive "
                                                          "= event-free to day 30. Associations, not causal effects.")),
                         "09f_two_window_forest")
    _figs += save_figure(cfg, two_window_forest(_cox, "Two-window Cox models: main analysis (black) and sensitivity analyses (grey)",
                                                footnote=_cohort + " See 09e for each analysis's patients, deaths and covariates."),
                         "09i_two_window_sensitivity")
    _figs += save_figure(cfg, cif_figure(_t["09g_cumulative_incidence"], t0_label=_tz, footnote=(
        _cohort + " Aalen–Johansen cumulative incidence with discharge alive as a competing event, by early-to-late "
        "hypotension pattern (09c). A day is drawn (marker) only when the deaths by then, and since the last drawn "
        "day, are 0 or at least 11; a dotted line bridges hidden days, where the curve is not shown.")),
        "09h_cumulative_incidence")
    _checkpoints = ", ".join(f"{_h}" for _h in cs.CHECKPOINTS[:-1]) + f" and {cs.CHECKPOINTS[-1]}"
    _figs += save_figure(cfg, burden_vaso_figure(_t["09l_burden_and_vasopressors_by_outcome"], t0_label=_tz, threshold=thr,
                                                 footnote=(
        f"Unadjusted descriptive analysis restricted to patients alive and in hospital 72 h after {_tz} (time zero), by "
        f"outcome: in-hospital death from 72 h to day {cfg.cox_horizon_days}, or no in-hospital death by day "
        f"{cfg.cox_horizon_days} (discharged alive at any time, hospice included, or alive in hospital at day "
        f"{cfg.cox_horizon_days}). Error bars: 95% confidence intervals. A: mean over patients of each patient's % of "
        f"observed hours with an hourly MAP < {thr:g} mmHg in the interval (each patient weighs the same; zero burden "
        "included). A patient with no MAP value in an interval is left out of it, so MAP availability may vary between "
        f"intervals. 95% CI from {cs.N_BOOT:,} patient-bootstrap replicates (seed {cs.BOOT_SEED}), resampling patients "
        "within each group with their three intervals together. B: % of all patients in the group, patients off "
        "vasopressors included, with a vasopressor running (reconstructed norepinephrine-equivalent dose > 0) at exactly "
        f"{_checkpoints} h; 95% Wilson CI. A value from fewer than 11 patients is not shown; — = hidden (small-cell "
        "rule).")), "09m_burden_and_vasopressors_by_outcome")
    _sev = _t["09n_cox_hazard_ratios_severity_adjusted"]
    _lms = " or ".join(f"{_h} h" for _h in sorted(cfg.landmark_hours))
    _figs += save_figure(cfg, severity_forest(_sev, base=context.get("07b_cox_hazard_ratios"), footnote=(
        f"Patients alive and in hospital at the landmark ({_lms} after {_tz}, time zero), followed to day "
        f"{cfg.cox_horizon_days}; discharged alive = event-free. Exposures measured over 0 h to the landmark. One exposure "
        "per model, adjusted for age, sex, Charlson score, % of hours with measured MAP, non-cardiovascular SOFA on day 1 "
        f"and first lactate on day 1 (MAP exposures: also any vasopressor); day 1 = {cfg.severity_lookback_h:g} h before "
        "to 24 h after time zero. Complete cases: patients without these severity values are left out. "
        "{counts}— = not shown, because it could reveal a count of 1–10. Fitted only with at least "
        f"{cfg.min_events_per_term} deaths per model term. Associations, not causal effects.")),
        "09o_cox_forest_severity_adjusted")
    update_manifest(cfg, "09_hemodynamic_course", written + _figs)
    _fitted = pd.to_numeric(_cox["HR"], errors="coerce").notna().sum()
    _sev_fitted = pd.to_numeric(_sev["HR"], errors="coerce").notna().sum()
    print(f"09: hemodynamic course, patterns, two-window Cox ({_fitted} of {len(_cox)} terms fitted), cumulative "
          f"incidence, burden and vasopressor use by outcome, and severity-adjusted landmark Cox ({_sev_fitted} of "
          f"{len(_sev)} fitted) written")
    _cox
    return


if __name__ == "__main__":
    app.run()
