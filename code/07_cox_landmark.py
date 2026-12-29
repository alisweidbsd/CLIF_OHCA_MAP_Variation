import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="07 · Landmark Cox models")

with app.setup:
    import marimo as mo
    import pandas as pd

    from utils.characteristics import zero_map_missing
    from utils.clif_io import read_intermediate
    from utils.config import load_config
    from utils.figures import forest_figure
    from utils.outputs import fmt_count, published_tables, save_figure, synthetic_banner, update_manifest, write_tables
    from utils.survival import burden_table, cox_rows, landmark_frame, window_exposures


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 07 · Landmark Cox models: MAP, vasopressor dose and in-hospital death (new, exploratory)

    **Purpose.** Hazard ratios for in-hospital death, same design as the temperature study's
    landmark models (user decision 2026-12-10). For each landmark *L* (`landmark_hours`, 24 h and
    72 h after time zero = ED arrival; every patient is in the ICU by 24 h, cohort step 4b):

    * **kept** = alive and in hospital at *L* (05b's "Still in hospital" at *L*); patients who
      died or were discharged alive before *L* are excluded and counted (07a);
    * **exposures** over hours 0 to *L* only (no look-ahead), one per model:
      hypotension burden (% of the *L* hours with MAP < 65 mmHg, HR per 10 points), mean MAP
      (per 10 mmHg), mean NEE (per 0.1 mcg/kg/min), any vasopressor (yes vs no);
    * **outcome** = in-hospital death from *L* to day `cox_horizon_days` (30) after time zero;
      discharged alive = event-free to day 30;
    * **adjusted for** age (per 10 y), male sex, Charlson score and % of hours with measured MAP
      (an arterial-line proxy); the two MAP models also for any vasopressor in 0 to *L* h;
    * fitted only with at least `min_events_per_term` deaths per model term (and at least 11); a
      model that does not converge or is separated (e.g. no deaths among the unexposed: HR or CI
      not finite, or beyond 1/1000–1000) is reported as "not fitted" instead of a huge HR;
    * `log HR` and `SE of log HR` are written at full precision for the pooling.

    MAP models use patients with at least one MAP hour in 0 to *L* h (at 72 h: the 07d patients).
    These are associations, not causal effects: sicker patients get more vasopressor. Sites send
    07b; the coordinating center pools the HRs (`coordinating_center/pool_sites.py`).

    **Survival by hypotension burden** (07d; "option B" of the original analysis, moved here from 05 in the kit):
    the 72 h MAP-model patients (alive and in hospital at 72 h, at least one MAP hour in 0–72 h);
    burden = % of the 72 hours with hourly MAP < 65 mmHg (hours without MAP count as not
    hypotensive). Survival to hospital discharge (any time, not only to day 30) per burden bin, with
    a Wilson 95% CI. With `protect_across_tables`, protected together with 07a / 07b: these counts are linked.

    **Inputs.** `intermediate/cohort, comorbidities, hourly_map, hourly_nee, survival .parquet`.

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `07a_landmark_exclusions.csv` | per landmark: kept, died before, discharged alive before |
    | `07b_cox_hazard_ratios.csv` | per landmark × exposure: patients, deaths, HR (95% CI), log HR and SE |
    | `07c_cox_forest.svg / .png` | forest plot drawn from 07b |
    | `07d_survival_by_hypotension_burden.csv` | survival to discharge per burden bin |
    """)
    return


@app.cell
def _():
    cfg = load_config()
    synthetic_banner(cfg)
    return (cfg,)


@app.cell
def _(cfg):
    _cohort = read_intermediate(cfg, "cohort").merge(read_intermediate(cfg, "comorbidities"),
                                                     on="encounter_id", how="left")
    covariates = pd.DataFrame({
        "encounter_id": _cohort["encounter_id"],
        "age_per10": _cohort["age_at_admission"] / 10,
        "male": (_cohort["sex_category"] == "Male").astype(float),
        "charlson": _cohort["comorbidity_score_manual"].astype(float),
    })
    survived = _cohort.set_index("encounter_id")["survived_to_discharge"]
    hmap = read_intermediate(cfg, "hourly_map")
    hnee = read_intermediate(cfg, "hourly_nee")
    surv = read_intermediate(cfg, "survival")
    return covariates, hmap, hnee, surv, survived


@app.cell
def _(cfg, hmap, hnee, surv, survived):
    # 07d: the 72 h MAP-model patients (same landmark rule and exposure window as 07b at 72 h).
    _, _kept72 = landmark_frame(surv, 72, cfg.horizon_h)
    _x = window_exposures(hmap, hnee, _kept72["encounter_id"], 72, cfg.hypotension_threshold_mmhg)
    _x = _x[_x["map_hours"] > 0].join(survived)
    burden = burden_table(_x["hypotension_burden_pct"], _x["survived_to_discharge"], cfg.hypotension_threshold_mmhg)
    return (burden,)


@app.cell
def _(cfg, covariates, hmap, hnee, surv):
    _excl_rows, _cox = [], []
    for _L in cfg.landmark_hours:
        _excl, _kept = landmark_frame(surv, _L, cfg.horizon_h)
        _x = window_exposures(hmap, hnee, _kept["encounter_id"], _L, cfg.hypotension_threshold_mmhg)
        _d = (_kept.merge(covariates, on="encounter_id", how="left")
              .merge(_x, left_on="encounter_id", right_index=True, how="left"))
        # Design checks the small-cell rules rely on (utils/disclosure_specs.py, spec_07):
        # every kept patient has all NEE-model data; MAP models = kept with >= 1 MAP hour.
        _need = ["age_per10", "male", "charlson", "pct_hours_measured_map", "mean_nee", "any_vasopressor"]
        assert _d[_need].notna().all().all(), f"{_L} h: a kept patient lacks a covariate or NEE value"
        assert (_d["mean_map"].notna() == (_d["map_hours"] > 0)).all()
        _excl_rows.append(_excl.assign(**{"Landmark (h)": _L}))
        _cox += cox_rows(_d, _L, cfg.hypotension_threshold_mmhg, cfg.min_events_per_term)
    exclusions = pd.concat(_excl_rows, ignore_index=True)[["Landmark (h)", "Group", "Patients"]]
    exclusions["Patients"] = exclusions["Patients"].map(fmt_count)
    hazard_ratios = pd.DataFrame(_cox)
    _cols = ["Landmark (h)", "Exposure", "Unit", "Patients", "Deaths", "Exposure in these patients",
             "HR", "95% CI low", "95% CI high", "p-value", "log HR", "SE of log HR", "Adjusted for", "Note"]
    for _c in _cols:
        if _c not in hazard_ratios:
            hazard_ratios[_c] = pd.NA
    hazard_ratios = hazard_ratios[_cols]
    return exclusions, hazard_ratios


@app.cell
def _(burden, cfg, exclusions, hazard_ratios, hmap, hnee, survived):
    # Each table is protected by itself. With protect_across_tables: one protection run, as 07a, 07b and 07d share
    # patients (07d = the 72 h MAP-model patients), with the earlier tables and the zeros below (unused otherwise).
    # 08b comes later and always shows its zeros: if no patient who died lacks an early MAP value, the MAP and NEE
    # models have the same deaths, so when one of the two numbers has to be hidden both have to be. Told of those
    # zeros now, this run hides both; otherwise notebook 08 has nothing left to hide and stops ("Cannot protect").
    _zeros = zero_map_missing(hmap, hnee, survived, cfg.hypotension_threshold_mmhg)
    tables, _written = write_tables(cfg, {
        "07a_landmark_exclusions": exclusions,
        "07b_cox_hazard_ratios": hazard_ratios,
        "07d_survival_by_hypotension_burden": burden,
    }, public={"landmark_hours": cfg.landmark_hours, **_zeros}, context=published_tables(cfg, before="07"))
    _written += save_figure(cfg, forest_figure(tables["07b_cox_hazard_ratios"], cfg.cox_horizon_days,
                                               cfg.min_events_per_term), "07c_cox_forest")
    update_manifest(cfg, "07_cox_landmark", _written)
    _fitted = pd.to_numeric(tables["07b_cox_hazard_ratios"]["HR"], errors="coerce").notna().sum()
    print(f"07: landmark Cox models written ({_fitted} of {len(hazard_ratios)} fitted)")
    tables["07b_cox_hazard_ratios"]
    return


if __name__ == "__main__":
    app.run()
