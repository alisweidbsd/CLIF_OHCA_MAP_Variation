import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="05 · Survival")

with app.setup:
    import marimo as mo
    import pandas as pd

    from utils.clif_io import read_intermediate, write_intermediate
    from utils.config import load_config
    from utils.figures import flow_diagram, n_text, status_figure
    from utils.outputs import fmt_count, published_tables, save_figure, synthetic_banner, update_manifest, write_tables
    from utils.survival import status_table, survival_data


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 05 · Survival from time zero (ED arrival)

    **Purpose.** The survival outputs (python/05 and the attrition figure of the original analysis; the
    Kaplan-Meier curve was replaced, see below):

    * **Survival time** = hours from time zero (ED arrival; 01d) to hospital discharge or death. Event =
      in-hospital death. Invalid times are dropped and counted (05a): missing, negative, or a recorded
      stay over `max_plausible_stay_days` (known issue #13).
    * **Outcome status over time** (05b / 05c; *kit change 2026-12-12*, replaces the Kaplan-Meier table
      and curve): at 24 h and 72 h (the landmarks), day 7, day 14 and day 30 after time zero, how many
      patients have died in hospital, been discharged alive, or are still in hospital, with % and 95%
      CI. Death and discharge alive are competing events and nobody is censored before day 30, so these
      are the cumulative incidences (Aalen-Johansen) and their Wilson intervals. At 24 h and 72 h the
      groups are exactly 07a's (died / discharged before the hour, still in hospital at it); at days 7,
      14 and 30 they count up to and including that hour, like 07b's deaths by day 30 and 09g. Why the
      change: the Kaplan-Meier curve censored patients at discharge alive, which overstates in-hospital
      mortality, and its numbers at risk every 12 h gave back the deaths and discharges of each
      interval (PHI audit and simulated mentor review of the first real run, 2026-12-12).
    * **Analysis subset** (the original attrition figure): cohort → at least one MAP hour in
      0–72 h → also a valid survival time.

    Patients had to reach the ICU (within 24 h of ED arrival, cohort step 4b) to enter the cohort, so
    nobody dies between ED arrival and ICU admission. The landmark analyses (07, 09) start at 24 h or
    later and are not affected.

    Survival by hypotension burden ("option B" of the original analysis) is in notebook 07 (07d / 07e): it uses the
    same patients as the 72 h landmark MAP models, so the two are protected together.

    **Small cells.** The exclusion counts in 05a and every count of 05b are protected by complementary
    suppression (utils/disclosure_specs.py), with 07a, 07b and 09g, which show the same patients: a hidden
    count cannot be worked out from the totals or from the differences between time points.

    **Inputs.** `intermediate/cohort, time_zero, hourly_map .parquet` (01, 03).

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `05a_survival_exclusions.csv` | invalid survival times by reason |
    | `05b_outcome_status.csv` | died in hospital / discharged alive / still in hospital at 24 h, 72 h, day 7, 14 and 30: patients, %, 95% CI |
    | `05c_outcome_status.svg / .png` | the %s of 05b with their CIs, drawn at those time points only |
    | `05f_analysis_subset_flow.csv` | cohort → MAP data → valid survival time |
    | `05g_analysis_subset_flow.svg / .png` | flow diagram drawn from 05f |
    | `intermediate/survival.parquet` | survival time per patient (**local only**) |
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
    surv, _excl = survival_data(cohort, read_intermediate(cfg, "time_zero"), cfg.max_plausible_stay_days)
    _ = write_intermediate(cfg, surv[["encounter_id", "duration_h", "event"]], "survival")
    # 05a: the cohort, each reason, the total, and the patients kept.
    exclusions = pd.concat([
        pd.DataFrame({"Reason": ["Final analytic cohort"], "Patients": [len(cohort)]}),
        _excl,
        pd.DataFrame({"Reason": ["Valid survival time (used in 05b, 05c, 05f, 05g and 07)"], "Patients": [len(surv)]}),
    ], ignore_index=True)
    exclusions["Patients"] = exclusions["Patients"].map(fmt_count)
    return cohort, exclusions, hmap, surv


@app.cell
def _(cfg, surv):
    outcome_status = status_table(surv, cfg.landmark_hours, cfg.horizon_h)
    return (outcome_status,)


@app.cell
def _(cfg, cohort, hmap, surv):
    _n = len(cohort)
    _with_map = set(hmap.loc[hmap["hour_bin"] < cfg.window_hours, "encounter_id"]) & set(cohort["encounter_id"])
    _subset = _with_map & set(surv["encounter_id"])
    subset_flow = pd.DataFrame({
        "Step": ["Final analytic cohort",
                 "  excluded: no MAP value in 0–72 h after time zero",
                 f"  excluded: invalid survival time (missing, negative, or stay over {cfg.max_plausible_stay_days} days)",
                 "MAP/NEE/survival analysis subset"],
        "Patients": [fmt_count(v) for v in (_n, _n - len(_with_map), len(_with_map) - len(_subset), len(_subset))],
    })
    return (subset_flow,)


@app.cell
def _(cfg, exclusions, outcome_status, subset_flow):
    # One protection run over all three tables, with the earlier notebooks' shared tables as context.
    tables, written = write_tables(cfg, {
        "05a_survival_exclusions": exclusions,
        "05b_outcome_status": outcome_status,
        "05f_analysis_subset_flow": subset_flow,
    }, public={"landmark_hours": cfg.landmark_hours}, context=published_tables(cfg, before="05"))
    tables["05a_survival_exclusions"]
    return tables, written


@app.cell
def _(cfg, tables, written):
    _figs = save_figure(cfg, status_figure(
        tables["05b_outcome_status"], t0_label=cfg.time_zero_label,
        footnote=(f"Patients with a valid survival time, by status after {cfg.time_zero_label} (time zero): died in "
                  "hospital, discharged alive (competing events; nobody is censored before day "
                  f"{cfg.cox_horizon_days}, so these are cumulative incidences), or still in hospital. At 24 h and 72 h: "
                  "died / discharged before the hour; at the days: up to the end of that hour. Bars: 95% Wilson CI. "
                  "Patients entered the cohort only if they reached the ICU, so nobody dies before ICU admission. "
                  "A hidden value (—, small-cell rule) is not drawn.")),
        "05c_outcome_status")
    _f = tables["05f_analysis_subset_flow"]
    _fig = flow_diagram(
        [{"title": "Final analytic cohort", "detail": None, "n": n_text(_f.at[0, "Patients"])},
         {"title": "MAP/NEE/survival analysis subset", "detail": "72 h MAP data + valid survival time",
          "n": n_text(_f.at[3, "Patients"]), "final": True}],
        [{"title": "Excluded", "detail": (f"No MAP in 0–72 h: {n_text(_f.at[1, 'Patients'])}\n"
                                          f"Invalid survival time: {n_text(_f.at[2, 'Patients'])}"),
          "n": ""}, None],
        caption="— = hidden (small-cell rule: fewer than 11, or hidden so that a count under 11 cannot be worked out).")
    _figs += save_figure(cfg, _fig, "05g_analysis_subset_flow")
    update_manifest(cfg, "05_survival", written + _figs)
    print(f"05: survival outputs written ({len(written)} tables, {len(_figs) // 2} figures)")
    mo.image(str(_figs[1]))
    return


if __name__ == "__main__":
    app.run()
