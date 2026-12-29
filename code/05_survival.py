import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="05 · Survival")

with app.setup:
    import marimo as mo
    import pandas as pd

    from utils.clif_io import read_intermediate, write_intermediate
    from utils.config import load_config
    from utils.outputs import fmt_count, published_tables, synthetic_banner, update_manifest, write_tables
    from utils.course import LANDMARK_H
    from utils.disclosure import MIN_CELL
    from utils.survival import landmark_frame, status_table, survival_data


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 05 · Survival from time zero (ED arrival)

    **Purpose.** The survival outputs (python/05 and the attrition figure of the original analysis; the
    Kaplan-Meier curve was replaced, see below):

    * **Survival time** = hours from time zero (ED arrival; 01d) to hospital discharge or death. Event =
      in-hospital death. Invalid times are dropped and counted (05a): missing, negative, or a recorded
      stay over `max_plausible_stay_days` (known issue #13).
    * **Outcome status over time** (05b; *kit change 2026-12-12*, replaces the Kaplan-Meier table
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

    Survival by hypotension burden ("option B" of the original analysis) is in notebook 07 (07d): it uses the
    same patients as the 72 h landmark MAP models.

    **Small cells.** The exclusion counts in 05a and every count of 05b are protected by complementary
    suppression (utils/disclosure_specs.py): a hidden count cannot be worked out from the table's totals or
    from the differences between its time points. With `protect_across_tables`, 07a, 07b and 09g, which show
    the same patients, are protected with them.

    **Inputs.** `intermediate/cohort, time_zero, hourly_map .parquet` (01, 03).

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `05a_survival_exclusions.csv` | invalid survival times by reason |
    | `05b_outcome_status.csv` | died in hospital / discharged alive / still in hospital at 24 h, 72 h, day 7, 14 and 30: patients, %, 95% CI |
    | `05f_analysis_subset_flow.csv` | cohort → MAP data → valid survival time |
    | `intermediate/survival.parquet` | survival time per patient (**local only**) |

    This notebook writes no figures.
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
        pd.DataFrame({"Reason": ["Valid survival time (used in 05b, 05f and 07)"], "Patients": [len(surv)]}),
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
def _(cfg, exclusions, outcome_status, subset_flow, surv):
    # Each table is protected by itself. With protect_across_tables: one protection run over all three, with the
    # earlier notebooks' shared tables as context and the counts in _later (both unused otherwise).
    # Figure 09m first: 07b will show the 72 h landmark's patients and their deaths by day 30 (09m's two outcome
    # groups). Given them now, the engine hides 05b's own 72 h counts when a small count needs it (e.g. 1-10
    # in-hospital deaths after day 30), instead of leaving notebook 07 no choice but to hide 07b's deaths and,
    # with them, 09m's group sizes and its whole panel B. Counts under 11 are not passed (07b hides them anyway).
    _, _kept = landmark_frame(surv, LANDMARK_H, cfg.horizon_h)
    _later = {"kept_72": len(_kept), "deaths_72": int(_kept["lm_event"].sum())}
    _later = _later if min(_later["deaths_72"], _later["kept_72"] - _later["deaths_72"]) >= MIN_CELL else {}
    tables, written = write_tables(cfg, {
        "05a_survival_exclusions": exclusions,
        "05b_outcome_status": outcome_status,
        "05f_analysis_subset_flow": subset_flow,
    }, public={"landmark_hours": cfg.landmark_hours, **_later}, context=published_tables(cfg, before="05"))
    tables["05a_survival_exclusions"]
    return tables, written


@app.cell
def _(cfg, tables, written):
    update_manifest(cfg, "05_survival", written)
    print(f"05: survival outputs written ({len(written)} tables)")
    tables["05b_outcome_status"]
    return


if __name__ == "__main__":
    app.run()
