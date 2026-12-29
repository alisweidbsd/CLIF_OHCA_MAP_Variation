import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="04 · Table 1")

with app.setup:
    import marimo as mo

    from utils.clif_io import read_intermediate
    from utils.config import load_config
    from utils.figures import table1_figure
    from utils.hemodynamics import nee_summary
    from utils.outputs import (
        HIDDEN,
        MIN_CELL,
        protect_tables,
        published_tables,
        save_figure,
        stop_note,
        synthetic_banner,
        update_manifest,
        write_table,
    )
    from utils.tables import build_table1, hide_whole_rows, suppress_small_cells


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 04 · Table 1: cohort characteristics by survival to discharge

    **Purpose.** The Table 1 of the original analysis (python/04, layout and formats unchanged): N, mortality, age,
    sex, race, ethnicity, Charlson score, six comorbidities, and mean / peak NEE over the
    in-hospital hours of 0–72 h. P values: Welch's t-test for means; chi-square for proportions;
    race and ethnicity levels are each compared with the site's largest category (never Unknown,
    Other or Missing).

    **Kit change.** A missing race or ethnicity is shown as its own level "Missing" (only if any),
    so each block adds up to N and the small-cell check is complete.

    **Small cells.** The original rule (counts under 11 hidden; a row with any hidden cell is hidden
    whole; race / ethnicity levels checked against the column total), then the kit's
    complementary-suppression check of this table (with `protect_across_tables`, together with the
    earlier shared tables). Every hidden cell shows "—".

    **Inputs.** `intermediate/cohort, comorbidities, hourly_nee .parquet` (01-03).

    **Outputs.** `04a_table1_by_survival.csv`; `04b_table1.svg / .png` (drawn from 04a).
    """)
    return


@app.cell
def _():
    cfg = load_config()
    synthetic_banner(cfg)
    return (cfg,)


@app.cell
def _(cfg):
    _nee = nee_summary(read_intermediate(cfg, "hourly_nee"))
    cohort = (read_intermediate(cfg, "cohort")
              .merge(read_intermediate(cfg, "comorbidities"), on="encounter_id", how="left")
              .merge(_nee, on="encounter_id", how="left"))
    return (cohort,)


@app.cell
def _(cfg, cohort):
    _t, _ = suppress_small_cells(build_table1(cohort))
    _n_surv = int(cohort["survived_to_discharge"].sum())
    _n_died = len(cohort) - _n_surv
    if min(_n_surv, _n_died) < MIN_CELL:
        # Too few survivors or deaths to show the two columns at all.
        _t[["Survivors", "NonSurvivors", "PValue"]] = HIDDEN
        _t.loc[_t["Variable"] == "Mortality, n (%)", "Overall"] = HIDDEN
        stop_note("04: fewer than 11 survivors or 11 deaths - the survivor / non-survivor columns are hidden.")
    _p = protect_tables({"04a_table1_by_survival": _t}, context=published_tables(cfg, before="04"),
                        across_tables=cfg.protect_across_tables)
    table1 = hide_whole_rows(_p["04a_table1_by_survival"])
    _written = [write_table(cfg, table1, "04a_table1_by_survival")]
    _written += save_figure(cfg, table1_figure(table1), "04b_table1")
    update_manifest(cfg, "04_table1", _written)
    print(f"04: Table 1 written ({len(table1)} rows)")
    table1
    return


if __name__ == "__main__":
    app.run()
