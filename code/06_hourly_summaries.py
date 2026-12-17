import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="06 · Hourly MAP / NEE and discharge disposition")

with app.setup:
    import marimo as mo

    from utils.clif_io import read_intermediate
    from utils.config import load_config
    from utils.figures import disposition_figure, trajectory_figure
    from utils.outputs import published_tables, save_figure, synthetic_banner, update_manifest, write_tables
    from utils.tables import disposition_shared, hourly_table
    from utils.time_zero import icu_band


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 06 · Hourly MAP and NEE by survival, and discharge disposition

    **Purpose.** The descriptive summaries of the original analysis (python/06 and the trajectory / disposition
    figures):

    * hourly mean ± SEM of MAP and of NEE for hours 0–71 after time zero (ED arrival), survivors vs
      non-survivors (all cohort patients with a value in that hour; NEE only over in-hospital hours);
      an hour with fewer than 11 patients in a group shows no mean. *Kit change:* no per-hour patient
      count (the NEE count is the patients still in hospital, so its hour-to-hour drops would list
      deaths and discharges per hour);
    * discharge disposition: every category, never merged; counts under 11 hidden, plus the smallest
      shown category when the hidden ones would add up to fewer than 11; hidden rows are listed
      alphabetically (their size order would leak).

    **Inputs.** `intermediate/cohort, time_zero, hourly_map, hourly_nee .parquet` (01, 03).

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `06a_hourly_map_by_survival.csv` | hour, group, mean MAP, SEM |
    | `06b_hourly_nee_by_survival.csv` | hour, group, mean NEE, SEM |
    | `06c_discharge_disposition.csv` | patients per discharge category |
    | `06d_map_trajectory`, `06e_nee_trajectory`, `06f_discharge_disposition` `.svg / .png` | figures drawn from 06a-06c |
    """)
    return


@app.cell
def _():
    cfg = load_config()
    synthetic_banner(cfg)
    return (cfg,)


@app.cell
def _(cfg):
    _cohort = read_intermediate(cfg, "cohort")
    _map = hourly_table(read_intermediate(cfg, "hourly_map"), "map_mean", _cohort, digits=2)
    _nee = hourly_table(read_intermediate(cfg, "hourly_nee"), "nee", _cohort, digits=4)
    _disp = disposition_shared(_cohort["discharge_category"])
    tables, written = write_tables(cfg, {
        "06a_hourly_map_by_survival": _map,
        "06b_hourly_nee_by_survival": _nee,
        "06c_discharge_disposition": _disp,
    }, context=published_tables(cfg, before="06"))
    tables["06c_discharge_disposition"]
    return tables, written


@app.cell
def _(cfg, tables, written):
    # Shaded band: when patients reached the ICU (25th-75th centile of hours from time zero, as in 01d).
    _band = icu_band(read_intermediate(cfg, "time_zero"))
    _note = (f"Mean ± SEM per hour after {cfg.time_zero_label} (time zero). An hour with fewer than 11 patients in a "
             "group is not shown. Survivors = alive at hospital discharge."
             + (" Shaded band: interquartile range of the time of ICU admission; dash-dot line: its median (01d)."
                if _band else ""))
    _figs = save_figure(cfg, trajectory_figure(
        tables["06a_hourly_map_by_survival"], "Mean arterial pressure (mmHg)",
        _note + " MAP: measured, or (SBP + 2 × DBP) / 3 where no measured MAP exists in that hour.",
        threshold=cfg.hypotension_threshold_mmhg, t0_label=cfg.time_zero_label, icu_band=_band), "06d_map_trajectory")
    _figs += save_figure(cfg, trajectory_figure(
        tables["06b_hourly_nee_by_survival"], "Norepinephrine equivalent dose (mcg/kg/min)",
        _note + " NEE (Goradia 2021) at the start of each in-hospital hour; 0 = no vasopressor running.",
        t0_label=cfg.time_zero_label, icu_band=_band),
        "06e_nee_trajectory")
    _figs += save_figure(cfg, disposition_figure(tables["06c_discharge_disposition"]), "06f_discharge_disposition")
    update_manifest(cfg, "06_hourly_summaries", written + _figs)
    print(f"06: hourly summaries and disposition written ({len(written)} tables, {len(_figs) // 2} figures)")
    mo.image(str(_figs[1]))
    return


if __name__ == "__main__":
    app.run()
