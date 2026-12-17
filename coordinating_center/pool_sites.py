import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Coordinating center · pooled hazard ratios")

with app.setup:
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from utils import pooling, theme  # noqa: E402
    from utils.figures import site_forest  # noqa: E402

    SITES = PROJECT_ROOT / "coordinating_center" / "site_outputs"
    OUT = PROJECT_ROOT / "coordinating_center" / "pooled_outputs"
    KEYS = ["Landmark (h)", "Exposure", "Unit"]
    KEYS_09 = ["Model", "Analysis", "Term", "Unit"]
    LATER, MAIN = "Hours 24–72", "Main analysis"
    EXPECTED = ["01b", "01d", "01e", "01f", "01g", "04a", "05b", "06a", "06b", "06c", "07a", "07b", "07d",
                "08a", "08b", "08d", "09a", "09c", "09e", "09g", "09j", "09l", "09n"]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Coordinating center · pooled Cox hazard ratios

    Reads only what sites sent back (`coordinating_center/site_outputs/<SITE>/`, aggregate files with
    every count 0 or ≥ 11) and pools two tables:

    * `09e_two_window_cox.csv` (the main inferential models): per model × analysis × term (hours
      0–24 / 24–72), and the **site-specific forest of the later-window (hours 24–72) HRs of the main
      analysis, followed by the pooled estimate**;
    * `07b_cox_hazard_ratios.csv` (the original landmark models): per landmark × exposure.

    For both: the site log HRs (full-precision log HR and SE; from the 95% CI only if those columns are
    missing) are combined by a random-effects meta-analysis: REML τ², Hartung–Knapp 95% CI (t with
    sites − 1 df), 95% prediction interval with ≥ 3 sites (`utils/pooling.py`). A model is pooled only
    when ≥ 2 sites fitted it with identical row labels (so the same threshold and unit). Summed
    patients / deaths are left blank when a site hid its count.

    Run the D2 audit on each site folder first (see `coordinating_center/README.md`).

    **Outputs** (`coordinating_center/pooled_outputs/`): `POOLED_site_inventory.csv`;
    `POOLED_two_window_cox_by_site.csv`, `POOLED_two_window_cox_pooled.csv`,
    `POOLED_later_window_forest.svg / .png`; `POOLED_cox_hr_by_site.csv`, `POOLED_cox_hr_pooled.csv`,
    `POOLED_cox_forest.svg / .png`.
    """)
    return


@app.cell
def _():
    sites = pooling.load_sites(SITES) if SITES.is_dir() else {}
    unreadable = pooling.unreadable_sites(SITES)
    if unreadable:
        print(f"Site folders with CSVs but no <SITE>_<code>_... files (not pooled): {unreadable}")
    inventory = pooling.inventory(sites, EXPECTED) if sites else pd.DataFrame()
    print(f"{len(sites)} site folder(s) found in {SITES.relative_to(PROJECT_ROOT)}")
    pooling.check_same_time_zero(inventory)   # stops: hazard ratios from different time zeros are not pooled
    pooling.check_same_arrest_rule(inventory)  # stops: cohorts with different arrest-code rules are not pooled
    inventory
    return inventory, sites


@app.cell
def _(sites):
    by_site_09 = pooling.meta_rows(sites, "09e", KEYS_09, "HR") if sites else pd.DataFrame()
    pooled_09 = pooling.pool_hrs(by_site_09, KEYS_09, min_sites=2) if len(by_site_09) else pd.DataFrame()
    pooled_09
    return by_site_09, pooled_09


@app.cell
def _(sites):
    by_site = pooling.meta_rows(sites, "07b", KEYS, "HR") if sites else pd.DataFrame()
    pooled = pooling.pool_hrs(by_site, KEYS, min_sites=2) if len(by_site) else pd.DataFrame()
    pooled
    return by_site, pooled


@app.function
def forest(by_site: pd.DataFrame, pooled: pd.DataFrame):
    """One row per landmark x exposure: each site's HR (grey circle) and the pooled HR (black diamond)."""
    groups = list(by_site.groupby(KEYS, sort=False))
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(groups) + 1.8))
    sites = sorted(by_site["site"].unique())
    offsets = np.linspace(-0.25, 0.25, len(sites)) if len(sites) > 1 else [0.0]
    ax.axvline(1.0, color=theme.GREY, linestyle="--", linewidth=0.8, zorder=0)
    labels = []
    for yi, (key, g) in enumerate(groups[::-1]):
        for s, off in zip(sites, offsets):
            r = g[g["site"] == s]
            if len(r):
                ax.hlines(yi + off, r["lo"], r["hi"], color=theme.GREY, linewidth=0.9)
                ax.plot(r["hr"], [yi + off], "o", color=theme.GREY, markersize=3.5)
        p = pooled[(pooled[KEYS] == pd.Series(key, index=KEYS)).all(axis=1)] if len(pooled) else pooled
        if len(p):
            p = p.iloc[0]
            ax.hlines(yi, p["95% CI low"], p["95% CI high"], color=theme.BLACK, linewidth=1.6)
            ax.plot(p["Pooled HR"], yi, "D", color=theme.BLACK, markersize=6)
        labels.append(f"{key[1]} · {key[0]} h landmark\n{key[2]}")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xscale("log")
    ax.minorticks_off()
    ticks = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlabel("Hazard ratio of in-hospital death (log scale)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Landmark Cox models across sites (exploratory)", fontsize=10, loc="left", fontweight="bold")
    ax.text(0, -0.9 / max(len(groups), 1) - 0.08,
            f"Grey: each site ({', '.join(sites)}). Black diamond: random-effects pooled HR (REML, Hartung–Knapp "
            "95% CI), shown when at least 2 sites fitted the model.", transform=ax.transAxes, fontsize=7, style="italic")
    plt.tight_layout()
    return fig


@app.function
def save(fig, stem: str) -> None:
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


@app.cell
def _(by_site, by_site_09, inventory, pooled, pooled_09):
    if by_site.empty and by_site_09.empty:
        mo.output.replace(mo.callout(mo.md("No site has sent a `09e_two_window_cox.csv` or `07b_cox_hazard_ratios.csv` "
                                           "with a fitted model yet: nothing to pool."), kind="warn"))
        print("Nothing to pool: no fitted 09e / 07b models in site_outputs/.")
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        inventory.to_csv(OUT / "POOLED_site_inventory.csv", index=False, encoding="utf-8")
        if not by_site_09.empty:
            by_site_09.to_csv(OUT / "POOLED_two_window_cox_by_site.csv", index=False, encoding="utf-8")
            pooled_09.to_csv(OUT / "POOLED_two_window_cox_pooled.csv", index=False, encoding="utf-8")
            _fig = site_forest(
                by_site_09, pooled_09, MAIN, LATER,
                "Later-window exposure (hours 24–72 after ED arrival) and subsequent in-hospital death, by site",
                "Main analysis of 09e at each site: both windows in one Cox model, adjusted for the same clinical "
                "variables (age, sex, Charlson, day-1 non-cardiovascular SOFA, first lactate; the hypotension model "
                "also for MAP coverage); time from 72 h after ED arrival to day 30. Grey: each site. Black "
                "diamond: random-effects pooled HR (REML, Hartung–Knapp 95% CI), shown when at least 2 sites "
                "fitted the model. A site that could not fit the model (too few deaths) is not shown.")
            if _fig is not None:
                save(_fig, "POOLED_later_window_forest")
        if not by_site.empty:
            by_site.to_csv(OUT / "POOLED_cox_hr_by_site.csv", index=False, encoding="utf-8")
            pooled.to_csv(OUT / "POOLED_cox_hr_pooled.csv", index=False, encoding="utf-8")
            save(forest(by_site, pooled), "POOLED_cox_forest")
        print(f"Pooled {len(pooled_09)} two-window and {len(pooled)} landmark model rows across "
              f"{max(by_site_09['site'].nunique() if len(by_site_09) else 0, by_site['site'].nunique() if len(by_site) else 0)} "
              f"site(s): {OUT.relative_to(PROJECT_ROOT)}/")
    return


if __name__ == "__main__":
    app.run()
