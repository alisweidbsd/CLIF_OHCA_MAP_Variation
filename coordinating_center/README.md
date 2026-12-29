# Coordinating center (lead site only)

This folder combines the aggregate folders that sites send back. Sites do not run anything here.

## Steps

1. Each site sends its `output/final_no_phi/` folder (zipped; README, Before you share). Unzip it
   to `coordinating_center/site_outputs/<SITE>/`, e.g. from the kit folder on macOS / Linux, for a
   site named SITEA:

   ```bash
   unzip final_no_phi_send.zip -d coordinating_center/site_outputs/SITEA
   ```

   The folder name becomes the site's label. Files are found by their output codes in any subfolder
   layout, so a zip that holds a `final_no_phi/` folder works too. Delete any `.DS_Store` or
   `__MACOSX` that unzipping leaves behind.
2. Audit each site's bundle again (for SITEA):

   ```bash
   uv run python code/D2_disclosure_audit.py coordinating_center/site_outputs/SITEA
   ```

   - It must print `✔ no shown or derivable counts of 1-10` for every part, followed by how that
     site's tables were checked: `(each table by itself)`, so a count under 11 can often still be
     worked out by putting several of them side by side, or `(all tables together)`.
   - It must print no `✖` line. A `✖` about file names means the site's files are not named
     `<SITE>_<code>_...`, and they would not be pooled either.
3. Run `uv run python coordinating_center/pool_sites.py` (or `uv run marimo edit coordinating_center/pool_sites.py`).
4. Results go to `coordinating_center/pooled_outputs/`:
   - `POOLED_site_inventory.csv`: per site, the cohort size, the time zero as run (01d) and which
     files were sent
   - `POOLED_two_window_cox_by_site.csv`, `POOLED_two_window_cox_pooled.csv` (09e)
   - `POOLED_later_window_forest.svg / .png`: each site's later-window (hours 24–72) HR of the main
     analysis, then the pooled HR, one panel per model (hypotension burden, vasopressor dose)
   - `POOLED_cox_hr_by_site.csv`, `POOLED_cox_hr_pooled.csv`, `POOLED_cox_forest.svg / .png` (07b)

## What is pooled, and how

Two hazard-ratio tables are pooled: the two-window Cox models (`09e`, the main inferential models:
hours 0–24 and 24–72 in one model, per model × analysis × term) and the original landmark Cox models
(`07b`, per landmark × exposure).

- **Method.** For each analysis, the sites' log HRs are combined by random-effects
  meta-analysis, using each site's full-precision `log HR` and `SE of log HR` columns; the SE
  is taken from the 95% Wald CI only if those columns are missing.
  - τ² by REML;
  - Hartung–Knapp 95% CI (t with sites − 1 df, q factor floored at 1);
  - 95% prediction interval when there are ≥ 3 sites.
- **Which models.** A model is pooled when ≥ 2 sites fitted it with identical row labels (07b:
  landmark, exposure, unit; 09e: model, analysis, term, unit, so the same MAP threshold). A site
  with too few deaths for a model leaves its HR blank (09e "Note") and is left out of that model.
- **Counts.** Patients and deaths are summed over the sites. The sum is left blank when a site hid
  its count.
- **Time zero.** Since 2026-12-11 time zero is ED arrival (01d). A site that ran the v1 rule (ICU
  admission), or an older kit (no 01d), measures every window from another time: `pool_sites.py`
  stops with a list of the sites by time zero when they differ (the full rule text is compared, so ED
  arrival with and without the vital-sign look-back differ too); pool only sites with the same one.
- **Subgroups.** The prior-hypertension rows of 09e are pooled like any other analysis (per
  subgroup); their interaction p is per site, in the Note.
- **Adjustment.** "Adjusted for" says whether the sites adjusted for the same variables. A site drops
  a covariate that does not vary, e.g. if all its MAP is measured.

The other site tables (Table 1, characteristics 08a, missingness 08b, Kaplan-Meier, hourly
summaries, time zero 01d, hemodynamic course 09a and 09j, patterns 09c, cumulative incidence 09g,
burden and vasopressor use by outcome 09l) are read side by side, not pooled. The severity-adjusted
landmark models (09n, added 2026-12-14) have the columns of 07b; this version does not pool them yet.

The code is in `utils/pooling.py`. It is tested in `tests/test_pooling.py`, which checks the
meta-analysis against the published REML result of the BCG vaccine meta-analysis.

**Limitation.** With 2–3 sites the pooled interval is wide by design. With one site, the notebook
writes that site's estimates and no pooled HR.

`site_outputs/` and `pooled_outputs/` are never part of the kit sent to sites:
`make_share_bundle.py` leaves them out, and `.gitignore` excludes them.
