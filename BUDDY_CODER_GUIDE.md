# Buddy coder guide

You are the independent reviewer who checks this kit before it goes to the CLIF sites. This page says
what the kit does, what each notebook produces, how to run it, how the code fits together, which
safeguards exist, and what we most want checked. Record what you find in `BUDDY_TEST_REPORT.md`.

## 1. The study in brief

The kit describes blood pressure (MAP) and vasopressor dose in the first 72 h after hospital arrival in
adults with likely out-of-hospital cardiac arrest (OHCA), and how they relate to in-hospital death.

- **Cohort.** A cardiac-arrest ICD code flagged present on admission and an ED visit in the same
  encounter; age 18 or older; first ICU admission 0–24 h after ED arrival; the patient's first
  qualifying encounter; sex recorded and a known discharge outcome. Hospitalizations that share
  `hospitalization_joined_id` (e.g. an ED encounter and the inpatient stay that follows) count as one
  encounter. One encounter per patient.
- **Time zero = ED arrival:** the first ADT row with `location_category` = `ed`, or a vital sign
  charted up to 60 min before it when that is earlier. Every window counts from time zero: hours 0–72,
  the day-1 and day-2 severity windows, the 24 h and 72 h landmarks and survival time.
- **Exposures.** Hourly MAP (measured; where an hour has none, derived from SBP and DBP); hypotension
  burden (% of hours with MAP < 65 mmHg); hourly norepinephrine-equivalent dose (NEE, mcg/kg/min).
  Hourly MAP is the mean of the hour's measured readings. Hourly NEE is not a mean or median: it is the
  rate running at the start of each hour (each drug's last charted rate at or before that moment,
  carried forward until the next record; a 'stop' counts as 0). Rate changes that do not last to the
  start of an hour are not counted. Mean and peak NEE over a window are the mean and highest of these
  hourly values.
- **Outcome.** In-hospital death (`discharge_category` = `Expired`), followed to day 30. Hospice and
  every other discharge alive count as survivors (one 09e sensitivity analysis counts hospice as death).
- **Models.** Landmark Cox models at 24 h and 72 h (07) and two-window Cox models with the 0–24 h and
  24–72 h exposures in one model (09e). The coordinating center pools the site hazard ratios of 07b and
  09e.
- **Privacy.** Every shared count is 0 or 11 or more, and no count of 1–10 can be worked out from any
  shared table by itself. Working one out by combining several tables is prevented only with the
  setting `"protect_across_tables": true`. Patient-level files never leave the site.

Full definitions: `README.md`, sections "Cohort" and "Key definitions".

## 2. What each notebook does and what you'll get

`run_all.py` runs the notebooks in this order. Every shared file is named `{SITE}_<code>_<description>`
(`SYNTHETIC_…` on synthetic data). A table is a CSV; a figure is an SVG plus a PNG. `docs/OUTPUT_GUIDE.md`
describes every column.

| Notebook | What it does | What you'll get |
|---|---|---|
| `00_data_checks` | Checks the site's CLIF tables before anything else runs: tables and columns present, how timestamps are stored, mCIDE category values, the years covered. Stops with a message when a problem would make later filters miss rows (e.g. 'ICU' instead of 'icu', mixed time-zone storage) | 00a file check · 00b date / time check · 00c mCIDE category check · 00d data date span (years only) |
| `01_cohort` | Links hospitalizations into encounters, applies the cohort steps and sets time zero | 01a cohort definition as run · 01b cohort funnel (encounters at each step and at each exclusion) · 01c CONSORT diagram · 01d time zero: its source (ADT ED row or an earlier vital sign) and the hours from ED arrival to ICU admission · 01e encounters with an ICU stay, by when their first ICU admission was (the 0–24 h step) · 01f admission type (e.g. transfers) at the arrest-code and ICU-timing steps · 01g follow-up of 01e / 01f: present-on-admission flag, locations before and after the ED |
| `02_comorbidities` | Charlson score (Quan) and six comorbidity flags from diagnosis codes present on admission | no shared file (used by 04, 07, 08 and 09) |
| `03_map_nee` | Hourly MAP and NEE for hours 0–71 after time zero | 03a extraction counts: records read, dropped and converted, by reason |
| `04_table1` | Table 1 by survival to discharge | 04a Table 1 · 04b Table 1 figure |
| `05_survival` | Survival time, outcome status over 30 days, the analysis subset | 05a survival exclusions · 05b outcome status at 24 h, 72 h and days 7, 14 and 30 (died in hospital / discharged alive / still in hospital, % with 95% CI) · 05f analysis-subset flow |
| `06_hourly_summaries` | Hourly MAP and NEE by survival; discharge disposition | 06a hourly MAP by survival · 06b hourly NEE by survival · 06c discharge disposition · 06d MAP trajectory · 06e NEE trajectory · 06f disposition figure |
| `07_cox_landmark` | Landmark Cox models at 24 h and 72 h, one exposure per model (hypotension burden, mean MAP, mean NEE, any vasopressor, each over 0 h to the landmark); survival to discharge by hypotension burden | 07a landmark exclusions · 07b hazard ratios (**pooled**) · 07c forest plot · 07d survival to discharge by burden bin |
| `08_severity_characteristics` | Labs, GCS, ventilation and SOFA (via clifpy) on day 1 (1 h before to 24 h after time zero) and day 2 (24–48 h); patient characteristics by outcome and by discharge disposition | 08a characteristics: overall, died, survived, home, facility or other, hospice, with P values · 08b missing values for every row of 08a · 08c lab units charted vs CLIF units · 08d arrival characteristics by the arrest code's present-on-admission flag |
| `09_hemodynamic_course` | The course over hours 0–24, 24–48 and 48–72, for patients alive at 72 h (by later death) and for all patients; early-to-late patterns; two-window Cox models; cumulative incidence of death; burden and vasopressor use by outcome; the 07 landmark models adjusted for illness severity | 09a burden and NEE per block, 72 h cohort · 09c early-to-late patterns · 09e two-window Cox models with sensitivity analyses and a prior-hypertension subgroup (**pooled**) · 09f Figure 1: forest plot of 09e · 09g / 09h Figure 2: cumulative incidence of death by pattern · 09i forest plot of every 09e analysis · 09j burden and NEE per block, all patients · 09l / 09m Figure 3: mean burden per block and % receiving a vasopressor at 24, 48 and 72 h, by outcome · 09n / 09o Figure 4: the 07b models adjusted for day-1 non-cardiovascular SOFA and first lactate |
| `D1_data_quality_checks` | Shows how the MAP and NEE rules behave on the site's data | D1a MAP records by `vital_name`, excluded or kept · D1b patients by MAP source (measured / derived) · D1c vasopressor records by dose unit · D1d vasopressor records by MAR action · D1e vasopressor records charted at the same time · D1f how long rates are carried forward |
| `D2_disclosure_audit` | Re-reads every shared CSV and SVG and checks the small-cell rules | no file: prints ✔ or ✖ for each part. The last line of `run_all.py` must read "Disclosure audit clean" |

Where the files go:

- **Run on site data:** `output/final_no_phi/`, with `README_outputs.md` (a copy of
  `docs/OUTPUT_GUIDE.md`) and two part folders: `00-07_main_study/` (notebooks 00–09) and
  `D1_data_quality/`. Each part folder also holds `{SITE}_run_manifest.json` (package versions and
  settings, no data paths) and `{SITE}_tables.html` (a styled copy of its tables).
- **Synthetic run:** the same set in `output/synthetic_demo/final/`, with the `SYNTHETIC_` prefix.
- **Patient-level working files:** `output/intermediate_phi/` (synthetic run:
  `output/synthetic_demo/intermediate/`). These are never shared.

## 3. Run it first (synthetic data, under a minute)

The code blocks hold commands only, so they paste cleanly into zsh, bash or PowerShell. Start in the
kit folder (README, Quick start, step 0). Install and run the unit tests (no CLIF data needed, a few
seconds), then copy the template to a synthetic-run config in your home folder:

```bash
uv sync
uv run pytest
cp config/config_template.json "$HOME/vaso_synthetic.json"
```

(PowerShell: the same three lines work.) Edit `vaso_synthetic.json` in your home folder:
`"site_name": "SYNTH"`, `"cohort_mode": "synthetic_standin"` and `"data_directory"` = the folder of
the CLIF 2.1 synthetic data set. Then run the kit with that config. macOS / Linux:

```bash
VASO_CONFIG_PATH="$HOME/vaso_synthetic.json" uv run python run_all.py
```

Windows PowerShell (the last line clears the setting, so a later real run reads `config/config.json`):

```powershell
$env:VASO_CONFIG_PATH = "$HOME/vaso_synthetic.json"
uv run python run_all.py
Remove-Item Env:VASO_CONFIG_PATH
```

Outputs land in `output/synthetic_demo/final/<part>/` with a `SYNTHETIC_` prefix, and every figure
carries a red "SYNTHETIC DATA" banner. The synthetic data have no cardiac-arrest codes, so a stand-in
cohort is used: an ED visit plus any vasopressor record, then a fixed random sample of 3,000. **The
numbers are not OHCA results.**

If you have CLIF data at your site, run again with `config/config.json` (`cohort_mode` = `ohca_icd`;
README, Quick start, step 2).

To read a notebook with its outputs, e.g. Table 1: `uv run marimo edit code/04_table1.py` (other
notebooks: the file names in `code/`). Every notebook starts with a header cell: purpose,
definitions, inputs, outputs.

## 4. Reading order

| # | File | Why read it |
|---|---|---|
| 1 | `README.md` | the study, cohort, required CLIF tables, settings, key definitions, small-cell rules |
| 2 | `utils/cohort.py`, `utils/time_zero.py`, `code/01_cohort.py` | linked encounters, cohort definition and CONSORT; time zero (ED arrival), which every later window counts from |
| 3 | `utils/hemodynamics.py`, `code/03_map_nee.py` | hourly MAP and NEE: most of the CLIF-specific risk |
| 4 | `utils/survival.py`, `code/05_survival.py`, `code/07_cox_landmark.py` | survival, landmark sets, Cox models |
| 5 | `utils/disclosure.py`, `utils/disclosure_specs.py`, `utils/outputs.py` | small-cell protection |
| 6 | `utils/tables.py`, `code/04_table1.py`, `code/06_hourly_summaries.py` | Table 1, hourly summaries, disposition |
| 7 | `code/D1_data_quality_checks.py`, `code/D2_disclosure_audit.py` | site checks and the final audit |
| 8 | `coordinating_center/pool_sites.py`, `utils/pooling.py` | pooling of the hazard ratios |
| 9 | `utils/severity.py`, `utils/characteristics.py`, `code/08_severity_characteristics.py` | labs, GCS, SOFA via clifpy; characteristics by outcome and disposition; missingness |
| 10 | `utils/course.py`, `code/09_hemodynamic_course.py` | course by block, patterns, two-window Cox models, cumulative incidence; burden and vasopressor use by outcome (09l / 09m); severity-adjusted landmark models (09n / 09o) |

## 5. How the code fits together

- **Notebooks** (`code/`) are marimo files that also run as plain scripts. `run_all.py` runs them in
  order and stops at the first failure.
- **Logic** lives in `utils/` and is unit-tested (`tests/`). The notebooks mostly read, call and
  write.
- **Files passed between notebooks** are patient-level parquet files in the intermediate folder
  (`utils/clif_io.py`: `write_intermediate` / `read_intermediate`). They are never shared.
- **Shared files** are written only through `utils/outputs.py`:
  - `write_tables` runs complementary suppression, then the write-time check;
  - `save_figure` writes SVG + PNG;
  - figures are drawn from the protected tables.
- **CLIF reading** (`utils/clif_io.py`) uses DuckDB: only the needed columns and rows. IDs come back
  as text and timestamps as UTC.
- **Encounters.** Notebook 01 links hospitalizations that share `hospitalization_joined_id` into one
  encounter (`encounter_id`) and writes `encounter_map.parquet`. Every later notebook reads CLIF rows
  through `clif_io.read_encounter_table`, which returns them keyed by `encounter_id`. All analysis
  code is keyed by `encounter_id`, one per patient.
- **Settings** (`utils/config.py`) are validated when loaded. `VASO_CONFIG_PATH` selects another
  config file (test and sensitivity runs).

## 6. Safeguards to verify

| Safeguard | Where |
|---|---|
| A count of 1–10 is never written | `outputs.small_cell_violations` (every table, at write time) |
| No ID column is ever written | `outputs.write_table` (`ID_COLUMN_NAMES`) |
| No count of 1–10 can be worked out from a table by itself (default), or by combining it with the other tables, the earlier notebooks' included (`"protect_across_tables": true`) | `outputs.protect_tables(across_tables=…)`, `disclosure_specs.table_units`; re-audited by D2 the same way |
| … also when two sums are linked through a hidden total (combining tables: e.g. 01b first step and 05a valid, cohort hidden) | `Grid._linked_sums` (a hidden total replaced by its parts, up to twice) |
| No stray file is shared unaudited (top of the bundle, nested `final_no_phi/`) | D2 `expand`, `stray_files` |
| One mark ("—") for every hidden cell | `outputs.HIDDEN`, `disclosure.HIDDEN_MARK` |
| Figures show only protected numbers | every figure function takes a protected table |
| Figure text checked for small counts | D2 `figure_counts` (SVG text) |
| Patient-level files stay local | `output/intermediate_phi/`, `.gitignore`, `make_share_bundle.py` allow-list |
| Synthetic outputs cannot pass as results | `SYNTHETIC_` prefix, separate folder, banner on figures |
| The design facts the protection relies on (e.g. NEE-model patients = landmark kept set) | asserted in `07_cox_landmark.py` and `09_hemodynamic_course.py` |

## 7. What we most want you to check

1. **Time zero** (`time_zero.time_zero_table`, `first_vitals_near_arrival`, `cohort.icu_within`). Time
   zero is ED arrival. It sets every window of the study, so it is the most consequential logic in the
   kit:
   - the ED arrival time: the first ADT `ed` row, or an earlier vital sign within the 60 min look-back
     (height / weight excluded; vital signs of every linked hospitalization count);
   - cohort step 4b: first ICU admission 0–24 h after ED arrival by the rule (`arrival_times`); is the
     CONSORT row right when an ED visit is a separate hospitalization linked by
     `hospitalization_joined_id`?
   - every later notebook reads `time_zero.parquet` (`time_zero_dttm`), none recomputes it;
   - the pre-ICU rows of 08a (`characteristics.pre_icu_features`) and the ICU band of 06d / 06e.
2. **Cohort** (`cohort.link_encounters`, `build_cohort`):
   - linking by `hospitalization_joined_id` (and sites that leave it empty);
   - which hospitalization gives age, discharge time and outcome;
   - the patient's first qualifying encounter;
   - the exclusion of unknown outcomes ('Missing', 'Still Admitted').
3. **NEE** (`hemodynamics.hourly_nee`, `pressor_events`, `dose_conversion`, `lookup_weight`):
   - units and their conversion, including the weight step for doses charted without /kg;
   - caps, 'stop' handling, same-time ties;
   - the carry-forward with `merge_asof`, across the linked hospitalizations of an encounter;
   - the `.values` assignment (positional on purpose: assigning the bare Series would align on the
     index and scramble the rates);
   - hours after discharge.
4. **MAP** (`hemodynamics.hourly_map`):
   - the `vital_name` exclusion;
   - SBP / DBP pairing by time and site;
   - measured MAP wins within an hour;
   - the 0–71 h window.
5. **Comorbidities** (`charlson.prep_diagnoses`): the present-on-admission rule (`poa_yes`).
6. **Landmark Cox models** (`survival.landmark_frame`, `window_exposures`, `fit_cox`):
   - no look-ahead;
   - the risk set at *L*;
   - censoring of patients discharged alive (they count as event-free to day 30);
   - the events-per-term rule.
7. **Small cells.** Can you work out any count of 1–10 from one shared table (00a–00d count as one,
   and so do 08a and 08b)? With `"protect_across_tables": true`, can you by combining several (the
   examples below that name two tables)? Try the funnel, the
   exclusions, Table 1 (race / ethnicity blocks, yes / no rows), 07d / 07b, the disposition table,
   the 01d sources of time zero, and the 08a P values next to small groups (a withheld P value must read
   "—" like every hidden cell, never empty: an empty one would tell which hidden cells are small; D2 flags
   it). Medians count too: a shown median means 11 or more patients with a value (`Grid.median`: 08a
   with 08b, 09a / 09j with 07a / 07b), so try a shown or hidden median next to a hidden count.
   Percentages and CIs count too: a 09g curve is hidden whenever its pattern's number of patients is
   hidden, because its % and CI would give that number back (D2 reports a % or CI shown next to the
   hidden count it goes with). The audit tables count too: 01g's column counts are 01e rows and 01f
   cells, and each 01g section adds up to its column. 08d's columns add up to the cohort N, and each of
   its yes / no rows to the same row of 08a (deaths: 08a's Died column), so try 08d with 08a. With the
   default `arrest_poa_rule` (`"present_on_admission"`) 08d's "not present" column is 0; to test the
   comparison, run once with `"arrest_poa_rule": "any"` (real data only: the synthetic stand-in has no
   arrest codes, so its patients are all in the "flag missing or no arrest code" column either way).
8. **Notebooks 08–09.**
   - the day-1 / day-2 windows (`severity.windows`, `in_window`) and the SOFA inputs (worst value,
     drugs missing rather than 0 when not running, `max_rate_in_window`; MAP = the MAP of notebook 03,
     `hemodynamics.map_readings`, measured or derived from SBP / DBP);
   - no look-ahead in 09: exposures in 0–24 / 24–72 h, outcome from 72 h; the hospice sensitivity
     outcome (`course.hospice_outcome`);
   - the 09g day rule (`course.cif_table`) and the 09 small-cell relations (`disclosure_specs.spec_09`):
     try 09c pattern cells against the 09e / 09g counts and 07b, and the prior-hypertension subgroup
     rows of 09e against the main rows;
   - the all-patients course (`course.all_patient_groups`, 09j): groups and in-hospital hours only;
   - 09l / 09n: the NEE at exactly 24, 48 and 72 h (`hourly_nee` run to 73 hours must reproduce
     the stored hours; a stay that ends at a checkpoint = not receiving), the bootstrap means
     (`course.bootstrap_means`) and the severity-adjusted models (`survival.cox_rows(extra=...)`, complete
     cases). Small cells (`disclosure_specs._spec_09l`, `_spec_09n`, `_kept_lattice`, `_missing_links`,
     `_cross_landmarks`): 09l's receiving counts against 07b's and 09c's exposed and 08a's vasopressor row
     by outcome; 09n's patients and deaths against 07b, the other landmark and the 09e main models cell by
     cell (2 x 2: with / without a MAP hour or both windows x with / without both severity values); 08b's
     missing lactate / SOFA / MAP rows against the kept; 09e's day-2 and hospice analyses of both models
     against each other; the two landmarks against each other (07b's kept without a MAP hour or unexposed
     at 24 h minus at 72 h, 09c's both windows against 07b's 24 h MAP patients, 08a / 08b's exposed / MAP
     patients not kept at 24 h against those at 72 h). Only relations the code makes true are used: the
     day-2 window and MAP hours are not cut at discharge, so day-2 values of early leavers and MAP after
     discharge are deliberately not tied to them (a relation that does not hold at a site stops the audit
     with 'do not fit');
   - the 08a rows on era, transfer, coma, inotropes, temperature and limitation of care
     (`characteristics.mentor_features`, `era_flags`, `code_status_features`): the year of ED arrival in
     site time; admission type 'osh' (transfer from another hospital); comatose = first GCS motor below 6;
     dobutamine / milrinone records (a stop or not-given record is not running); temperature readings of
     30–44 °C, fever = a reading above 37.7 °C; limitation-of-care orders from the optional `code_status`
     table, keyed by `patient_id` (`read_table(patient_ids=...)`). In a yes / no row a patient with no
     record counts as "no", and a row is empty when the site has no source at all. For small cells, try
     the years against N, comatose / fever against 08b's missing counts, orders by 72 h against those
     during the stay, and the transfers against 01f's 'osh' row (kept at step 4b).
9. **Portability.**
   - `uv sync` from a clean clone;
   - Windows paths;
   - a site without `vital_name`, `mar_action_group` or `hospitalization_joined_id`, or without the optional
     `code_status` table or `admission_type_category` (the 08a rows are empty, with a note);
   - timestamps stored without a time zone (00b).
10. **Plausibility on real data** (if you run it at a site): cohort size, mortality, % with any
    vasopressor, MAP ~70–85 mmHg in survivors, D1a names, the 03a weight rows, hours from ED arrival
    to ICU admission (01d) and the share with MAP before ICU admission (08a).

## 8. Known limitations and design choices (no need to report these, unless the code does not do what is described)

- The synthetic stand-in cohort is not OHCA. Its hazard ratios are meaningless, and some outputs are
  mostly hidden.
- A charted vasopressor rate is carried forward until the next record of the same drug, with no time
  cap (`nee_max_carry_forward_h`: `null`). 09e repeats the main models with rates carried forward at
  most 12 h, and D1f shows how long rates are carried forward at the site.
- When several records of one drug share the same `admin_dttm` (e.g. a 'stop' and a new rate), the
  highest rate is kept. D1e counts these records.
- The hypotension burden of 07 counts hours without MAP as not hypotensive (denominator: every hour
  from 0 to the landmark). 08 and 09 use the observed hours instead, and 09e adjusts for MAP coverage.
- In the CLIF synthetic data the ICU admission follows the ED time by about 1 h for nearly everyone,
  so the ICU band of 06d / 06e has almost no width; the synthetic vital signs do not start before the
  ADT ED time.
- The CLIF synthetic data link no hospitalizations and have one hospitalization per patient, and
  every dose is charted in mcg/kg/min. Linking, the first-encounter rule and the weight conversion
  are tested by the unit tests, not by the synthetic run.
- The hourly tables (06a, 06b) are protected by the cell rule only: they show no patient counts. Every
  other table, record counts included, is also protected against counts worked out from its other cells
  (and, with `protect_across_tables`, from the other tables).
  05b is an outcome-status table, not a Kaplan-Meier table, so no numbers at risk are shared.
- In a linked encounter, the ED arrival is the earliest ED row of any linked hospitalization
  (`first_location_time`), even if an earlier, separate ED visit was linked by mistake. Using the last
  ED row instead would break ED stays charted as several rows.
- A P value from a rank test (08a, 08d, continuous rows) is shown only when every group it compares has
  11 or more patients with a value; withheld, it reads "—" like every hidden cell. A P value or a median
  could still in principle narrow down a hidden count through a model; the engine checks sums and
  ranges, not models (accepted exception).
