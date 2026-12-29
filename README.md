# MAP, vasopressor dose and survival after out-of-hospital cardiac arrest — CLIF 2.1 site kit (CLIF_Vasopressor_Final)

Each site runs this kit on its own CLIF 2.1 data and sends back one folder of aggregate tables and
figures (every count 0 or ≥ 11). Patient-level data never leave the site. The coordinating center
pools the sites' Cox hazard ratios (the two-window models of 09 and the landmark models of 07).
Python only; a full run takes minutes.

## Objective

Describe blood pressure and vasopressor exposure in the first 72 h after hospital arrival (time zero
= ED arrival) after likely out-of-hospital cardiac arrest (OHCA), and how they relate to in-hospital
death:

1. cohort characteristics by survival to discharge (Table 1);
2. outcome status from time zero (died in hospital, discharged alive or still in hospital at 24 h, 72 h and
   days 7, 14 and 30), and survival by hypotension burden in 0–72 h;
3. hourly MAP and norepinephrine-equivalent dose (NEE), survivors vs non-survivors;
4. **landmark Cox models** at 24 h and 72 h: hazard of in-hospital death by day 30 for hypotension
   burden, mean MAP, mean NEE and any vasopressor over 0 h to the landmark (exploratory associations);
5. characteristics of patients who died vs survived, and across discharge dispositions (died, home,
   facility or other, hospice): GCS, SOFA on arrival and 24 h later, lab values, MAP and NEE, with
   the missingness of every value (08);
6. the **hemodynamic course** (09): burden and NEE in hours 0–24, 24–48 and 48–72, for all patients
   until discharge or death (died before 72 h, died 72 h to day 30, alive) and for patients alive at
   72 h by subsequent death; early-to-late patterns; **two-window Cox models** with the early
   (0–24 h) and later (24–72 h) exposure in one model (Figure 1, the main inferential result, with a
   prior-hypertension subgroup), cumulative incidence of death by pattern (Figure 2), the mean
   hypotension burden per block and the share of patients receiving a vasopressor at 24, 48 and 72 h
   by subsequent death (Figure 3), and the landmark Cox models of 07 adjusted for illness severity
   (Figure 4).

## Cohort

One row per patient. The step numbers are those of `utils/cohort.py` and 01b (step 1 counts every
encounter):

- step 0: hospitalizations that share `hospitalization_joined_id` (e.g. an ED encounter and the
  inpatient stay that follows) are one **encounter**;
- step 2: likely OHCA: a cardiac-arrest code (ICD-10-CM I46.2, I46.8, I46.9, I49.01; ICD-9-CM 427.5,
  427.41; any position) and an ED visit, both anywhere in the encounter. `arrest_poa_rule` sets which
  arrest codes count: `"present_on_admission"` (the study setting) counts only arrest codes flagged
  present on admission (`poa_present` 1 / Y; a missing flag does not count), so arrests after the
  inpatient admission are not counted as OHCA; `"any"` counts any arrest code (sensitivity analysis
  only). 01a states the rule as run; the coordinating center pools only sites with the same rule. 01g
  and 08d show the flag: with the study setting every arrest code in them is flagged present, so 08d's
  "not present" column is 0 (the comparison needs `"any"`);
- step 3: age at admission 18 or older;
- step 4: at least one ICU stay;
- step 4b: first ICU admission 0 to `max_ed_to_icu_h` (24) h after ED arrival as defined for time
  zero (below), so every patient is in the ICU by the 24 h landmark. An encounter whose first ICU
  admission is before ED arrival, or that lacks either time, is excluded here;
- step 5: the patient's **first** qualifying encounter (by first ICU admission);
- step 6: sex recorded and a known outcome (a discharge category that is missing, `Missing` or
  `Still Admitted` is excluded).

**Time zero is ED arrival** (`time_zero_rule` `ed_or_first_vital`): the earlier of the first ADT
`in_dttm` with `location_category` = `ed` and the first physiologic vital sign (heart rate, SBP, DBP,
MAP, SpO2, respiratory rate, temperature) charted at most `time_zero_vital_lookback_min` (60) min
before it. Registration often lags arrival; vital signs charted earlier than that do not move time
zero. Every window (hours 0–72, the day-1 and day-2 severity windows, the landmarks, survival time) is
counted from it. Vasopressors are often started in the ED, so the 0–24 h window includes the ED hours.
01d reports the source of each time zero and the hours from ED arrival to ICU admission (median
[IQR], mean (SD)); 06d / 06e shade when patients reached the ICU; 08a adds "vasopressor running
before ICU admission" (NEE > 0 in hour 0, or a positive rate charted between time zero and ICU
admission), "MAP value before ICU admission" (a MAP reading timed before ICU admission) and the hour of
the first vasopressor. `time_zero_rule` also accepts `"adt_ed"` (the ADT ED time only) and
`"icu_admission"` (time zero = first ICU admission, with `"max_ed_to_icu_h": null`). Neither is the
study definition, and the coordinating center pools only sites with the same time zero.

The outcome is in-hospital death (`discharge_category` = `Expired`). Hospice and every other
discharge alive count as survivors (09e also counts hospice as death, as a sensitivity analysis).

## Required CLIF tables

| Table | Columns used |
|---|---|
| `patient` | patient_id, sex_category, race_category, ethnicity_category |
| `hospitalization` | patient_id, hospitalization_id, admission_dttm, discharge_dttm, age_at_admission, discharge_category; optional hospitalization_joined_id |
| `adt` | hospitalization_id, in_dttm, location_category (`ed`, `icu`) |
| `hospital_diagnosis` | hospitalization_id, diagnosis_code, diagnosis_code_format, poa_present |
| `vitals` | hospitalization_id, recorded_dttm, vital_category (`map`, `sbp`, `dbp`, `weight_kg`; for time zero also `heart_rate`, `spo2`, `respiratory_rate`, `temp_c`), vital_value; optional vital_name, meas_site_name |
| `medication_admin_continuous` | hospitalization_id, admin_dttm, med_category, med_dose, med_dose_unit, mar_action_category; optional mar_action_group |

Optional tables (notebook 08; without them the study runs and those values are missing, see 08b):

| Table | Columns used |
|---|---|
| `labs` | hospitalization_id, lab_result_dttm, lab_category, lab_value_numeric; optional lab_collect_dttm (preferred when filled), reference_unit (08c) |
| `patient_assessments` | hospitalization_id, recorded_dttm, assessment_category (`gcs_total`, `gcs_motor`), numerical_value |
| `respiratory_support` | hospitalization_id, recorded_dttm, device_category, fio2_set |
| `code_status` | patient_id, start_dttm, code_status_category (keyed by patient, not by stay; 08a limitation-of-care rows) |

Notebook 08 also reads `vitals` `temp_c`, `medication_admin_continuous` `dobutamine` / `milrinone` and
`hospitalization` admission_type_category (when missing, the 08a transfer row is empty).

First lactate and day-1 SOFA are adjustment variables of the 09 models: a site without `labs` cannot
fit the main 09 models (the base-adjustment models still run).

Notebook 00 checks every table, column, timestamp type and category value before anything else runs.
Letter case does not matter: category values such as `imv`, `female`, `expired` or `icd10cm` are read as
the CLIF 2.1 spelling (`IMV`, `Female`, `Expired`, `ICD10CM`), and column names are matched in any case
(`utils/clif_io.py`; 00c shows what each value is read as).

## Quick start for a site

You need [uv](https://docs.astral.sh/uv/); it installs the pinned Python 3.12 and packages
(`uv.lock`). The code blocks below hold commands only, so they can be pasted as they are into the
macOS / Linux terminal (zsh or bash) or Windows PowerShell. Paste one block at a time. (In zsh, the
macOS default, a `#` typed at the prompt does not start a comment.)

**0. Open a terminal in the kit folder.** Use your own path. Write `$HOME`, not `~`: a `~` inside
quotes is not expanded. The same line works in zsh, bash and PowerShell:

```bash
cd "$HOME/Desktop/CLIF_OHCA_MAP_Variation"
```

**1. Install and test** (a few seconds, no data needed):

```bash
uv sync
uv run pytest
```

**2. Settings, the first time only.** `-n` keeps an existing `config.json`, so pasting this again
cannot overwrite your edits:

```bash
cp -n config/config_template.json config/config.json
```

Windows PowerShell instead:

```powershell
if (-not (Test-Path config/config.json)) { Copy-Item config/config_template.json config/config.json }
```

Then edit `site_name`, `data_directory` and `timezone` in `config/config.json` (every setting is
explained in the file). If your site does not allow that a count under 11 can be worked out by
putting several shared tables side by side, also set `"protect_across_tables": true` ("Privacy and
small cells"). Use a code editor such as VS Code or Notepad, not TextEdit or Word, which can replace
straight quotes with curly ones and break the file.

**3. Run everything in order, then the disclosure audit** (a few minutes):

```bash
uv run python run_all.py
```

The last line must read "Disclosure audit clean".

Shared files land in `output/final_no_phi/` (one subfolder per part). Patient-level working files
land in `output/intermediate_phi/` and must stay on the site's secure machine: they are PHI at rest, so keep
them where your IRB / data use agreement allows and delete them when the study no longer needs them. A full
run moves files of another site prefix out of `output/final_no_phi/` to `output/previous_runs/` (never
shared). To open a notebook
with its tables and figures, e.g. Table 1: `uv run marimo edit code/04_table1.py` (other notebooks:
the file names in `code/`). Opening a notebook normally runs it again and rewrites its shared files without
the final audit, so run `uv run python run_all.py` again before sharing.

## What runs, in order

| Notebook | What it does | Shared outputs (`{SITE}_<code>_…`) |
|---|---|---|
| `00_data_checks` | tables, columns, timestamps, mCIDE values, date span | 00a–00d |
| `01_cohort` | linked encounters, cohort and CONSORT, time zero | 01a definitions, 01b funnel, 01c CONSORT figure, 01d time zero and ED-to-ICU hours, 01e / 01f / 01g audit of steps 2 and 4b (ICU timing, admission type, follow-up) |
| `02_comorbidities` | Charlson score (Quan 2005) and six comorbidity flags, present on admission <!-- citation year, not a count --> | (intermediate only) |
| `03_map_nee` | hourly MAP and NEE, hours 0–71 after time zero | 03a extraction counts |
| `04_table1` | Table 1 by survival to discharge | 04a table, 04b figure |
| `05_survival` | survival exclusions, outcome status over time (to day 30), analysis-subset flow | 05a, 05b, 05f tables |
| `06_hourly_summaries` | hourly MAP / NEE by survival, discharge disposition | 06a–06c tables; 06d–06f figures |
| `07_cox_landmark` | landmark Cox models (24 h, 72 h); survival by hypotension burden (72 h landmark patients) | 07a exclusions, 07b hazard ratios, 07c forest plot, 07d burden table |
| `08_severity_characteristics` | labs, GCS, ventilation and SOFA (clifpy) on day 1 and day 2; characteristics by outcome and disposition; missingness; the arrival rows by the arrest code's present-on-admission flag | 08a characteristics, 08b missingness, 08c lab units, 08d by present-on-admission flag |
| `09_hemodynamic_course` | patients alive at 72 h: course by block, early-to-late patterns, two-window Cox models with sensitivity analyses and a prior-hypertension subgroup, cumulative incidence; all patients: course by block; burden and vasopressor use by outcome; the landmark models of 07 adjusted for illness severity | 09a course table, 09c patterns table, 09e / 09f Figure 1, 09g / 09h Figure 2, 09i sensitivity forest, 09j course table for all patients, 09l / 09m Figure 3, 09n / 09o Figure 4 |
| `D1_data_quality_checks` | how the MAP / NEE rules behave on this site's data | D1a–D1f |
| `D2_disclosure_audit` | re-reads every shared CSV and SVG for counts of 1–10 | (prints only) |

`docs/OUTPUT_GUIDE.md` describes every shared file, and a copy goes into the shared folder. The
outputs of 08 and 09 go to the same part folder as 00–07 (`00-07_main_study/`).

## Key definitions

- **Encounter.** Hospitalizations sharing `hospitalization_joined_id` count as one: their ADT,
  vitals, doses and diagnoses are read together. Age and admission time come from the first
  hospitalization, discharge time and category from the last (at equal admission times, the one with
  a discharge time). One encounter per patient, the first qualifying one: the survival estimates and
  Cox models assume independent patients.
- **Hour bins.** Hour *h* = [h, h + 1) h after time zero, h = 0–71.
- **MAP.** Hourly mean of measured MAP. Records whose `vital_name` matches `map_exclude_name_regex`
  are dropped (e.g. ventilator mean airway pressure charted as `map`). Where an hour has no
  measured MAP, it is derived as (SBP + 2 × DBP) / 3 from readings charted at the same time and site.
  Values must lie in 20–180 mmHg.
- **NEE** (Goradia 2021), in mcg/kg/min, at the start of each hour: the rate running at that moment,
  not a mean or median over the hour:
  - formula: norepinephrine + epinephrine + phenylephrine / 10 + dopamine / 100 + vasopressin (units/min) × 2.5;
  - the last charted rate of each drug is carried forward until the next record, with no time limit
    (`nee_max_carry_forward_h`: `null`); D1f shows how long rates are carried forward at the site, and
    09e repeats the vasopressor model with a 12 h limit;
  - 'stop' and not-administered records (any `mar_action_group` other than 'administered', 'other'
    included) count as 0, whatever their unit; `mar_action_category` and `mar_action_group` are compared
    in lower case. Notebook 03 warns when more than 10% of a drug's records have the group 'other' (D1d);
  - several records of one drug at the same `admin_dttm` (e.g. a 'stop' and a new rate): the highest
    rate is kept (D1e counts them);
  - hours after discharge are missing;
  - **dose units:** spellings are cleaned with clifpy's rules (e.g. 'ug/kg/min', 'u/hr'), then
    converted to mcg/kg/min (catecholamines) or units/min (vasopressin). mg, ng, milliunits and
    per-hour rates are converted too. A catecholamine charted without /kg (e.g. mcg/min) is divided
    by the patient's weight. The weight is the latest vitals `weight_kg` (30–300 kg) at or before
    the dose, else the encounter's first, as clifpy does. Other units (e.g. mL/hr), doses without a
    weight, negative doses, doses above the drug's plausibility cap and records without a time are
    dropped and counted (03a).
- **Comorbidities.** Charlson score and flags from diagnosis codes **present on admission**
  (`poa_present = 1`) only. Codes are compared without spaces or dots; codes in formats other than
  ICD-10-CM / ICD-9-CM are left out.
- **Hypotension burden.** % of the hours from 0 to *L* with hourly MAP < 65 mmHg (L = 72 for 07d). Hours
  without MAP count as not hypotensive.
- **Survival time.** Time zero to discharge or death. Invalid times (missing, negative, or over
  365 days) are dropped and counted (05a).
- **Outcome status (05b).** At 24 h, 72 h and days 7, 14 and 30: % died in hospital, discharged
  alive and still in hospital, with Wilson 95% CIs. Nobody is censored before day 30: patients
  discharged alive stay in the denominator (a Kaplan-Meier curve censored at discharge would overstate
  in-hospital mortality).
- **Landmark Cox models.**
  - Patients: alive and in hospital at *L* (24 h or 72 h).
  - Outcome: death from *L* to day 30. Patients discharged alive are event-free to day 30.
  - One exposure per model, measured over 0 to *L* h.
  - Adjusted for age (per 10 y), male sex, Charlson score and % of hours with measured MAP. The MAP
    exposures are also adjusted for any vasopressor in 0 to *L* h.
  - A model is fitted only with ≥ 10 deaths per model term. A model that does not converge, is
    separated, or whose exposure is the same for every patient is reported as "not fitted", with the
    reason.
- **Severity (08).** Day 1 ("on arrival") = from `severity_lookback_h` (1) h before time zero (ED
  arrival) to 24 h after it; day 2 ("24 h after") = 24–48 h. Labs: the first value on day 1 (and
  the highest lactate; several values at that same first time are averaged), and for lactate and pH also the first value of day 2 ("24 h after"; missing
  for patients who died or left before 24 h, see 08b), within clifpy's plausible ranges, units not
  converted (08c). GCS: first total and motor score on day 1 (averaged the same way). SOFA (SOFA-97) from the worst value of
  each input in the window, scored by clifpy (`compute_sofa`); the cardiovascular component uses the
  MAP of notebook 03 (measured or derived from SBP / DBP). A missing component counts as 0 in the
  total, as in clifpy, and the total is missing only when all six are. The **non-cardiovascular SOFA**
  (the other five components; missing when all five are) is the severity covariate of 09, because the
  cardiovascular component is defined by MAP and vasopressors, the exposures.
- **Other rows of 08a.** Year of ED arrival in site time (before 2020, 2020–2021, 2022 or later);
  transfer from another hospital (admission type 'osh' of the encounter's first hospitalization);
  comatose (first GCS motor below 6 on day 1); an inotrope (dobutamine or milrinone) in hours 0–72;
  temperature (`temp_c` readings of 30–44 °C: lowest in hours 0–24, highest in hours 0–72, fever = a
  reading above 37.7 °C); limitation-of-care orders (DNR, DNI or AND) by 72 h and during the stay, from
  the optional `code_status` table. In a yes / no row a patient with no record counts as "no"; a row
  whose source the site lacks is left empty.
- **Table 1 (04a).** A missing race or ethnicity is its own level, "Missing", so each block adds up to N.
- **Hypotension burden in 08 and 09.** % of the **observed** hours (hours with a MAP value) with MAP
  < 65 mmHg. 07b / 07d use the definition above (hours without MAP count as not hypotensive), so
  the two can differ; 09e adjusts the hypotension model for MAP coverage (% of the 72 h with a MAP value).
- **Two-window Cox models (09e).**
  - Patients: alive and in hospital at 72 h (the hypotension model: with MAP values in both windows).
  - Outcome: death from 72 h to day 30; discharged alive = event-free to day 30.
  - Exposures: hours 0–24 and 24–72 in one model, per 10 percentage points of burden or per 0.1
    mcg/kg/min of mean NEE.
  - Adjusted for age (per 10 y), male sex, Charlson score, day-1 non-cardiovascular SOFA and first
    lactate (complete cases); the hypotension model also for MAP coverage. ≥ 10 deaths per term.
  - Sensitivity analyses: base adjustment (age, sex, Charlson), MAP < 75 and < 85 mmHg, hospice
    discharge counted as death, vasopressor rates carried forward at most 12 h, day-2
    non-cardiovascular SOFA added. Main models also report a proportional-hazards test (Schoenfeld
    residuals) and a non-linearity test (restricted cubic spline, 3 knots) per exposure.
  - Subgroups: prior hypertension yes / no (present-on-admission codes, notebook 02), each fitted
    with the main adjustment; the Note gives the likelihood-ratio interaction p (both windows ×
    prior hypertension, in the whole landmark cohort). Both subgroups are reported only when each has
    11 or more patients and the interaction model converges.
- **All-patients course (09j).** Every patient with a valid survival time, by outcome: died
  before 72 h, died 72 h to day 30, alive (discharged alive, or still in hospital at day 30). Burden
  and mean NEE per block count only the hours the patient was in hospital. Descriptive only:
  patients who die early contribute only their early blocks, so the groups are not compared by a model.
- **Burden and vasopressor use by outcome (09l / 09m).** The 72 h cohort by subsequent
  death, as 09a. A: per block, the mean over patients of each patient's burden (% of observed hours with
  MAP < 65 mmHg; each patient weighs the same, zero burden included; a patient without a MAP value in a
  block is left out of that block), with a 95% CI from a patient bootstrap (patients resampled within
  their group with their three blocks together; fixed seed), shown from 11 or more patients with a value
  (their number is not shown). B: the % of all patients in the group with a
  vasopressor running (reconstructed NEE > 0) at exactly 24, 48 and 72 h, with a Wilson 95% CI. The NEE of
  hour h is the rate at h hours after time zero; 72 h lies past the stored hours 0–71, so notebook 09 runs
  the same reconstruction one hour further (it must reproduce the stored hours exactly). A stay that ends
  at a checkpoint counts as not receiving. Descriptive (unadjusted).
- **Severity-adjusted landmark models (09n / 09o).** The models of 07b (24 h and 72 h,
  one exposure each) with non-cardiovascular SOFA and the first lactate on day 1 added (the severity
  covariates of the 09e main models). Complete cases, so a model can have fewer patients and deaths than
  in 07b; the forest plot shows them as "n of N", N = the same model in 07b. Exploratory associations.
- **Patterns (09c, 09g).** Burden "higher" = MAP < 65 mmHg in more than
  `burden_pattern_threshold_pct` (10%) of the hours with a MAP value (e.g. more than 2 of 20 observed
  hours), in hours 0–24 and in 24–72: remained lower, became higher, became lower, remained higher.
  A descriptive cut-off, the same at every site; the models use the continuous exposures.

Each rule is documented next to its code in `utils/hemodynamics.py`, `utils/survival.py`,
`utils/cohort.py` and `utils/charlson.py` (numbers such as #12 in the comments label the rules).

## Study settings

The study settings are the same at every site. Apart from the site settings in `config/config.json`
(`site_name`, `data_directory`, `timezone`, `protect_across_tables` when your site's rules on small
counts call for it, and `map_exclude_name_regex` or `allow_mixed_timestamp_storage` when D1a or 00b
do), keep the template's values unless the coordinating center asks otherwise. "—" in the Config key
column = fixed in the code.

| Setting | Value | Config key | Where to look |
|---|---|---|---|
| Time zero | ED arrival: ADT ED time, or the first vital sign up to 60 min before it | `time_zero_rule`, `time_zero_vital_lookback_min` | 01d |
| ICU admission required within | 24 h of ED arrival, i.e. of time zero | `max_ed_to_icu_h` | 01b, 01e |
| Arrest codes at cohort step 2 | only arrest codes flagged present on admission; `"any"` = any arrest code (sensitivity analysis only) | `arrest_poa_rule` | 01a, 01b, 08d |
| Unit of analysis | one encounter per patient (the first qualifying one); linked hospitalizations count as one | — | 01b |
| Unknown outcome (`discharge_category` missing, 'Missing', 'Still Admitted') | excluded | — | 01b |
| Hospice | survivor in the main analyses; death in a 09e sensitivity analysis | — | 06c, 09e |
| Comorbidities | present-on-admission codes only | — | — |
| Doses charted without weight (e.g. mcg/min) | converted with the patient's weight | — | 03a, D1c |
| `mar_action_group` other than 'administered' ('other' included) | rate 0 | — | D1d |
| Vasopressor rate carry-forward | until the next record, no time limit | `nee_max_carry_forward_h` | D1f |
| Several records of one drug at the same time | the highest rate | — | D1e |
| Outcome-status time points | 24 h, 72 h, days 7, 14 and 30 | — | 05b |
| Day-1 severity window | 1 h before to 24 h after time zero | `severity_lookback_h` | 08a, 08b |
| Severity covariate | day-1 non-cardiovascular SOFA (the cardiovascular component is the exposure) | — | 09e, 09n |
| Adjustment of the 09 main models | age, sex, Charlson, day-1 non-cardiovascular SOFA, first lactate (+ MAP coverage for the hypotension model); complete cases | — | 09e |
| Outcome groups of 09 and the all-patients view | death by day 30; alive = discharged alive or still in hospital at day 30 | — | 09a, 09j |
| Labs | first value on day 1 (lactate: also the highest) | — | 08a |
| Disposition groups | died / home / facility or other / hospice | — | 08a, 06c |
| Pattern cut-off for "higher" burden | 10% of observed hours | `burden_pattern_threshold_pct` | 09c, 09g |
| Sensitivity thresholds | MAP < 75 and < 85 mmHg | `sensitivity_thresholds_mmhg` | 09e |
| Carry-forward limit (sensitivity analysis) | 12 h | `sensitivity_carry_forward_h` | 09e |
| Subgroup | prior hypertension yes / no, with an interaction p | — | 09e |
| Small-cell protection | each shared table by itself; `true` = all shared tables together | `protect_across_tables` | "Privacy and small cells" |

## Privacy and small cells

- Every shared count is 0 or ≥ 11. A count of 1–10 shows as "—", and so does a statistic computed
  from fewer than 11 patients.
- **Complementary suppression, one table at a time** (`utils/disclosure.py`,
  `utils/disclosure_specs.py`). Before a notebook writes a table, it plays a reader of that table
  (e.g. the cohort size minus the other rows of 05a) and hides the fewest extra cells so that no
  count of 1–10 can be worked out from it. Two groups count as one table, because one shows the
  totals of the other: 00a–00d, and 08a with 08b.
- **What this does not prevent.** A count of 1–10 that is hidden in one table can often be worked
  out by putting several shared tables side by side (e.g. the patients of 05b minus those kept and
  those who died before 72 h in 07a = those discharged alive before 72 h). Kits from before
  2026-12-28 prevented that too, but hid more cells (at invented test sites two to three times as
  many in 05b, 07a and 07b) and could stop a run with `Cannot protect`.
- **The stricter rule.** If your site's rules do not allow that, set `"protect_across_tables": true`
  in `config/config.json` and run `run_all.py` from the start. Each notebook then combines its
  tables with the earlier notebooks' shared tables (e.g. the cohort size in 01b minus the other rows
  of 05a), also through a hidden total two tables share (01b's first-encounter count minus 05a's
  valid survival time, with the cohort size hidden in both), and the audit reads all tables
  together. More cells are hidden, and notebook 09 can take much longer. A notebook is told
  beforehand what a later one will show where that matters: 05 the 72 h counts of 07b, and 07 the
  zeros of 08b's missing-MAP rows (a zero is always shown).
- **Linked tables** (the stricter rule). The patients kept at each landmark are one set of counts
  split by MAP hour (at 72 h also MAP values in both windows), outcome and severity values, so 07b,
  09e and 09n are linked cell by cell, also across the 24 h and 72 h landmarks; 08a and 08b are
  linked to them. Only relations the code makes true are used: day-2 values of patients who left
  before 24 h and MAP recorded after discharge are not tied to them, so they cannot stop the audit
  at a site.
- **One mark.** Every hidden cell shows the same mark, so a reader cannot tell which hidden cells are
  small. A P value, % or CI that goes with a hidden cell reads "—" too, whatever the reason it is hidden;
  an empty cell means only that the value does not apply (e.g. no patient in a group). D2 flags an empty
  cell where a hidden cell's P, % or CI goes. A hidden count is never 0 (zeros are shown,
  and protection hides only counts above 0), with two exceptions the engine knows: a survivor or
  non-survivor count of Table 1, and any count of its yes / no rows (04a hides its counts under 11 with
  zeros included, then whole rows, and both outcome columns when there are fewer than 11 survivors or
  deaths), and a % hidden with its denominator, whatever its count. Their "—" may stand for 0. The
  Overall count of a race or ethnicity level and the N and mortality rows of Table 1 are never 0: a
  level is listed only when a patient has it, and Table 1 is built only with a survivor and a death.
- **Medians.** A median is shown only from 11 or more patients with a value, so a shown median says its
  count is ≥ 11, and a hidden one that it is under 11. The engine works out the range of every nearby
  count from that (08a with 08b; with the stricter rule also 09a / 09j / 09l with 07a / 07b) and hides a
  median or a count when a range leaves a single value of 1–10.
- **Percentages and CIs.** A % or a Wilson CI of a hidden count is hidden with it (07d bins, 09g
  curves: without censoring, a few days of % and CI give the number of patients back). D2 reports any
  such cell still shown.
- **Range check.** After the quick checks, the engine works out, over the whole table at once (all
  tables with the stricter rule), the lowest and highest value of every count a reader cannot see
  that fits everything shown (every sum, counts are never negative, a hidden count is never 0, the
  medians, and the ranges a rounded % gives). A count whose lowest and highest value are the same
  number of 1–10 can be calculated, and is hidden against. Knowing only that a group has 1–10
  patients is what a "—" says anyway, and is not flagged: that cannot be avoided whenever a column
  of 11–20 patients is split into two hidden cells. When the shown numbers do not fit together, the
  check cannot run and D2 fails.
- **Record counts too.** Rows per table and per category (00a–00d), the record steps of 03a and the
  D1 record tables are protected like patient counts, and with the stricter rule linked to each
  other (03a's vasopressor records = D1c's rows = D1d's rows; per drug, D1c's rate-0 rows = D1d's
  rate-0 rows). 00c and D1a list their rows alphabetically, not by count: the place of a hidden row
  would tell its size.
- **No exceptions for counts.** The hourly tables show no patient counts, and 05b is an outcome-status
  table, not a Kaplan-Meier table, so no numbers at risk are shared. Still out of scope: what a
  statistical model could narrow down (e.g. a rank-test P value of a continuous row) or the value of a
  median rather than the number of patients behind it: the engine checks sums and ranges.
- **Figures** are drawn from the protected tables (SVG + PNG), so they show only shared numbers; D2
  reads the text of every SVG. 09o shows counts of two tables side by side (09n's "of" 07b's), so for
  the figure the two are always protected together, and it can hide a number that 09n shows.
- Every table is checked again when it is written, and a table with an ID column is refused.
  `D2_disclosure_audit.py` re-reads every shared CSV and the text of every SVG figure, in every part
  folder at any depth, and fails on any other file outside the part folders (only
  `README_outputs.md` belongs there). It must print "no shown or derivable counts of 1-10" for every
  part, followed by how the tables were checked: "(each table by itself)" or, with the stricter rule,
  "(all tables together)". It reads the setting from the run manifest; a folder written by an older kit
  is checked all together, as it was protected.

## Before you share

1. `run_all.py` ended with "Disclosure audit clean".
2. Open the styled tables (`output/final_no_phi/<part>/{SITE}_tables.html`) and the figures, and check
   the numbers are plausible (cohort size, mortality, % with any vasopressor, hours from ED arrival to
   ICU admission in 01d).
3. Read every "Check before sharing" note the run printed (01, 02, 03, 08) and tell the coordinating
   center about each one.
4. Send the whole `output/final_no_phi/` folder, and nothing else: no `output/intermediate_phi/`,
   no `config/config.json`, no `__marimo__/` folder. Zip the folder's contents (its part subfolders
   and `README_outputs.md`) and leave out the macOS `.DS_Store` files. From the kit folder, macOS /
   Linux:

   ```bash
   rm -f final_no_phi_send.zip
   (cd output/final_no_phi && zip -r ../../final_no_phi_send.zip . -x "*.DS_Store" "._*" "__MACOSX/*")
   ```

   Windows PowerShell:

   ```powershell
   Compress-Archive -Path output/final_no_phi/* -DestinationPath final_no_phi_send.zip -Force
   ```

   Either writes a new `final_no_phi_send.zip` in the kit folder. Delete an older zip first, as above:
   `zip` adds to an existing archive, so an older run's files would stay in it.

## Coordinating center (lead site only)

`coordinating_center/README.md`: audit each site folder, then run `coordinating_center/pool_sites.py`.
Once two or more sites have sent their folders, it draws the site-specific forest of the later-window
(hours 24–72) hazard ratios of 09e, followed by the pooled estimate. It stops when the sites ran
different time-zero rules or different arrest-code rules.

## Developer checks

Tests and the notebook check (macOS / Linux shell; the file pattern is expanded by the shell):

```bash
uv run pytest
uv run marimo check code/[0-9]*.py code/D1_*.py coordinating_center/pool_sites.py
```

The synthetic run uses a copy of the template with `"cohort_mode": "synthetic_standin"` and the CLIF
synthetic data folder, selected with `VASO_CONFIG_PATH` (see `BUDDY_CODER_GUIDE.md`). To zip the kit
(code only, with content checks) into `../CLIF_Vasopressor_Final.zip` (top folder `CLIF_Vasopressor_Final/`):

```bash
uv run python make_share_bundle.py
```

## Troubleshooting

| Message | Fix |
|---|---|
| `config/config.json not found` | copy the template (Quick start, step 2) |
| uv: `VIRTUAL_ENV=… does not match the project environment` | harmless: uv uses the kit's own `.venv`. Run `deactivate` first to silence it; do not add `--active` |
| `cd: no such file or directory` with a `~` in the path | write `$HOME` instead of `~` inside quotes (Quick start, step 0) |
| `Required CLIF tables/columns missing` | `data_directory` must be the folder that directly holds `clif_<table>.parquet` |
| `site_name must be letters (any case) and digits only` | letters and digits only, no spaces, underscores or other symbols: e.g. `SITEA`, `SiteA`, `hosp2` |
| `<file>.parquet not found ... run that notebook first` | run the notebooks in order (`run_all.py`) |
| `Refusing to write ...: a count of 1-10 is shown` | a bug: report the table name only (do not edit the table by hand) |
| `Refusing to write ...: identifier column(s)` | a bug: report the table name only |
| `Cannot protect ...` | a kit from before 2026-12-28 (e.g. in notebook 08 with `05b_outcome_status`): update the kit, then run `run_all.py` from the start (earlier notebooks have to be run again too). With a newer kit: re-run every notebook in order; if it persists, report the table name only |
| `protect_across_tables must be true or false` | write `true` or `false` in `config.json` without quotes |
| D2: `different protect_across_tables settings` | the setting was changed after some notebooks had run: run `run_all.py` from the start |
| `Data check failed ... occurs only in another letter case` | the value could not be read as the CLIF 2.1 spelling (letter case and spaces alone are handled automatically): fix the mCIDE mapping (e.g. `icu`, `Expired`) |
| `Data check failed ... timestamp columns are stored differently` | fix the ETL, or see `allow_mixed_timestamp_storage` in the template (the tables of notebook 08 count too) |
| `The analytic cohort has fewer than 11 patients` (notebook 01) | 01a–01g are written: read 01b to see where the encounters were lost (step 2: arrest codes and their present-on-admission flag), check `cohort_mode`, `arrest_poa_rule` and the diagnosis mapping, and tell the coordinating center before sending anything (D2 does not pass an incomplete run) |
| `repeated hospitalization_id` / `repeated patient_id` | one row per ID is expected in CLIF 2.1; fix the ETL |
| `hospitalization_joined_id links hospitalizations of different patients` | fix the ETL |
| 01: fewer than half ... have an ED row | ED visits may be separate hospitalizations without `hospitalization_joined_id`: tell the coordinating center |
| 02: only …% of the codes have poa_present | comorbidities will be undercounted: tell the coordinating center |
| D2: `not written by the latest run` | an old file in the shared folder: re-run `run_all.py` (a full run clears it) |
| D2: `file(s) outside the part folders` | something was copied into `output/final_no_phi/` by hand: remove it (a re-run does not) |
| D2: `Note: ... operating-system file(s)` | `.DS_Store` / `Thumbs.db` (no study data): delete them, or zip with the command in "Before you share" |
| 03: "more than 10% of the dose records ... cannot use, or need a weight" | check D1c and 03a; tell the coordinating center |
| 03: "more than 10% of the records ... have mar_action_group 'other'" | check D1d: if these are running infusions, the MAR mapping should say 'administered'; tell the coordinating center |
| D1a: a `vital_name` that is not blood pressure is not excluded | add it to `map_exclude_name_regex` and tell the coordinating center |
| `max_ed_to_icu_h must be set when time zero is ED arrival` / `landmark_hours must not be earlier than max_ed_to_icu_h` | keep `max_ed_to_icu_h` at 24 (or `null` only with `"time_zero_rule": "icu_admission"`) |
| 01b: many encounters excluded at "ICU admission within 24 h of ED arrival" | check that ADT ED rows have their real times; tell the coordinating center |
| 08: "the day-1 window starts 6 h before ED arrival" | `config.json` holds `"severity_lookback_h": 6`: set it to 1 (the study setting) or delete the line, and re-run |
| 08: "fewer than half of the patients have a MAP value before ICU admission" | the site's ED vital signs (or ED infusions) may be missing from CLIF: tell the coordinating center |
| 08: "Check before sharing: ... table not found" / "units" | the optional table or column is missing, or a lab is charted in another unit: tell the coordinating center (08b / 08c show the effect) |
| 09e: "not fitted: needs >= ... deaths" | too few deaths for the model's terms at this site; expected at small sites, nothing to fix |
