# Buddy test report

Fill this in after an independent run of the kit (see `BUDDY_CODER_GUIDE.md`). Record aggregate
observations only: no patient-level values, IDs or dates in this file.

## Tester

| | |
|---|---|
| Testing site | |
| Tester (name, role) | |
| Date of test | |
| Kit version (folder date) | |
| CLIF version of the site data | |
| OS / Python / uv version | |
| Data used | ☐ CLIF synthetic data set  ☐ site CLIF data |

## Environment

- [ ] `uv sync` succeeded without edits
- [ ] `uv run pytest`: ___ passed, ___ failed
- [ ] `uv run marimo check code/[0-9]*.py code/D1_*.py coordinating_center/pool_sites.py`: clean

## Run

| Notebook | Ran without error | Run time | Notes |
|---|---|---|---|
| 00_data_checks | | | |
| 01_cohort | | | |
| 02_comorbidities | | | |
| 03_map_nee | | | |
| 04_table1 | | | |
| 05_survival | | | |
| 06_hourly_summaries | | | |
| 07_cox_landmark | | | |
| 08_severity_characteristics | | | |
| 09_hemodynamic_course | | | |
| D1_data_quality_checks | | | |
| D2_disclosure_audit (every part ✔?) | | | |

- [ ] Every "Check before sharing" note the run printed is copied below (01, 02, 03, 08)
- [ ] A second `run_all.py` gives the same CSV files (byte for byte)

## Outputs

- [ ] Both part folders were produced (`00-07_main_study`, `D1_data_quality`), each with a run manifest that
      lists every notebook, and only one site prefix in each folder
- [ ] `README_outputs.md` and the styled `*_tables.html` are present
- [ ] The files the coordinating center pools are present: 07b and 09e (and the inventory files 01b, 01d,
      01e–01g, 04a, 05b, 06a–06c, 07a, 07d, 08a, 08b, 08d, 09a, 09c, 09g, 09j)
- [ ] 01b: step 2 is split by reason (no arrest code; flagged not present on admission; no usable flag; no ED
      visit), and the sum of each step's exclusions matches the step above
- [ ] 05b / 05c: died in hospital, discharged alive and still in hospital add up to the time-zero row at each
      time point (or the hidden cells could make them)
- [ ] The numbers look plausible (cohort size, mortality, % with any vasopressor, MAP range): comments below
- [ ] D1a: every excluded `vital_name` is clearly not blood pressure; no non-BP name was kept

## Findings

| # | File / line | What happened | Severity (blocking / should fix / minor) |
|---|---|---|---|
| 1 | | | |

## Sign-off

☐ Ready to send to sites  ☐ Ready after the fixes above  ☐ Not ready
