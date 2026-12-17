"""Cohort identification (notebook 01): likely out-of-hospital cardiac arrest (OHCA) with an ICU stay.

Definition (the original analysis of 2026-11-05, with the study decisions of 2026-12-10):

  0. hospitalizations that share `hospitalization_joined_id` (e.g. an ED encounter and the inpatient
     stay that follows) are ONE encounter, as in the temperature study. Without that column (or
     where it is empty) each hospitalization is its own encounter;
  1. every encounter;
  2. likely OHCA = a cardiac-arrest diagnosis code (any position; with config arrest_poa_rule
     "present_on_admission" only codes flagged present on admission, as in the temperature study)
     AND an ED visit (an ADT row with location_category = 'ed'), both anywhere in the encounter;
  3. age at admission >= 18 (a missing age is excluded here too);
  4. at least one ICU stay (ADT location_category = 'icu');
  4b. (added 2026-12-11 with time zero = ED arrival, as in the temperature study) the first ICU
     admission 0 to max_ed_to_icu_h (24) hours after ED arrival by the time-zero rule (the first ADT
     in_dttm with location_category 'ed', or an earlier first vital sign: utils.time_zero); skipped when
     max_ed_to_icu_h is None (time zero = ICU admission, v1);
  5. the patient's FIRST qualifying encounter (by first ICU admission), so each patient counts
     once, as in the temperature study;
  6. sex recorded, and a known outcome: encounters whose discharge category is missing, 'Missing'
     or 'Still Admitted' are excluded (the outcome is unknown).

One row per encounter, and so per patient. Survival = the discharge category is not 'Expired';
hospice and every other discharge alive count as survivors.

Encounter fields: age and admission time from the first hospitalization (by admission time);
discharge time and discharge category from the last one (the stay that ends the encounter).

Synthetic stand-in (cohort_mode 'synthetic_standin', development only): the CLIF synthetic data have
no cardiac-arrest codes, so step 2 is replaced by "ED visit + any continuous vasopressor record",
and a fixed random sample of at most STANDIN_MAX encounters is kept so the test run is quick.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CARDIAC_ARREST_ICD10 = ["I469", "I4901", "I462", "I468"]   # I46.9, I49.01 (VF), I46.2, I46.8
CARDIAC_ARREST_ICD9 = ["4275", "42741"]                     # 427.5, 427.41 (VF)
VASOPRESSOR_CATEGORIES = ["norepinephrine", "epinephrine", "phenylephrine", "dopamine", "vasopressin"]
OUTCOME_UNKNOWN = ("missing", "still admitted")              # discharge categories, compared in lower case
STANDIN_MAX, STANDIN_SEED = 3000, 2026


def clean_codes(codes: pd.Series) -> pd.Series:
    """Diagnosis codes compared without dots or spaces, in upper case ('i46.9 ' -> 'I469')."""
    return codes.astype(str).str.replace(r"[.\s]", "", regex=True).str.upper()


# The same clean-up inside DuckDB (notebook 01 filters the diagnosis table with it).
CLEAN_CODE_SQL = "upper(regexp_replace(CAST(diagnosis_code AS VARCHAR), '[.\\s]', '', 'g'))"


def lower_text(values: pd.Series) -> pd.Series:
    """Category text compared after strip + lower case; missing stays missing."""
    return values.astype("string").str.strip().str.lower()


def arrest_rows(diagnoses: pd.DataFrame) -> pd.Series:
    """True for the rows that hold a cardiac-arrest code (codes compared without dots or spaces, upper case)."""
    code = clean_codes(diagnoses["diagnosis_code"])
    fmt = diagnoses["diagnosis_code_format"]
    return ((fmt == "ICD10CM") & code.isin(CARDIAC_ARREST_ICD10)) | ((fmt == "ICD9CM") & code.isin(CARDIAC_ARREST_ICD9))


def arrest_dx_ids(diagnoses: pd.DataFrame) -> set[str]:
    """Encounters with a cardiac-arrest code (codes compared without dots or spaces, upper case).
    diagnoses: encounter_id, diagnosis_code, diagnosis_code_format."""
    return set(diagnoses.loc[arrest_rows(diagnoses), "encounter_id"].astype(str))


def location_ids(adt: pd.DataFrame, category: str) -> set[str]:
    """Encounters with an ADT row in this location_category (adt keyed by encounter_id)."""
    return set(adt.loc[adt["location_category"] == category, "encounter_id"].astype(str))


def check_unique_ids(hospitalization: pd.DataFrame, patient: pd.DataFrame) -> None:
    """One row per hospitalization_id and per patient_id, or stop: a duplicate would count a
    patient twice in Table 1, the survival curve and the Cox models. (Numbers of duplicates are not
    printed; the site can count them locally.)"""
    for name, df, col in (("hospitalization", hospitalization, "hospitalization_id"), ("patient", patient, "patient_id")):
        if df[col].astype(str).duplicated().any():
            raise ValueError(f"CLIF table '{name}' has repeated {col} values: CLIF 2.1 expects one row per "
                             f"{col}. Fix the ETL (or de-duplicate) and re-run.")


def link_encounters(hospitalization: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(encounters, encounter_map). encounter_id = hospitalization_joined_id where the site fills it,
    else the hospitalization_id (the temperature study's rule).

    encounters: encounter_id, patient_id, admission_dttm and age_at_admission (first hospitalization
    by admission time), discharge_dttm and discharge_category (the last one by admission time; at equal
    admission times, the one with the latest discharge time), n_linked_hospitalizations.
    encounter_map: hospitalization_id, encounter_id (one row per hospitalization).
    """
    h = hospitalization.copy()
    h["hospitalization_id"] = h["hospitalization_id"].astype(str)
    h["patient_id"] = h["patient_id"].astype(str)
    joined = (h["hospitalization_joined_id"] if "hospitalization_joined_id" in h.columns
              else pd.Series(pd.NA, index=h.index))
    h["encounter_id"] = joined.astype("string").fillna(h["hospitalization_id"]).astype(str)
    if (h.groupby("encounter_id")["patient_id"].nunique() > 1).any():
        raise ValueError("CLIF table 'hospitalization': hospitalization_joined_id links hospitalizations of "
                         "different patients. Fix the ETL and re-run.")
    # The last hospitalization (discharge time and category) = the one admitted last. Among hospitalizations
    # admitted at the same time (some EHRs stamp the inpatient admission with the ED arrival time), one
    # with a discharge time comes after one without, and the later discharge last (code review 2026-12-12).
    h["_has_discharge"] = h["discharge_dttm"].notna()
    by_adm = h.sort_values(["admission_dttm", "_has_discharge", "discharge_dttm"], kind="stable", na_position="last")
    g = by_adm.groupby("encounter_id", sort=True)
    last = g.tail(1).set_index("encounter_id")
    enc = pd.DataFrame({
        "patient_id": g["patient_id"].first(),
        "admission_dttm": g["admission_dttm"].first(),
        "age_at_admission": g["age_at_admission"].first(),
        "discharge_dttm": last["discharge_dttm"],
        "discharge_category": last["discharge_category"],
        "n_linked_hospitalizations": g.size(),
    }).rename_axis("encounter_id").reset_index()
    return enc, h[["hospitalization_id", "encounter_id"]].reset_index(drop=True)


def ed_share(arrest_ids: set[str], icu_ids: set[str], ed_ids: set[str]) -> float | None:
    """Share of encounters with a cardiac-arrest code AND an ICU stay that also have an ED row.
    A low share suggests ED visits are stored as separate hospitalizations WITHOUT a
    hospitalization_joined_id linking them. None if no such encounter exists."""
    base = arrest_ids & icu_ids
    return len(base & ed_ids) / len(base) if base else None


def first_icu_time(adt: pd.DataFrame) -> pd.Series:
    """First ICU in_dttm per encounter (ICU rows without a time are ignored)."""
    icu = adt[(adt["location_category"] == "icu") & adt["in_dttm"].notna()]
    return icu.groupby(icu["encounter_id"].astype(str))["in_dttm"].min()


def first_ed_time(adt: pd.DataFrame) -> pd.Series:
    """First ED in_dttm per encounter (ED rows without a time are ignored)."""
    ed = adt[(adt["location_category"] == "ed") & adt["in_dttm"].notna()]
    return ed.groupby(ed["encounter_id"].astype(str))["in_dttm"].min()


def icu_within(adt: pd.DataFrame, ids: pd.Series, max_h: float, arrival: pd.Series | None = None) -> pd.Series:
    """Per encounter id (aligned to ids): the first ICU admission is 0 to max_h hours after ED arrival.
    arrival: ED arrival per encounter_id by the time-zero rule (utils.time_zero.arrival_times); default the
    first ADT ED time. False when either time is missing."""
    ids = ids.astype(str)
    start = ids.map(arrival if arrival is not None else first_ed_time(adt))
    h = (pd.to_datetime(ids.map(first_icu_time(adt)), utc=True) - pd.to_datetime(start, utc=True)).dt.total_seconds() / 3600
    return h.between(0, max_h).fillna(False).astype(bool)


def build_cohort(encounters: pd.DataFrame, patient: pd.DataFrame, adt: pd.DataFrame,
                 ohca_ids: set[str], standin_sample: bool = False,
                 max_ed_to_icu_h: float | None = None, arrival: pd.Series | None = None,
                 arrest_poa_rule: str = "any", arrest_ids: set[str] | None = None,
                 poa: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the inclusion steps to linked encounters. Returns (cohort, funnel).

    adt: ADT rows (ED and ICU) keyed by encounter_id. ohca_ids: encounters meeting step 2 (arrest
    code + ED visit, or the synthetic stand-in). funnel: one row per step and one 'excluded:' row
    per exclusion (column 'Encounters', raw counts; notebook 01 formats and protects them).
    arrival: ED arrival per encounter_id by the time-zero rule (step 4b; default the first ADT ED time).
    arrest_poa_rule: the step-2 rule ohca_ids were built with (config arrest_poa_rule); names the step-2 rows only.
    arrest_ids / poa (2026-12-12): every encounter with a cardiac-arrest code and its present-on-admission flag
    (arrest_poa). Given, step 2 has one 'excluded:' row per reason, in this order: no cardiac-arrest code; (rule
    'present_on_admission') arrest code flagged not present on admission; no usable flag; no ED visit. Without
    them, one row for all of step 2.
    """
    pat = patient.copy()
    pat["patient_id"] = pat["patient_id"].astype(str)
    df = encounters.copy()
    df["encounter_id"] = df["encounter_id"].astype(str)
    df["patient_id"] = df["patient_id"].astype(str)
    df = df.merge(pat, on="patient_id", how="left", validate="many_to_one")

    steps = []

    def keep(frame, mask, excluded_label, step_label):
        steps.append({"Step": f"  excluded: {excluded_label}", "Encounters": int((~mask).sum())})
        frame = frame[mask]
        steps.append({"Step": step_label, "Encounters": frame["encounter_id"].nunique()})
        return frame

    steps.append({"Step": "All encounters (linked hospitalizations count once)", "Encounters": df["encounter_id"].nunique()})
    if standin_sample:
        df = keep(df, df["encounter_id"].isin(ohca_ids), "no ED visit or no vasopressor record",
                  "Stand-in (synthetic only): ED visit + any vasopressor record")
        if len(df) > STANDIN_MAX:
            rng = np.random.default_rng(STANDIN_SEED)
            chosen = set(rng.choice(np.sort(df["encounter_id"].unique()), STANDIN_MAX, replace=False))
            df = keep(df, df["encounter_id"].isin(chosen), f"not in the random sample of {STANDIN_MAX:,}",
                      f"Stand-in sample (seed {STANDIN_SEED})")
    elif arrest_ids is None:
        code = "cardiac-arrest code" + (" present on admission" if arrest_poa_rule == "present_on_admission" else "")
        df = keep(df, df["encounter_id"].isin(ohca_ids), f"no {code} or no ED visit", f"Likely OHCA ({code} + ED visit)")
    else:
        code = "cardiac-arrest code" + (" present on admission" if arrest_poa_rule == "present_on_admission" else "")
        has_code = df["encounter_id"].isin({str(x) for x in arrest_ids})
        steps.append({"Step": "  excluded: no cardiac-arrest code", "Encounters": int((~has_code).sum())})
        rest = df[has_code]
        if arrest_poa_rule == "present_on_admission":
            flag = rest["encounter_id"].map(poa if poa is not None else pd.Series(dtype=object)).fillna("missing")
            steps.append({"Step": "  excluded: arrest code flagged not present on admission",
                          "Encounters": int((flag == "no").sum())})
            steps.append({"Step": "  excluded: arrest code with no usable present-on-admission flag (empty or unknown)",
                          "Encounters": int((flag == "missing").sum())})
            rest = rest[(flag == "yes").to_numpy()]
        in_step = rest["encounter_id"].isin(ohca_ids)
        steps.append({"Step": "  excluded: no ED visit", "Encounters": int((~in_step).sum())})
        df = rest[in_step.to_numpy()]
        assert set(df["encounter_id"]) == set(ohca_ids) & set(encounters["encounter_id"].astype(str)), \
            "step 2 rows must match the step-2 encounters"
        steps.append({"Step": f"Likely OHCA ({code} + ED visit)", "Encounters": df["encounter_id"].nunique()})
    df = keep(df, df["age_at_admission"] >= 18, "age under 18 or missing", "Adults (age 18 or older)")
    df = keep(df, df["encounter_id"].isin(location_ids(adt, "icu")), "no ICU stay", "At least one ICU stay")
    icu_step_ids = df["encounter_id"].astype(str).tolist()          # the 01e audit starts from these
    if max_ed_to_icu_h is not None:
        df = keep(df, icu_within(adt, df["encounter_id"], max_ed_to_icu_h, arrival).to_numpy(),
                  f"first ICU admission before the ED arrival time, more than {max_ed_to_icu_h:g} h after it, "
                  "or a time missing", f"ICU admission within {max_ed_to_icu_h:g} h of ED arrival")

    # Each patient's first qualifying encounter, by first ICU admission (admission time if none).
    order = df["encounter_id"].map(first_icu_time(adt)).fillna(df["admission_dttm"])
    first = (df.assign(_t=order).sort_values(["_t", "encounter_id"], kind="stable")
             .groupby("patient_id").head(1)["encounter_id"])
    df = keep(df, df["encounter_id"].isin(set(first)), "not the patient's first qualifying encounter",
              "First qualifying encounter per patient")

    # Sex recorded and a known outcome (two exclusion rows, counted in this order, no overlap).
    no_sex = df["sex_category"].isna()
    unknown = df["discharge_category"].isna() | lower_text(df["discharge_category"]).isin(OUTCOME_UNKNOWN).fillna(False)
    steps.append({"Step": "  excluded: sex missing", "Encounters": int(no_sex.sum())})
    steps.append({"Step": "  excluded: outcome unknown (discharge category missing, 'Missing' or 'Still Admitted')",
                  "Encounters": int((~no_sex & unknown).sum())})
    df = df[~no_sex & ~unknown]
    steps.append({"Step": "FINAL analytic cohort", "Encounters": df["encounter_id"].nunique()})

    cohort = df.copy()
    cohort["survived_to_discharge"] = (lower_text(cohort["discharge_category"]) != "expired").astype(bool)
    funnel = pd.DataFrame(steps)
    funnel.attrs["icu_step_ids"] = icu_step_ids                       # encounters at step 4 (not shared)
    return cohort.reset_index(drop=True), funnel


# ----------------------------------------------------------------------------------------------
# 01e / 01f audit (user request 2026-12-12, after the first real v2 run): why encounters with an ICU
# stay leave at step 4b, and admission types (transfers) at steps 2 and 4b. Descriptive only.
# ----------------------------------------------------------------------------------------------

ADMISSION_TYPES = ("ed", "osh", "facility", "direct", "elective", "other")   # CLIF 2.1 admission_type_category
AUDIT_COLUMNS = {"adt": ["out_dttm", "hospital_id"], "hospitalization": ["admission_type_category"]}
BEFORE_BINS = ((0, 1, "by less than 1 h"), (1, 6, "by 1 to 6 h"), (6, 24, "by 6 to 24 h"),
               (24, np.inf, "by 24 h or more"))


def after_bins(max_h: float) -> list[tuple[float, float, str]]:
    """(lo, hi, text) for first ICU admissions more than max_h h after ED arrival: (lo, hi] up to 48, 72, 168 h and
    later. The text ('more than 24 to 48 h after') names the 01e rows and the 01g columns alike."""
    edges = sorted({e for e in (max_h, 48.0, 72.0, 168.0) if e >= max_h}) + [np.inf]
    return [(lo, hi, f"more than {lo:g} h after" if hi == np.inf else f"more than {lo:g} to {hi:g} h after")
            for lo, hi in zip(edges, edges[1:])]


def icu_timing(adt: pd.DataFrame, ids, arrival: pd.Series, max_h: float) -> pd.DataFrame:
    """Per encounter id (those with an ICU stay, step 4): how the first ICU admission relates to ED arrival.

    group: 'kept' (0 to max_h h after arrival: the test of icu_within, cohort step 4b), 'before', 'after'
    (more than max_h h after) or 'missing' (no arrival or no ICU time); hours = first ICU in_dttm - arrival.
    icu_again: another ICU row starts 0 to max_h h after arrival. open_at_arrival: an ICU row starts before
    arrival and ends after it (overlapping rows; NA without adt out_dttm). other_hospital: the first ED and
    first ICU rows have different hospital_id (NA without it). other_hospitalization: they belong to different
    hospitalizations of the linked encounter. arrival: utils.time_zero.arrival_times (index encounter_id).
    """
    ids = pd.Series(list(ids), dtype=str).drop_duplicates().reset_index(drop=True)
    a = adt[adt["in_dttm"].notna()].copy()
    a["encounter_id"] = a["encounter_id"].astype(str)
    a["in_dttm"] = pd.to_datetime(a["in_dttm"], utc=True)
    icu = a[a["location_category"] == "icu"].sort_values(["encounter_id", "in_dttm"], kind="stable")
    ed = a[a["location_category"] == "ed"].sort_values(["encounter_id", "in_dttm"], kind="stable")
    first_icu = icu.groupby("encounter_id").head(1).set_index("encounter_id")
    first_ed = ed.groupby("encounter_id").head(1).set_index("encounter_id")
    arr = pd.to_datetime(ids.map(arrival), utc=True)
    hours = (pd.to_datetime(ids.map(first_icu["in_dttm"]), utc=True) - arr).dt.total_seconds() / 3600
    out = pd.DataFrame({"encounter_id": ids, "hours": hours,
                        "group": np.select([hours.isna(), hours < 0, hours > max_h], ["missing", "before", "after"],
                                           "kept")})
    rel = icu.merge(pd.DataFrame({"encounter_id": ids, "_arr": arr}), on="encounter_id", how="inner")
    rel_h = (rel["in_dttm"] - rel["_arr"]).dt.total_seconds() / 3600
    out["icu_again"] = out["encounter_id"].isin(set(rel.loc[rel_h.between(0, max_h), "encounter_id"]))
    if "out_dttm" in rel.columns and rel["out_dttm"].notna().any():
        ends = pd.to_datetime(rel["out_dttm"], utc=True)
        overlap = set(rel.loc[(rel["in_dttm"] < rel["_arr"]) & (ends > rel["_arr"]), "encounter_id"])
        out["open_at_arrival"] = out["encounter_id"].isin(overlap).astype(object)
    else:
        out["open_at_arrival"] = pd.NA
    if "hospital_id" in a.columns and a["hospital_id"].notna().any():
        h_ed = ids.map(first_ed["hospital_id"].astype("string"))
        h_icu = ids.map(first_icu["hospital_id"].astype("string"))
        out["other_hospital"] = (h_ed != h_icu).astype(object).where(h_ed.notna() & h_icu.notna(), pd.NA)
    else:
        out["other_hospital"] = pd.NA
    z_ed = ids.map(first_ed["hospitalization_id"].astype(str))
    z_icu = ids.map(first_icu["hospitalization_id"].astype(str))
    out["other_hospitalization"] = (z_ed.notna() & z_icu.notna() & (z_ed != z_icu)).astype(bool)
    return out


def icu_timing_table(t: pd.DataFrame, max_h: float) -> pd.DataFrame:
    """01e (raw counts): Group, Encounters. Rows whose ADT column the site lacks are left out (attrs note)."""
    b, c = t[t["group"] == "before"], t[t["group"] == "after"]
    before_h, after_h = -b["hours"], c["hours"]
    rows = [("At least one ICU stay (01b step 4)", len(t)),
            (f"First ICU admission 0 to {max_h:g} h after ED arrival (kept, 01b step 4b)", int((t["group"] == "kept").sum())),
            ("First ICU admission before ED arrival", len(b))]
    rows += [(f"  … {label}", int(((before_h >= lo) & (before_h < hi)).sum())) for lo, hi, label in BEFORE_BINS]
    left_out = []
    for col, label in (("open_at_arrival", "  of these: an ICU stay still open at ED arrival (ADT rows overlap)"),
                       ("icu_again", f"  of these: another ICU admission 0 to {max_h:g} h after ED arrival"),
                       ("other_hospital", "  of these: first ED and first ICU rows in different hospitals (hospital_id)"),
                       ("other_hospitalization", "  of these: first ED and first ICU rows in different hospitalizations "
                                                 "of the linked encounter")):
        if len(t) and t[col].isna().all():
            left_out.append({"open_at_arrival": "adt out_dttm", "other_hospital": "adt hospital_id"}.get(col, col))
            continue
        rows.append((label, int(b[col].eq(True).sum())))
    rows.append((f"First ICU admission more than {max_h:g} h after ED arrival", len(c)))
    for lo, hi, text in after_bins(max_h):
        rows.append((f"  … {text}", int(((after_h > lo) & (after_h <= hi)).sum())))
    rows.append(("ED arrival or ICU admission time missing", int((t["group"] == "missing").sum())))
    out = pd.DataFrame(rows, columns=["Group", "Encounters"])
    out.attrs["note"] = ("Encounters with an ICU stay at cohort step 4 (before the first-encounter step). Hours from ED "
                         "arrival as defined for time zero to the first ICU in_dttm (168 h = 7 days)."
                         + (f" Not available at this site (column missing or empty): {', '.join(left_out)}."
                            if left_out else ""))
    return out


def admission_types(hospitalization: pd.DataFrame, encounter_map: pd.DataFrame) -> pd.Series:
    """admission_type_category (lower case) of each encounter's first hospitalization by admission time; index
    encounter_id. Missing everywhere when the site has no such column."""
    h = hospitalization.copy()
    h["hospitalization_id"] = h["hospitalization_id"].astype(str)
    col = h["admission_type_category"] if "admission_type_category" in h.columns else pd.Series(pd.NA, index=h.index)
    h["_type"] = lower_text(col)
    h = h.merge(encounter_map.astype({"hospitalization_id": str, "encounter_id": str}), on="hospitalization_id")
    first = h.sort_values(["encounter_id", "admission_dttm"], kind="stable", na_position="last").groupby("encounter_id").head(1)
    return first.set_index("encounter_id")["_type"]


def admission_type_table(types: pd.Series, groups: dict) -> pd.DataFrame:
    """01f (raw counts): 'Admission type' (the CLIF 2.1 categories, another value, missing, Total) x one column
    per group of encounter ids (dict label -> ids)."""
    cats = [*ADMISSION_TYPES, "another value", "missing"]
    out = pd.DataFrame({"Admission type": [*cats, "Total"]})
    for label, ids in groups.items():
        t = pd.Series(list(ids), dtype=str).drop_duplicates().map(types)
        cat = np.where(t.isna(), "missing", np.where(t.isin(ADMISSION_TYPES), t, "another value"))
        counts = pd.Series(cat).value_counts()
        out[label] = [int(counts.get(k, 0)) for k in cats] + [len(t)]
    out.attrs["note"] = ("admission_type_category of the encounter's first hospitalization (CLIF 2.1 categories; 'osh' = "
                         "outside hospital, i.e. a transfer from another hospital; 'facility' = from another facility).")
    return out


# ----------------------------------------------------------------------------------------------
# 01g follow-up of 01e / 01f (user request 2026-12-12, after the re-run with 01e / 01f): are the encounters left
# out at step 4b (first ICU admission long after ED arrival) and the step-2 encounters with no ED row likely OHCA?
# The arrest code's present-on-admission flag, the path through the hospital in ADT, and an ED row in another
# encounter of the same patient just before the stay. Descriptive only: the cohort rule is unchanged.
# ----------------------------------------------------------------------------------------------

POA_YES, POA_NO = {"1", "y", "yes", "true", "t"}, {"0", "n", "no", "false", "f"}
OTHER_ED_WINDOW_H = 24.0
AFTER_ED_PLACES = ("icu", "ward", "stepdown", "procedural")
BEFORE_ICU_PLACES = ("ed", "ward", "stepdown", "procedural")


def arrest_ids_by_rule(arrest_ids: set[str], poa: pd.Series, rule: str) -> set[str]:
    """Cohort step 2 codes (config arrest_poa_rule): 'any' = every encounter with an arrest code; 'present_on_admission'
    = only those with an arrest code flagged present on admission (poa = arrest_poa: 'yes'; a missing flag does not
    count, as in the temperature study)."""
    if rule == "any":
        return set(arrest_ids)
    if rule == "present_on_admission":
        return set(arrest_ids) & set(poa.index[poa == "yes"].astype(str))
    raise ValueError(f"unknown arrest_poa_rule {rule!r}")


POA_SPARSE_SHARE = 0.10   # more than this share without a usable flag: the site checks its poa_present


def poa_note(arrest_ids, poa: pd.Series, ed_ids, rule: str) -> str | None:
    """A note for the site (shown in notebook 01, never written to a shared file) when the present-on-admission flag
    of the arrest codes looks unusable under the rule 'present_on_admission' (2026-12-12): among the encounters with
    a cardiac-arrest code and an ED visit, none has a usable flag (poa_present not filled: the rule leaves them all
    out), or more than POA_SPARSE_SHARE have none. Shares only, no counts."""
    if rule != "present_on_admission":
        return None
    base = sorted({str(x) for x in arrest_ids} & {str(x) for x in ed_ids})
    if not base:
        return None
    missing = float((poa.reindex(base).fillna("missing") == "missing").mean())
    if missing >= 1.0:
        return ("**Check before sharing:** none of the encounters with a cardiac-arrest code and an ED visit has a "
                "usable present-on-admission flag (hospital_diagnosis poa_present empty or unknown), so the default "
                "rule `arrest_poa_rule: \"present_on_admission\"` leaves them all out at step 2 (01b). Check that your "
                "ETL fills poa_present (1 / 0 or Y / N) and tell the coordinating center. Do not change the rule "
                "on your own: every site must use the same one.")
    if missing > POA_SPARSE_SHARE:
        return (f"**Check before sharing:** more than {POA_SPARSE_SHARE:.0%} of the encounters with a cardiac-arrest "
                "code and an ED visit have no usable present-on-admission flag (poa_present empty or unknown); the "
                "default rule leaves them out at step 2 (01b, 'no usable present-on-admission flag'). Tell the "
                "coordinating center before sharing.")
    return None


def arrest_poa(diagnoses: pd.DataFrame) -> pd.Series:
    """Per encounter with a cardiac-arrest code (index encounter_id): 'yes' (an arrest code flagged present on
    admission), 'no' (arrest codes flagged NOT present on admission only) or 'missing' (no usable flag: empty,
    'U' unknown, 'W' clinically undetermined, ...). poa_present read as 1 / 0 (CLIF 2.1) or Y / N."""
    d = diagnoses.loc[arrest_rows(diagnoses)]
    enc = d["encounter_id"].astype(str)
    if "poa_present" not in d.columns:
        return pd.Series("missing", index=pd.Index(enc.unique(), name="encounter_id"))
    v = lower_text(d["poa_present"]).str.replace(r"\.0+$", "", regex=True)
    rank = np.select([v.isin(POA_YES).fillna(False).to_numpy(bool), v.isin(POA_NO).fillna(False).to_numpy(bool)],
                     [2, 1], 0)
    best = pd.Series(rank, index=d.index).groupby(enc).max()
    return best.map({2: "yes", 1: "no", 0: "missing"}).rename_axis("encounter_id")


def icu_path(adt: pd.DataFrame, ids, patient_of: pd.Series, window_h: float = OTHER_ED_WINDOW_H) -> pd.DataFrame:
    """Per encounter id, the path through the hospital in ADT. adt: the rows of EVERY location category for these
    encounters plus the ED rows of all encounters (for other_ed), keyed by encounter_id. patient_of: patient_id per
    encounter_id.

    first_after_ed: location of the first ADT row from the first ED row on that is not ED (no ED row: the first ADT
    row): icu / ward / stepdown / procedural / 'another' (any other category, or none recorded); NA = no such row.
    before_icu: location of the last ADT row starting before the first ICU row (ed / ward / stepdown / procedural /
    'another'); NA = the ICU row is the first. other_ed: an ED row of ANOTHER encounter of the same patient starts
    0 to window_h h before this encounter's first ADT row (an ED visit not linked to this stay)."""
    ids = pd.Series(list(ids), dtype=str).drop_duplicates().reset_index(drop=True)
    a = adt[adt["in_dttm"].notna()].copy()
    a["encounter_id"] = a["encounter_id"].astype(str)
    a["in_dttm"] = pd.to_datetime(a["in_dttm"], utc=True)
    a["_loc"] = lower_text(a["location_category"]).fillna("")
    own = a[a["encounter_id"].isin(set(ids))].sort_values(["encounter_id", "in_dttm"], kind="stable")
    t_ed = own["encounter_id"].map(own[own["_loc"] == "ed"].groupby("encounter_id")["in_dttm"].min())
    t_icu = own["encounter_id"].map(own[own["_loc"] == "icu"].groupby("encounter_id")["in_dttm"].min())
    after = own[(own["_loc"] != "ed") & (t_ed.isna() | (own["in_dttm"] >= t_ed))]
    before = own[own["in_dttm"] < t_icu]

    def place(rows: pd.DataFrame, keep: tuple) -> pd.Series:
        loc = rows.set_index("encounter_id")["_loc"]
        return loc.where(loc.isin(keep), "another")

    out = pd.DataFrame({"encounter_id": ids,
                        "first_after_ed": ids.map(place(after.groupby("encounter_id").head(1), AFTER_ED_PLACES)),
                        "before_icu": ids.map(place(before.groupby("encounter_id").tail(1), BEFORE_ICU_PLACES))})
    pid = pd.Series(patient_of.astype(str).to_numpy(), index=patient_of.index.astype(str))
    start = ids.map(own.groupby("encounter_id")["in_dttm"].min())
    ed = a.loc[a["_loc"] == "ed", ["encounter_id", "in_dttm"]].rename(columns={"encounter_id": "_other", "in_dttm": "_ed"})
    ed["patient_id"] = ed["_other"].map(pid)
    me = pd.DataFrame({"encounter_id": ids, "patient_id": ids.map(pid), "_start": start}).dropna()
    m = me.merge(ed.dropna(subset=["patient_id"]), on="patient_id")
    gap = (m["_start"] - m["_ed"]).dt.total_seconds() / 3600
    out["other_ed"] = ids.isin(set(m.loc[(m["_other"] != m["encounter_id"]) & gap.between(0, window_h), "encounter_id"]))
    return out


def followup_groups(timing: pd.DataFrame, no_ed_ids, types: pd.Series, max_h: float,
                    first: str = "Arrest code") -> dict:
    """The 01g columns (label -> encounter ids): kept at step 4b; first ICU admission before ED arrival; more than
    max_h h after, by after_bins (the 01e rows); the 01f step-2 group with no ED row by admission type (ed, osh, the
    rest). timing: icu_timing. types: admission_types. first: the step-2 criterion as 01f names it."""
    grp, h = timing["group"], timing["hours"]
    ids = timing["encounter_id"].astype(str)
    out = {f"Kept at 01b step 4b (first ICU admission 0 to {max_h:g} h after ED arrival)": ids[grp == "kept"],
           "First ICU admission before ED arrival": ids[grp == "before"]}
    for lo, hi, text in after_bins(max_h):
        out[f"First ICU admission {text} ED arrival"] = ids[(grp == "after") & (h > lo) & (h <= hi)]
    no_ed = pd.Series(sorted({str(i) for i in no_ed_ids}), dtype=str)
    t = no_ed.map(types).astype("string").fillna("")
    stem = f"{first} + ICU stay, no ED row (left out at 01b step 2): "
    out[stem + "admission type ed"] = no_ed[(t == "ed").to_numpy(bool)]
    out[stem + "admission type osh"] = no_ed[(t == "osh").to_numpy(bool)]
    out[stem + "another admission type or missing"] = no_ed[(~t.isin(["ed", "osh"])).to_numpy(bool)]
    return out


def followup_table(path: pd.DataFrame, poa: pd.Series | None, groups: dict,
                   window_h: float = OTHER_ED_WINDOW_H) -> pd.DataFrame:
    """01g (raw counts): Section, Value x one column per group (followup_groups). The first row counts each group and
    each section's rows add up to it. path: icu_path. poa: arrest_poa (None: that section is left out)."""
    p = path.assign(encounter_id=path["encounter_id"].astype(str)).set_index("encounter_id")

    def places(keep: tuple, none: str) -> list:
        return [(k, k) for k in keep] + [("another", "another location, or none recorded"), ("none", none)]

    sections = [] if poa is None else [
        ("poa", "Arrest code present on admission (hospital_diagnosis poa_present)",
         [("yes", "yes: an arrest code flagged present on admission"),
          ("no", "no: arrest code(s) flagged not present on admission only"),
          ("missing", "flag missing or unknown"),
          ("no arrest code", "no arrest code (synthetic stand-in only)")])]
    sections += [
        ("first_after_ed", "First location after the ED (the first ADT row from the first ED row on that is not ED; "
                           "no ED row: the first ADT row)", places(AFTER_ED_PLACES, "none (no such ADT row)")),
        ("before_icu", "Location just before the first ICU admission (the ADT row before it)",
         places(BEFORE_ICU_PLACES, "none (the ICU row is the first ADT row)")),
        ("other_ed", f"An ED row in another encounter of the same patient starting up to {window_h:g} h before this "
                     "encounter's first ADT row (an ED visit not linked to this stay)", [("yes", "yes"), ("no", "no")])]
    values = {}
    for label, ids in groups.items():
        ids = pd.Series(list(ids), dtype=str).drop_duplicates().reset_index(drop=True)
        f = p.reindex(ids).reset_index(drop=True)
        v = {"first_after_ed": f["first_after_ed"].astype("string").fillna("none"),
             "before_icu": f["before_icu"].astype("string").fillna("none"),
             "other_ed": pd.Series(np.where(f["other_ed"].fillna(False).astype(bool), "yes", "no"), dtype="string")}
        if poa is not None:
            v["poa"] = ids.map(poa).astype("string").fillna("no arrest code")
        values[label] = (len(ids), v)
    rows = [{"Section": "Encounters", "Value": "all in the group", **{k: n for k, (n, _) in values.items()}}]
    for key, section, cats in sections:
        for code, text in cats:
            counts = {k: int((v[key] == code).sum()) for k, (_, v) in values.items()}
            if code == "no arrest code" and not any(counts.values()):
                continue
            rows.append({"Section": section, "Value": text, **counts})
    return pd.DataFrame(rows, columns=["Section", "Value", *groups])
