"""Hemodynamic course over the first three days, early-to-late patterns, two-window Cox models and
cumulative incidence of death (notebook 09: 09a-09h). Added after the PI meeting of 2026-12-11.

Cohort: the 72 h landmark cohort of notebook 07, i.e. patients alive and in hospital 72 h after time zero,
with a valid survival time (utils.survival.landmark_frame). The same patients throughout, so a changing
population cannot create an apparent improvement over time. 09j / 09k (user decision 2026-12-11) add the
all-patients view: every patient with a valid survival time, in three groups (died before 72 h, died
72 h to day 30, alive at day 30 or discharged alive); each block counts the patients in hospital during
it (descriptive only; the models stay on the 72 h landmark cohort).
Outcome ("subsequent death"): in-hospital death from 72 h to day 30 after time zero. In the Cox
models a patient discharged alive is event-free to day 30 (as in 07b); in the cumulative incidence
(09g) discharge alive is a competing event.

Time zero = ED arrival (notebook 01, 01d). Windows (hour bins): early = 0-24 h (bins 0-23), later = 24-72 h (bins
24-71); 09a uses three blocks, 0-24, 24-48 and 48-72 h.
  * Hypotension burden = % of the OBSERVED hours (hours with a MAP value) with MAP below the threshold
    (65 mmHg); a patient with no MAP hour in a window has no burden for it (07b / 07d keep the original
    definition: % of all hours). MAP coverage = % of the 72 hours with a MAP value.
  * Mean NEE = mean over the window's hours (all in hospital in this cohort), 0 = no vasopressor.
  * Vasopressor exposure in a window = NEE > 0 in any of its hours. "Both windows" does not mean an
    uninterrupted infusion.

09c / 09g patterns: "higher burden" = more than `burden_pattern_threshold_pct` (10%) of the observed
hours below the threshold, separately in the early and the later window. A descriptive cut-off chosen
before the multicenter analysis, not an established clinical one: the Cox models use the continuous
burden.

09e two-window Cox models (the main inferential result). Two models, each with its early and later
exposure entered together:
    hypotension model: burden 0-24 h and burden 24-72 h (HR per 10 percentage points), adjusted for the
                       clinical covariates and MAP coverage (0-72 h);
    vasopressor model: mean NEE 0-24 h and mean NEE 24-72 h (HR per 0.1 mcg/kg/min), adjusted for the
                       clinical covariates.
Clinical covariates: age (per 10 years), male sex, Charlson score, non-cardiovascular SOFA on day 1 and
the first lactate on day 1 (notebook 08). The cardiovascular SOFA component is left out because it is
defined by the vasopressor dose and MAP, the exposures themselves. Complete cases. The later-window HR
answers: is later exposure associated with subsequent death after accounting for first-day exposure?
(Improved prediction would need a separate model-performance comparison.)
Sensitivity analyses (rows of 09e): base adjustment (age, sex, Charlson, + MAP coverage); other
thresholds (75, 85 mmHg); hospice discharge counted as death; rates carried forward at most 12 h
(open PI question C); day-2 non-cardiovascular SOFA added; prior hypertension (present-on-admission ICD
codes, notebook 02) and no prior hypertension, each with a likelihood-ratio p for the interaction of both
windows with prior hypertension (in the Note). Diagnostics of the main models: the
proportional-hazards test (Schoenfeld residuals, rank time; lifelines) and a test of non-linearity
(likelihood ratio, restricted cubic spline with 3 knots) for each exposure term.
Fitted only with at least `min_events_per_term` deaths per model term (and at least 11), as in 07.
Associations, not causal effects.

Added 2026-12-14 (user request: the two figures the study team will present):
  * 09l / 09m: the 72 h cohort by subsequent death (09a's groups). A: per block, the mean over patients of
    each patient's burden (09a's burden; each patient weighs the same) with a patient-bootstrap 95% CI
    (N_BOOT replicates, seed BOOT_SEED); B: % of all patients in the group with a vasopressor running
    (NEE > 0) at exactly CHECKPOINTS hours, Wilson 95% CI (burden_vaso_table).
  * 09n / 09o: 07b's landmark Cox models (utils.survival.cox_rows) with SEVERITY_COVARIATES added
    (non-cardiovascular SOFA and first lactate on day 1, 09e's clinical covariates beyond 07b's).
    Complete cases; exploratory.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from utils.characteristics import window_summary
from utils.outputs import MIN_CELL, fmt_count, fmt_p
from utils.survival import MAX_ABS_LOG_HR, MIN_LM_TIME_H, wilson_ci

EARLY, LATE = (0, 24), (24, 72)
BLOCKS = [(0, 24), (24, 48), (48, 72)]
GROUP_DIED = "Died in hospital by day 30"
GROUP_ALIVE = "Alive at day 30 or discharged alive"
GROUP_EARLY_DEATH = "Died before 72 h"             # 09j (all patients)
GROUP_LATER_DEATH = "Died 72 h to day 30"
HTN_YES, HTN_NO = "Prior hypertension", "No prior hypertension"   # 09e subgroup rows
LANDMARK_H = 72
HYPO_MODEL, VASO_MODEL = "Hypotension burden", "Vasopressor dose (NEE)"
TERM_EARLY, TERM_LATE = "Hours 0–24", "Hours 24–72"
PRIMARY = "Main analysis"
NOT_FITTED = "not fitted"

COVARIATE_LABELS = {
    "age_per10": "age (per 10 years)", "male": "male sex", "charlson": "Charlson score",
    "sofa_noncv_d1": "non-cardiovascular SOFA day 1", "lactate_first": "first lactate day 1",
    "coverage_0_72": "MAP coverage 0–72 h", "sofa_noncv_d2": "non-cardiovascular SOFA day 2",
}
BASE_COVARIATES = ["age_per10", "male", "charlson"]
CLINICAL_COVARIATES = BASE_COVARIATES + ["sofa_noncv_d1", "lactate_first"]


def hours(w) -> str:
    return f"{w[0]}–{w[1]} h"


# ----------------------------------------------------------------------------------------------
# 09a hemodynamic course (median [IQR] per block and outcome group)
# ----------------------------------------------------------------------------------------------

def outcome_group(kept: pd.DataFrame) -> pd.Series:
    """Per kept patient (index encounter_id): GROUP_DIED if lm_event (death by day 30), else GROUP_ALIVE."""
    return pd.Series(np.where(kept["lm_event"] == 1, GROUP_DIED, GROUP_ALIVE),
                     index=pd.Index(kept["encounter_id"].astype(str), name="encounter_id"))


def all_patient_groups(surv: pd.DataFrame, horizon_h: float) -> pd.Series:
    """09j: per patient with a valid survival time (index encounter_id): GROUP_EARLY_DEATH (in-hospital death
    before 72 h), GROUP_LATER_DEATH (72 h to the horizon, = 09a's deaths), else GROUP_ALIVE (discharged alive,
    or alive in hospital at day 30)."""
    died = surv["event"].to_numpy() == 1
    h = surv["duration_h"].to_numpy(float)
    g = np.select([died & (h < LANDMARK_H), died & (h <= horizon_h)], [GROUP_EARLY_DEATH, GROUP_LATER_DEATH],
                  GROUP_ALIVE)
    return pd.Series(g, index=pd.Index(surv["encounter_id"].astype(str), name="encounter_id"))


def course_table(hourly_map, hourly_nee, kept, threshold, groups: pd.Series | None = None) -> pd.DataFrame:
    """09a: Measure, Hours after time zero, Group, Median, Q1, Q3 for hypotension burden and mean NEE in each
    block; a cell from fewer than 11 patients with a value is hidden ('—'). groups (09j): a group per patient
    (all_patient_groups) instead of the 72 h cohort's outcome; a patient counts in a block when it has a
    value there (MAP: a MAP value; NEE: an in-hospital hour)."""
    grp = outcome_group(kept) if groups is None else groups
    order = [g for g in (GROUP_EARLY_DEATH, GROUP_LATER_DEATH, GROUP_DIED, GROUP_ALIVE) if (grp == g).any()]
    rows = []
    for measure, col, dec in ((f"Hypotension burden (% of observed hours with MAP < {threshold:g} mmHg)", "burden_pct", 1),
                              ("Mean NEE (mcg/kg/min)", "mean_nee", 3)):
        for b in BLOCKS:
            w = window_summary(hourly_map, hourly_nee, grp.index, b[0], b[1], threshold)
            for g in order:
                v = w.loc[grp.index[grp == g], col].dropna()
                ok = len(v) >= MIN_CELL
                q1, med, q3 = np.percentile(v, [25, 50, 75]) if ok else (np.nan,) * 3
                rows.append({"Measure": measure, "Hours after time zero": hours(b), "Group": g,
                             "Median": round(med, dec) if ok else "—", "Q1": round(q1, dec) if ok else "—",
                             "Q3": round(q3, dec) if ok else "—"})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# 09c early-to-late patterns
# ----------------------------------------------------------------------------------------------

HYPO_PATTERNS = [("lower", "lower", "Remained lower"), ("lower", "higher", "Became higher"),
                 ("higher", "lower", "Became lower"), ("higher", "higher", "Remained higher")]
VASO_PATTERNS = [("no", "no", "Neither window"), ("yes", "no", "Early window only"),
                 ("no", "yes", "Later window only"), ("yes", "yes", "Both windows")]
HYPO_PANEL, VASO_PANEL = "Hypotension burden", "Vasopressor exposure"
HYPO_TOTAL = "Total: MAP values in both windows"
VASO_TOTAL = "Total: alive and in hospital at 72 h"


def hypotension_pattern(early_burden: pd.Series, late_burden: pd.Series, cut_pct: float) -> pd.Series:
    """Pattern label per patient ('higher' = burden > cut_pct); missing if either window has no MAP."""
    e = np.where(early_burden > cut_pct, "higher", "lower")
    lt = np.where(late_burden > cut_pct, "higher", "lower")
    lab = {(a, b): name for a, b, name in HYPO_PATTERNS}
    out = pd.Series([lab[(a, b)] for a, b in zip(e, lt)], index=early_burden.index, dtype=object)
    return out.where(early_burden.notna() & late_burden.notna())


def vasopressor_pattern(early_any: pd.Series, late_any: pd.Series) -> pd.Series:
    lab = {(a, b): name for a, b, name in VASO_PATTERNS}
    yn = lambda s: np.where(s > 0, "yes", "no")   # noqa: E731
    out = pd.Series([lab[(a, b)] for a, b in zip(yn(early_any), yn(late_any))], index=early_any.index, dtype=object)
    return out.where(early_any.notna() & late_any.notna())


def transition_table(hypo: pd.Series, vaso: pd.Series, cut_pct: float, threshold: float) -> pd.DataFrame:
    """09c: Panel, Hours 0–24, Hours 24–72, Pattern, Patients, % of patients (of the panel's total)."""
    rows = []
    for panel, pats, s, total, levels in (
            (HYPO_PANEL, HYPO_PATTERNS, hypo, HYPO_TOTAL,
             {"lower": f"burden ≤ {cut_pct:g}%", "higher": f"burden > {cut_pct:g}%"}),
            (VASO_PANEL, VASO_PATTERNS, vaso, VASO_TOTAL, {"no": "no vasopressor", "yes": "vasopressor"})):
        n_total = int(s.notna().sum())
        for a, b, name in pats:
            n = int((s == name).sum())
            small = 0 < n < MIN_CELL
            rows.append({"Panel": panel, "Hours 0–24": levels[a], "Hours 24–72": levels[b], "Pattern": name,
                         "Patients": fmt_count(n),
                         "%": "—" if small else (round(100 * n / n_total, 1) if n_total else "")})
        rows.append({"Panel": panel, "Hours 0–24": "", "Hours 24–72": "", "Pattern": total,
                     "Patients": fmt_count(n_total), "%": 100.0 if n_total else ""})
    t = pd.DataFrame(rows)
    t.attrs["note"] = (f"Burden = % of observed hours with MAP < {threshold:g} mmHg; higher = more than "
                       f"{cut_pct:g}%. Vasopressor = NEE > 0 in any hour of the window.")
    return t


# ----------------------------------------------------------------------------------------------
# 09e two-window Cox models
# ----------------------------------------------------------------------------------------------

def rcs_nonlinear(x: pd.Series, knots) -> pd.Series:
    """The non-linear term of a restricted cubic spline with 3 knots (Harrell's parameterisation)."""
    t1, t2, t3 = knots
    p = lambda v: np.clip(v, 0, None) ** 3   # noqa: E731
    return (p(x - t1) - p(x - t2) * (t3 - t1) / (t3 - t2) + p(x - t3) * (t2 - t1) / (t3 - t2)) / (t3 - t1) ** 2


def fit_cox_multi(d: pd.DataFrame, exposures: dict[str, float], covariates: list[str], min_events_per_term: int,
                  time_col: str = "lm_time_h", event_col: str = "lm_event"):
    """Cox model of time / event on several exposures (each divided by its scale) + covariates, complete
    cases. Returns (complete-case data, fitted CoxPHFitter or None, note, model terms). The rules of
    utils.survival.fit_cox: a constant covariate is left out, a constant exposure means 'not fitted',
    too few deaths, no convergence, or an exposure HR / CI beyond 1/1000-1000 means 'not fitted'."""
    cols = [time_col, event_col, *exposures, *covariates]
    m = d[cols].dropna().astype(float)
    for e, scale in exposures.items():
        m[e] = m[e] / scale
    terms = [c for c in (*exposures, *covariates) if m[c].nunique() > 1]
    events = int(m[event_col].sum())
    need = min_events_per_term * max(len(terms), 1)
    if len(m) < MIN_CELL:                     # checked first: with no complete case every column looks constant
        return m, None, f"{NOT_FITTED}: fewer than {MIN_CELL} patients have every value the model needs", terms
    if any(e not in terms for e in exposures):
        return m, None, f"{NOT_FITTED}: an exposure is the same for every patient", terms
    if events < need or events < MIN_CELL:
        return m, None, f"{NOT_FITTED}: needs >= {max(need, MIN_CELL)} deaths", terms
    cph, why = _fit_checked(m[[time_col, event_col, *terms]], time_col, event_col, list(exposures))
    if cph is None:
        return m, None, f"{NOT_FITTED}: {why}", terms
    return m, cph, "", terms


def _fit_checked(data: pd.DataFrame, time_col: str, event_col: str, check: list[str]):
    """(CoxPHFitter, '') or (None, reason): no convergence, a convergence warning (separation), or a checked
    term's log HR / 95% CI not finite or beyond MAX_ABS_LOG_HR."""
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError, ConvergenceWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        try:
            cph = CoxPHFitter().fit(data, time_col, event_col)
        except ConvergenceError:
            return None, "did not converge"
    failed = [w for w in caught if issubclass(w.category, ConvergenceWarning)
              and any(t in str(w.message) for t in ("failed to converge", "suspiciously close to 0",
                                                     "norm(delta) is still high"))]
    s = cph.summary.loc[check]
    bounds = s[["coef", "coef lower 95%", "coef upper 95%"]].to_numpy(float)
    if failed or not np.isfinite(bounds).all() or (np.abs(bounds) > MAX_ABS_LOG_HR).any():
        return None, "model did not converge (separation)"
    return cph, ""


def ph_test_p(cph, m: pd.DataFrame, terms: list[str], time_col="lm_time_h", event_col="lm_event") -> dict:
    """Proportional-hazards test per term (lifelines, Schoenfeld residuals, rank-transformed time)."""
    from lifelines.statistics import proportional_hazard_test

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = proportional_hazard_test(cph, m[[time_col, event_col, *terms]], time_transform="rank")
        p = res.summary["p"]
        return {t: float(p.loc[t]) for t in terms if t in p.index}
    except Exception:   # noqa: BLE001 - a diagnostic must never stop the run
        return {}


def nonlinearity_p(m: pd.DataFrame, cph, exposure: str, terms: list[str], time_col="lm_time_h",
                   event_col="lm_event") -> float:
    """Likelihood-ratio test of a restricted cubic spline (3 knots at the 10th / 50th / 90th centiles)
    against the linear term of one exposure, the other terms unchanged. NaN when the knots are not
    distinct (e.g. most patients with a burden of 0) or the larger model does not fit."""
    from lifelines import CoxPHFitter

    knots = np.percentile(m[exposure], [10, 50, 90])
    if not (knots[0] < knots[1] < knots[2]):
        return np.nan
    d = m[[time_col, event_col, *terms]].copy()
    d["_nl"] = rcs_nonlinear(d[exposure], knots)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            big = CoxPHFitter().fit(d, time_col, event_col)
    except Exception:   # noqa: BLE001
        return np.nan
    lr = 2 * (big.log_likelihood_ - cph.log_likelihood_)
    return float(stats.chi2.sf(max(lr, 0.0), 1))


def interaction_p(d: pd.DataFrame, exposures: list[tuple], covariates: list[str], modifier: str,
                  min_events_per_term: int) -> float:
    """Likelihood-ratio p for the interaction of every exposure with a 0/1 modifier (e.g. prior hypertension):
    the model with exposures, covariates and the modifier against the same model plus exposure x modifier
    terms. NaN when either model is not fitted (the rules of fit_cox_multi, counting the larger model's terms;
    the larger model's convergence is checked the same way, code review 2026-12-12)."""
    scales = {c: s for c, _, s, _ in exposures}
    m, cph, _, terms = fit_cox_multi(d, scales, [*covariates, modifier], min_events_per_term)
    if cph is None or modifier not in terms:
        return np.nan
    big = m[["lm_time_h", "lm_event", *terms]].copy()
    inter = [f"_x_{c}" for c in scales]
    for c, name in zip(scales, inter):
        big[name] = big[c] * big[modifier]
    if int(big["lm_event"].sum()) < min_events_per_term * (len(terms) + len(inter)):
        return np.nan
    try:
        fit, _ = _fit_checked(big, "lm_time_h", "lm_event", [*scales, *inter])
    except Exception:   # noqa: BLE001 - a subgroup test must never stop the run
        return np.nan
    if fit is None:
        return np.nan
    lr = 2 * (fit.log_likelihood_ - cph.log_likelihood_)
    return float(stats.chi2.sf(max(lr, 0.0), len(inter)))


SUBGROUP_NOT_FITTED = (f"{NOT_FITTED}: needs both subgroups (>= {MIN_CELL} patients each) and the interaction "
                       "model (both windows x prior hypertension)")
FIT_KEYS = ("HR", "95% CI low", "95% CI high", "p-value", "log HR", "SE of log HR", "Adjusted for")


def subgroup_rows(model: str, d: pd.DataFrame, exposures: list[tuple], covariates: list[str],
                  min_events_per_term: int, modifier: str = "htn") -> list[dict]:
    """09e rows of the prior-hypertension subgroup: the main model within patients with (HTN_YES) and without
    (HTN_NO) prior hypertension, together the main model's patients (complete cases; the flag is never
    missing). The Note of fitted rows gives the interaction p (both windows x prior hypertension).
    A subgroup that is not fitted on its own keeps its own reason (e.g. too few deaths); otherwise both are
    reported 'not fitted' unless both have >= 11 complete-case patients and the interaction model is fitted: where the flag (almost) never varies, e.g. a site that never codes hypertension as present
    on admission, 'No prior hypertension' would be the main model again and be pooled as a subgroup
    (code review 2026-12-12)."""
    p = interaction_p(d, exposures, covariates, modifier, min_events_per_term)
    cc = d[["lm_time_h", "lm_event", *(e[0] for e in exposures), *covariates, modifier]].dropna()
    ok = np.isfinite(p) and min((cc[modifier] == 1).sum(), (cc[modifier] == 0).sum()) >= MIN_CELL
    rows = []
    for label, val in ((HTN_YES, 1.0), (HTN_NO, 0.0)):
        sub = two_window_rows(model, label, d[d[modifier] == val], exposures, covariates, min_events_per_term)
        for r in sub:
            if "HR" not in r:
                continue                               # not fitted on its own: keeps its own reason
            if not ok:
                for k in FIT_KEYS:
                    r.pop(k, None)
                r["Note"] = SUBGROUP_NOT_FITTED
            else:
                r["Note"] = f"subgroup; interaction p (both windows x prior hypertension) = {fmt_p(p)}"
        rows += sub
    return rows


def two_window_rows(model: str, analysis: str, d: pd.DataFrame, exposures: list[tuple], covariates: list[str],
                    min_events_per_term: int, diagnostics: bool = False) -> list[dict]:
    """Two rows (early and later term) of 09e for one model and analysis.
    exposures: [(column, term label, scale, unit text)] in early, later order."""
    m, cph, note, terms = fit_cox_multi(d, {c: s for c, _, s, _ in exposures}, covariates, min_events_per_term)
    ph = ph_test_p(cph, m, terms) if (diagnostics and cph is not None) else {}
    rows = []
    for col, term, scale, unit in exposures:
        row = {"Model": model, "Analysis": analysis, "Term": term, "Unit": unit,
               "Patients": fmt_count(len(m)), "Deaths": fmt_count(int(m["lm_event"].sum()))}
        if cph is None:
            row["Note"] = note
        else:
            s = cph.summary.loc[col]
            row.update({"HR": round(float(np.exp(s["coef"])), 3),
                        "95% CI low": round(float(s["exp(coef) lower 95%"]), 3),
                        "95% CI high": round(float(s["exp(coef) upper 95%"]), 3),
                        "p-value": fmt_p(s["p"]),
                        "log HR": round(float(s["coef"]), 6), "SE of log HR": round(float(s["se(coef)"]), 6),
                        "Adjusted for": ", ".join(COVARIATE_LABELS.get(c, c) for c in terms
                                                  if c not in dict((e[0], 1) for e in exposures)),
                        "Note": "exploratory association" if analysis != PRIMARY else "main analysis"})
            if diagnostics:
                row["PH test p"] = fmt_p(ph.get(col))
                row["Non-linearity p"] = fmt_p(nonlinearity_p(m, cph, col, terms))
        rows.append(row)
    return rows


COX_COLUMNS = ["Model", "Analysis", "Term", "Unit", "Patients", "Deaths", "HR", "95% CI low", "95% CI high",
               "p-value", "log HR", "SE of log HR", "PH test p", "Non-linearity p", "Adjusted for", "Note"]


def hospice_outcome(kept: pd.DataFrame, discharge_category: pd.Series, horizon_h: float) -> pd.DataFrame:
    """kept with lm_event / lm_time_h recomputed so that a discharge to hospice by the horizon counts as
    death at discharge (sensitivity analysis)."""
    k = kept.copy()
    hosp = k["encounter_id"].astype(str).map(
        discharge_category.astype("string").str.strip().str.lower().eq("hospice")).fillna(False).astype(bool)
    dead = (k["event"] == 1) | hosp
    k["lm_event"] = (dead & (k["duration_h"] <= horizon_h)).astype(int)
    k["lm_time_h"] = (np.where(k["lm_event"] == 1, k["duration_h"], horizon_h) - LANDMARK_H).clip(MIN_LM_TIME_H)
    return k


# ----------------------------------------------------------------------------------------------
# 09g cumulative incidence of death (Aalen-Johansen; discharge alive = competing event)
# ----------------------------------------------------------------------------------------------

def aalen_johansen(time, event, at) -> np.ndarray:
    """Cumulative incidence of event 1 at the times `at`, with event 2 competing and 0 censored
    (Aalen-Johansen: sum over event times of S(t-) x d1 / n, S = overall Kaplan-Meier)."""
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    out, surv, cif = [], 1.0, 0.0
    times = np.unique(t[e > 0])
    steps = []
    for u in times:
        n = (t >= u).sum()
        d1 = ((t == u) & (e == 1)).sum()
        d_any = ((t == u) & (e > 0)).sum()
        cif += surv * d1 / n
        surv *= 1 - d_any / n
        steps.append((u, cif))
    for a in np.atleast_1d(at):
        prev = [c for u, c in steps if u <= a]
        out.append(prev[-1] if prev else 0.0)
    return np.array(out)


def cif_table(kept: pd.DataFrame, pattern: pd.Series, horizon_h: float, step_h: int = 24) -> pd.DataFrame:
    """09g: per pattern and day (3 to the horizon, every step_h hours): Patients (the pattern's patients,
    as in 09c), cumulative incidence of death (%) with a 95% CI.

    Nobody is censored before the horizon (every patient is followed to discharge or death; still in
    hospital at day 30 = censored at day 30), so the Aalen-Johansen estimate equals the proportion who
    died by that day and its 95% CI is the Wilson interval. Small cells: a day is shown only when the
    deaths by then are 0 or >= 11, the patients not (yet) dead are >= 11, and the deaths since the last
    shown day are 0 or >= 11, so that no difference between shown numbers is a count of 1-10."""
    k = kept.assign(encounter_id=kept["encounter_id"].astype(str)).set_index("encounter_id")
    # Time from the landmark, as in the Cox models: a death exactly at 72 h counts just after day 3.
    grid = np.arange(0, horizon_h - LANDMARK_H + 1, step_h)
    rows = []
    for _, _, name in HYPO_PATTERNS:
        ids = pattern.index[pattern == name]
        g = k.loc[k.index.intersection(ids)]
        n = len(g)
        t = (np.minimum(g["duration_h"].to_numpy(float), horizon_h) - LANDMARK_H).clip(MIN_LM_TIME_H)
        e = np.where(g["duration_h"] > horizon_h, 0, np.where(g["event"] == 1, 1, 2))
        cif = aalen_johansen(t, e, grid) if n else np.zeros(len(grid))
        last_shown = 0
        for hr, c in zip(grid, cif):
            dead = int(round(c * n))
            ok = (n >= MIN_CELL and (dead == 0 or dead >= MIN_CELL) and n - dead >= MIN_CELL
                  and (dead - last_shown == 0 or dead - last_shown >= MIN_CELL))
            if ok:
                last_shown = dead
                p, lo, hi = wilson_ci(dead, n)
            rows.append({"Pattern": name, "Patients": fmt_count(n), "Day after time zero": int((hr + LANDMARK_H) // 24),
                         "Cumulative incidence of death (%)": round(100 * c, 1) if ok else "—",
                         "95% CI low (%)": round(100 * lo, 1) if ok else "—",
                         "95% CI high (%)": round(100 * hi, 1) if ok else "—"})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# 09l / 09m hypotension burden and vasopressor use by outcome (descriptive two-panel figure, 2026-12-14)
# ----------------------------------------------------------------------------------------------

CHECKPOINTS = (24, 48, 72)        # 09l panel B: hours after time zero
N_BOOT, BOOT_SEED = 1000, 20261214   # 09l panel A: patient bootstrap replicates and seed (not a count)
# (No column of patients with a MAP value per interval: with 07b and 08b it gave counts of 1-10 of the patients not
# kept, review 2026-12-14; panel A shows a mean only from >= 11 of them.)
BURDEN_VASO_COLUMNS = ["Panel", "Measure", "Hours after time zero", "Group", "Patients in group",
                       "Patients receiving a vasopressor", "Estimate (%)", "95% CI low (%)", "95% CI high (%)",
                       "95% CI", "Note"]
# Severity covariates of 09n (09e's clinical covariates beyond 07b's), column -> label
SEVERITY_COVARIATES = {"sofa_noncv_d1": "non-cardiovascular SOFA day 1", "lactate_first": "first lactate day 1"}
SEVERITY_COX_COLUMNS = ["Landmark (h)", "Exposure", "Unit", "Patients", "Deaths", "Exposure in these patients",
                        "HR", "95% CI low", "95% CI high", "p-value", "log HR", "SE of log HR", "Adjusted for",
                        "Note"]   # 09n: the columns of 07b


def burden_vaso_labels(horizon_days: int) -> dict[str, str]:
    """09l / 09m group labels for the 72 h cohort's outcome groups (09a's GROUP_DIED / GROUP_ALIVE)."""
    return {GROUP_DIED: f"Died in hospital, {LANDMARK_H} h to day {horizon_days}",
            GROUP_ALIVE: f"No in-hospital death by day {horizon_days}"}


def bootstrap_means(x: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT):
    """x: patients x blocks (NaN = no value in that block). Mean per block and its 95% percentile CI over
    n_boot resamples of the patients (rows drawn with replacement, a patient's blocks together)."""
    n = len(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # a block with no value in a resample -> NaN
        est = np.nanmean(x, axis=0)
        boots = np.array([np.nanmean(x[rng.integers(0, n, n)], axis=0) for _ in range(n_boot)])
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return est, lo, hi


def burden_vaso_table(hourly_map, hourly_nee, kept, nee_at: pd.DataFrame, threshold: float,
                      horizon_days: int) -> pd.DataFrame:
    """09l: the 72 h landmark cohort by subsequent death (09a's groups), two panels.
    A: per block (BLOCKS), the mean over patients of each patient's hypotension burden (09a's burden: % of
       observed hours with MAP < threshold; a patient with no MAP value in a block is left out of it, a zero
       burden counts), with a 95% CI from N_BOOT patient-bootstrap replicates (seed BOOT_SEED; patients
       resampled within their group, their three blocks together). Shown from >= 11 patients with a value
       (their number is not shown).
    B: % of ALL patients of the group with a vasopressor running (reconstructed NEE > 0) at exactly each
       CHECKPOINT; nee_at = NEE at those hours (index encounter_id; a stay that ended = missing = not
       receiving), 95% Wilson CI. Shown when the group has >= 11 patients and those receiving and not
       receiving are each 0 or >= 11.
    Counts of 1-10 are '—'; complementary hiding is done by utils/disclosure_specs.py (spec_09)."""
    labels = burden_vaso_labels(horizon_days)
    groups = outcome_group(kept)
    present = [g for g in (GROUP_DIED, GROUP_ALIVE) if (groups == g).any()]
    burden = pd.DataFrame({hours(b): window_summary(hourly_map, hourly_nee, groups.index, b[0], b[1], threshold)
                           ["burden_pct"].reindex(groups.index) for b in BLOCKS}, index=groups.index)
    receiving = nee_at.reindex(index=groups.index, columns=list(CHECKPOINTS)).gt(0)
    rows, rng = [], np.random.default_rng(BOOT_SEED)
    for g in present:
        member = (groups == g).to_numpy()
        n = int(member.sum())
        x = burden.to_numpy(float)[member]
        est, lo, hi = bootstrap_means(x, rng)
        with_map = (~np.isnan(x)).sum(axis=0)
        for j, b in enumerate(burden.columns):
            ok = with_map[j] >= MIN_CELL
            rows.append({"Panel": "A", "Measure": f"Hypotension burden: mean % of observed hours with MAP < {threshold:g} mmHg",
                         "Hours after time zero": b, "Group": labels[g], "Patients in group": fmt_count(n),
                         "Patients receiving a vasopressor": "",
                         "Estimate (%)": round(float(est[j]), 1) if ok else "—",
                         "95% CI low (%)": round(float(lo[j]), 1) if ok else "—",
                         "95% CI high (%)": round(float(hi[j]), 1) if ok else "—",
                         "95% CI": f"patient bootstrap, {N_BOOT} replicates, seed {BOOT_SEED}",
                         "Note": "mean of the patients with a MAP value in the interval (each patient weighs the same; "
                                 "zero burden included); patients without one are left out of that interval only"})
        for h in CHECKPOINTS:
            k = int(receiving.loc[member, h].sum())
            show = n >= MIN_CELL and not (1 <= k < MIN_CELL) and not (1 <= n - k < MIN_CELL)
            p, lo_b, hi_b = wilson_ci(k, n) if show else (np.nan,) * 3
            rows.append({"Panel": "B", "Measure": "Receiving a vasopressor (reconstructed NEE > 0)",
                         "Hours after time zero": f"{h} h", "Group": labels[g], "Patients in group": fmt_count(n),
                         "Patients receiving a vasopressor": fmt_count(k),
                         "Estimate (%)": round(100 * p, 1) if show else "—",
                         "95% CI low (%)": round(100 * lo_b, 1) if show else "—",
                         "95% CI high (%)": round(100 * hi_b, 1) if show else "—", "95% CI": "Wilson",
                         "Note": f"at exactly {h} h; denominator = all patients in the group"})
    return pd.DataFrame(rows, columns=BURDEN_VASO_COLUMNS)
