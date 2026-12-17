"""Survival data, outcome status over time, hypotension burden and landmark Cox models (notebooks 05 and 07).

Survival time (as in the original analysis, python/05, with time zero = ED arrival since 2026-12-11): hours
from time zero (notebook 01) to hospital discharge or death
(death = discharge_category 'Expired', timed at discharge_dttm). Event = in-hospital death. Invalid survival
times are dropped and counted (05a): missing, negative, or a recorded stay over max_plausible_stay_days (#13).

Outcome status over time (05b, 2026-12-12; replaces the Kaplan-Meier table and curve): at a few time points, how
many patients have died in hospital, been discharged alive, or are still in hospital. Death and discharge alive
are competing events and nobody is censored before day 30 (every patient is followed to discharge or death), so
these proportions are the cumulative incidences (Aalen-Johansen) and the Wilson interval is their 95% CI. Two
reasons for the change (PHI audit and simulated mentor review of the first real run, 2026-12-12): the
Kaplan-Meier curve censored patients at discharge alive and so overstated in-hospital mortality, and its
consecutive numbers at risk on a 12 h grid gave back the deaths and discharges of each interval.

Landmark Cox models (new, user decision 2026-12-10; same design as the temperature study's notebook
08d). For each landmark L (24 h, 72 h after time zero; every patient is in the ICU by 24 h, cohort step 4b):
  * kept = alive and in hospital at L (survival time >= L; 05b's 'Still in hospital' at L); died or
    discharged alive before L -> excluded and counted (07a);
  * exposures are measured over hours 0 to L (hour bins 0..L-1), so nothing after follow-up starts
    is used (no look-ahead);
  * outcome = in-hospital death up to day `cox_horizon_days` after time zero; patients
    discharged alive count as event-free through that day (as in the temperature study);
  * one exposure per model, adjusted for age (per 10 y), male sex, Charlson score and % of hours
    with measured MAP (a proxy for an arterial line); the two MAP exposures also for any
    vasopressor in 0-L h;
  * fitted only with >= min_events_per_term deaths per model term and >= 11 deaths.
Associations, not causal effects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.outputs import MIN_CELL, fmt_count, fmt_median_iqr, fmt_n_pct, fmt_p

BURDEN_BINS = [0, 10, 25, 50, 100]
BURDEN_LABELS = ["0-10%", "10-25%", "25-50%", ">50%"]


# ----------------------------------------------------------------------------------------------
# Survival data (05)
# ----------------------------------------------------------------------------------------------

def survival_data(cohort: pd.DataFrame, t0: pd.DataFrame, max_stay_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(valid rows with duration_h / event, exclusions table with raw counts).

    exclusions: Reason, Patients (one row per reason, then 'Total excluded'); reasons do not overlap.
    """
    d = cohort[["encounter_id", "discharge_dttm", "survived_to_discharge"]].astype({"encounter_id": str}).merge(
        t0[["encounter_id", "time_zero_dttm"]].astype({"encounter_id": str}), on="encounter_id", how="left")
    d["duration_h"] = (d["discharge_dttm"] - d["time_zero_dttm"]).dt.total_seconds() / 3600
    d["event"] = (~d["survived_to_discharge"].astype(bool)).astype(int)
    reasons = {
        "Missing time zero or discharge/death time": d["duration_h"].isna(),
        "Discharge/death before time zero": d["duration_h"] < 0,
        f"Recorded stay over {max_stay_days} days": d["duration_h"] > 24 * max_stay_days,
    }
    invalid = pd.concat(reasons, axis=1).any(axis=1)
    excl = pd.DataFrame({"Reason": list(reasons) + ["Total excluded"],
                         "Patients": [int(m.sum()) for m in reasons.values()] + [int(invalid.sum())]})
    return d[~invalid].reset_index(drop=True), excl


STATUS_ALL = "All patients with a valid survival time"
STATUSES = ("Died in hospital", "Discharged alive", "Still in hospital")
STATUS_COLUMNS = ["Hours since time zero", "Time point", "Status", "Patients", "%", "95% CI low (%)",
                  "95% CI high (%)"]


def status_times(landmark_hours, horizon_h: float) -> list[int]:
    """05b's time points: the landmarks, days 7 and 14 when they fall after the last landmark and before the
    horizon, and the horizon (day 30)."""
    lms = sorted({int(h) for h in landmark_hours})
    mid = [h for h in (168, 336) if (not lms or h > lms[-1]) and h < horizon_h]
    return sorted(set(lms) | set(mid) | {int(horizon_h)})


def status_table(surv: pd.DataFrame, landmark_hours, horizon_h: float) -> pd.DataFrame:
    """05b: the patients with a valid survival time at each time point - died in hospital, discharged alive, still
    in hospital (patients, % of all, 95% Wilson CI); a count of 1-10 is hidden with its % and CI.
    At a landmark hour L, died / discharged alive BEFORE L and still in hospital AT L (survival time >= L): 07a's
    three groups. At days 7, 14 and 30, up to and including that hour, as 07b's deaths by day 30 and 09g."""
    lms = {int(h) for h in landmark_hours}
    d = surv["duration_h"].to_numpy(float)
    e = surv["event"].to_numpy(int)
    n = len(surv)
    rows = [[0, "Time zero", STATUS_ALL, fmt_count(n), "", "", ""]]
    for t in status_times(landmark_hours, horizon_h):
        by = d < t if t in lms else d <= t
        died, disch = int(((e == 1) & by).sum()), int(((e == 0) & by).sum())
        label = f"{t} h (landmark)" if t in lms else f"Day {t // 24}"
        for status, k in zip(STATUSES, (died, disch, n - died - disch)):
            if n and not (1 <= k < MIN_CELL):
                p, lo, hi = wilson_ci(k, n)
                pct = [round(100 * p, 1), round(100 * lo, 1), round(100 * hi, 1)]
            else:
                pct = ["—"] * 3 if n else [""] * 3
            rows.append([t, label, status, fmt_count(k), *pct])
    return pd.DataFrame(rows, columns=STATUS_COLUMNS)


# ----------------------------------------------------------------------------------------------
# Exposures over 0 to L hours (05 hypotension burden, 07 Cox)
# ----------------------------------------------------------------------------------------------

MIN_LM_TIME_H = 0.01   # a death exactly at the landmark: keep the patient (Cox needs time > 0)
KEPT_LABEL = "Kept: alive and in hospital at the landmark"


def landmark_frame(surv: pd.DataFrame, landmark_h: float, horizon_h: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(exclusions per reason with raw counts, kept rows with lm_time_h / lm_event).

    surv needs encounter_id, duration_h (time zero to discharge/death), event (1 = died).
    Kept = still in hospital at L (duration >= L): 05b's 'Still in hospital' at L, and the original
    rule for the 72 h hypotension landmark. Died or discharged alive before L ->
    excluded. Kept: lm_event = died by the horizon; lm_time_h = time of death, else the horizon,
    minus L (discharged alive = event-free through the horizon)."""
    died_before = (surv["event"] == 1) & (surv["duration_h"] < landmark_h)
    disch_before = (surv["event"] == 0) & (surv["duration_h"] < landmark_h)
    kept = surv[~died_before & ~disch_before].copy()
    kept["lm_event"] = ((kept["event"] == 1) & (kept["duration_h"] <= horizon_h)).astype(int)
    kept["lm_time_h"] = (np.where(kept["lm_event"] == 1, kept["duration_h"], horizon_h) - landmark_h).clip(MIN_LM_TIME_H)
    excl = pd.DataFrame({"Group": [KEPT_LABEL, "Died before the landmark", "Discharged alive before the landmark"],
                         "Patients": [len(kept), int(died_before.sum()), int(disch_before.sum())]})
    return excl, kept.reset_index(drop=True)


def window_exposures(hourly_map: pd.DataFrame, hourly_nee: pd.DataFrame, ids, end_h: int,
                     threshold: float) -> pd.DataFrame:
    """Per patient (index encounter_id), over hour bins 0..end_h-1:
    map_hours, hypotension_burden_pct (% of the end_h hours with hourly MAP < threshold; hours
    without MAP count as not hypotensive, as in the original run), mean_map, pct_hours_measured_map,
    mean_nee, any_vasopressor. MAP measures are missing for patients with no MAP hour in the window."""
    ids = pd.Index(pd.Series(list(ids), dtype=str).unique(), name="encounter_id")
    m = hourly_map[(hourly_map["hour_bin"] < end_h) & hourly_map["encounter_id"].isin(ids)]
    g = m.groupby("encounter_id")
    out = pd.DataFrame(index=ids)
    out["map_hours"] = g.size().reindex(ids).fillna(0).astype(int)
    out["hypotension_burden_pct"] = (g["map_mean"].apply(lambda s: (s < threshold).sum()) * 100 / end_h).reindex(ids)
    out["mean_map"] = g["map_mean"].mean().reindex(ids)
    measured = m[m["map_source"] == "measured"].groupby("encounter_id").size()
    out["pct_hours_measured_map"] = (measured.reindex(ids).fillna(0) * 100 / end_h)
    n = hourly_nee[(hourly_nee["hour_bin"] < end_h) & hourly_nee["encounter_id"].isin(ids)]
    gn = n.groupby("encounter_id")["nee"]
    out["mean_nee"] = gn.mean().reindex(ids)
    out["any_vasopressor"] = gn.apply(lambda s: float((s > 0).any())).reindex(ids)
    no_map = out["map_hours"] == 0
    out.loc[no_map, ["hypotension_burden_pct", "mean_map"]] = np.nan
    return out


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson score interval for a proportion (original figures/hypotension_option_B.py)."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = successes / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) + z ** 2 / (4 * n)) / n)) / denom
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))   # floats: '0.0', not '0'


def burden_table(burden_pct: pd.Series, survived: pd.Series, threshold: float = 65) -> pd.DataFrame:
    """Survival to discharge by hypotension-burden bin (07d; threshold = config hypotension_threshold_mmhg, named in
    the first column). A bin shows its survival only with >= 11 survivors AND >= 11 deaths (n x proportion would
    otherwise reveal a small count); a bin with fewer than 11 patients is hidden. Bins are kept, never merged."""
    label = f"% of hours with MAP < {threshold:g} mmHg (0–72 h)"
    bins = pd.cut(burden_pct, bins=BURDEN_BINS, labels=BURDEN_LABELS, include_lowest=True)
    rows = []
    for lab in BURDEN_LABELS:
        s = survived[bins == lab].astype(bool)
        n, k = len(s), int(s.sum())
        p, lo, hi = wilson_ci(k, n)
        show = k >= MIN_CELL and n - k >= MIN_CELL
        rows.append({label: lab, "Patients": fmt_count(n),
                     "Survival to discharge (%)": round(100 * p, 1) if show else ("—" if n else ""),
                     "95% CI low (%)": round(100 * lo, 1) if show else ("—" if n else ""),
                     "95% CI high (%)": round(100 * hi, 1) if show else ("—" if n else "")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Landmark Cox models (07)
# ----------------------------------------------------------------------------------------------

BASE_COVARIATES = {"age_per10": "age (per 10 years)", "male": "male sex", "charlson": "Charlson score",
                   "pct_hours_measured_map": "% of hours with measured MAP"}
VASO_COVARIATE = {"any_vasopressor": "any vasopressor 0-L h"}


def exposures(landmark_h: int, threshold: float) -> dict[str, dict]:
    """The four exposures of one landmark: column, label, scale (HR per `scale` units), unit text,
    whether the model also adjusts for any vasopressor."""
    w = f"0–{landmark_h} h"
    return {
        "hypotension_burden_pct": {"label": f"Hypotension burden ({w})", "scale": 10.0,
                                   "unit": f"per 10 percentage points of hours with MAP < {threshold:g} mmHg",
                                   "adjust_vaso": True},
        "mean_map": {"label": f"Mean MAP ({w})", "scale": 10.0, "unit": "per 10 mmHg higher", "adjust_vaso": True},
        "mean_nee": {"label": f"Mean NEE ({w})", "scale": 0.1, "unit": "per 0.1 mcg/kg/min higher",
                     "adjust_vaso": False},
        "any_vasopressor": {"label": f"Any vasopressor ({w})", "scale": 1.0, "unit": "yes vs no", "adjust_vaso": False},
    }


MAX_ABS_LOG_HR = np.log(1000)   # |log HR| or a CI bound beyond this = a separated model (not fitted)


def fit_cox(d: pd.DataFrame, exposure: str, scale: float, covariates: list[str], min_events_per_term: int):
    """Cox model of lm_time_h / lm_event on exposure (divided by scale) + covariates, complete cases.

    Returns (complete-case data with every column, fitted CoxPHFitter or None, note, model terms).
    A covariate that is constant in the complete cases is left out of the model; a constant exposure
    means 'not fitted'. A fit that fails to converge, or whose exposure HR or 95% CI is not finite or
    beyond 1/1000-1000 (complete separation, e.g. no deaths among the unexposed), is also 'not fitted'.
    """
    import warnings

    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError, ConvergenceWarning

    m = d[["lm_time_h", "lm_event", exposure, *covariates]].dropna().astype(float)
    m[exposure] = m[exposure] / scale
    terms = [c for c in (exposure, *covariates) if m[c].nunique() > 1]
    events = int(m["lm_event"].sum())
    need = min_events_per_term * max(len(terms), 1)
    if len(m) < MIN_CELL:                     # checked first: with no complete case every column looks constant
        return m, None, f"not fitted: fewer than {MIN_CELL} patients have every value the model needs", terms
    if exposure not in terms:
        return m, None, "not fitted: the exposure is the same for every patient", terms
    if events < need or events < MIN_CELL:
        return m, None, f"not fitted: needs >= {max(need, MIN_CELL)} deaths", terms
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        try:
            cph = CoxPHFitter().fit(m[["lm_time_h", "lm_event", *terms]], "lm_time_h", "lm_event")
        except ConvergenceError:
            return m, None, "not fitted: did not converge", terms
    s = cph.summary.loc[exposure]
    bounds = np.array([s["coef"], s["coef lower 95%"], s["coef upper 95%"]], float)
    # lifelines' Newton-Raphson warnings (not its pre-fit low-variance notes, which the bounds check covers)
    failed = [w for w in caught if issubclass(w.category, ConvergenceWarning)
              and any(t in str(w.message) for t in ("failed to converge", "suspiciously close to 0",
                                                     "norm(delta) is still high"))]
    if failed or not np.isfinite(bounds).all() or (np.abs(bounds) > MAX_ABS_LOG_HR).any():
        return m, None, "not fitted: model did not converge (separation, e.g. no deaths in one group)", terms
    return m, cph, "", terms


def cox_rows(data: pd.DataFrame, landmark_h: int, threshold: float, min_events_per_term: int,
             extra: dict[str, str] | None = None) -> list[dict]:
    """One row per exposure for this landmark: patients, deaths, exposure summary, HR and 95% CI.
    extra (column -> label): covariates added to every model (notebook 09's severity-adjusted 09n: non-
    cardiovascular SOFA and first lactate on day 1); None gives 07b's models."""
    rows = []
    extra = dict(extra or {})
    labels = {**BASE_COVARIATES, **VASO_COVARIATE, **extra}
    for col, e in exposures(landmark_h, threshold).items():
        covs = list(BASE_COVARIATES) + (list(VASO_COVARIATE) if e["adjust_vaso"] else []) + list(extra)
        m, cph, note, terms = fit_cox(data, col, e["scale"], covs, min_events_per_term)
        x = m[col] * e["scale"]                      # the exposure in every complete case (constant too)
        if col == "any_vasopressor":
            summary = fmt_n_pct(int(x.sum()), len(m)) if len(m) else ""
        else:
            summary = fmt_median_iqr(x, 2 if col == "mean_nee" else 1)
        row = {"Landmark (h)": landmark_h, "Exposure": e["label"], "Unit": e["unit"],
               "Patients": fmt_count(len(m)), "Deaths": fmt_count(int(m["lm_event"].sum())),
               "Exposure in these patients": summary}
        if cph is None:
            row["Note"] = note
        else:
            s = cph.summary.loc[col]
            row.update({"HR": round(float(np.exp(s["coef"])), 3),
                        "95% CI low": round(float(s["exp(coef) lower 95%"]), 3),
                        "95% CI high": round(float(s["exp(coef) upper 95%"]), 3),
                        "p-value": fmt_p(s["p"]),
                        # full precision for pooling (the rounded CI loses digits near HR = 1)
                        "log HR": round(float(s["coef"]), 6), "SE of log HR": round(float(s["se(coef)"]), 6),
                        "Adjusted for": ", ".join(labels[c] for c in terms if c != col).replace("0-L h", f"0–{landmark_h} h"),
                        "Note": "exploratory association"})
        rows.append(row)
    return rows
