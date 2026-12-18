"""Coordinating center: combine the aggregate outputs that sites send back (coordinating_center/).

Only reads the shared CSVs (every count 0 or >= 11); never sees patient-level data.

    load_sites         site folder -> {output code ("01b", "07b", ...) -> table}
    inventory          which sites sent which files, and their cohort size
    meta_rows          per-site log HR + SE from the published 95% CI, ready for meta_analysis
    meta_analysis      random-effects meta-analysis: REML tau^2, Hartung-Knapp(-Sidik-Jonkman) CI
    pool_hrs           meta_analysis per analysis (07b: landmark x exposure)

Meta-analysis. Hazard ratios are on the log scale. 07b carries 'log HR' and 'SE of log HR' at full
precision, and those are used; for a table without them, SE = (log hi - log lo) / (2 x 1.96) from
the site's 95% Wald CI (exactly symmetric on that scale for Cox models). 07b's HRs are in the same units
at every site (per 10 points of hypotension burden, per 10 mmHg, per 0.1 mcg/kg/min, yes vs no), and
an analysis is pooled only across sites whose row labels match exactly (same landmark, exposure and
unit). With few sites the Hartung-Knapp interval is wide by design (t with k - 1 df); the q factor is
floored at 1 so the interval is never narrower than the standard random-effects one.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

CODE = re.compile(r"^(?P<prefix>[A-Za-z0-9]+)_(?P<code>(?:\d{2}|D\d)[a-z]?)_")
Z = stats.norm.ppf(0.975)
COUNTS = ("Patients", "Deaths")   # count columns carried from a site's hazard-ratio table



def to_number(v) -> float:
    """'1,234' -> 1234.0; 'suppressed (n<11)', '', None -> nan."""
    s = str(v).replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


# ----------------------------------------------------------------------------------------------
# Reading what sites sent
# ----------------------------------------------------------------------------------------------

def load_site(folder: Path) -> dict[str, pd.DataFrame]:
    """Every shared CSV under a site's folder (any subfolder layout), keyed by output code. A folder with files of
    two site prefixes (e.g. an older run under the template's 'SITE') stops: which file of a code is the site's
    own cannot be told (buddy test 2026-12-12; D2 fails on it too)."""
    out, prefixes = {}, set()
    for f in sorted(Path(folder).rglob("*.csv")):
        m = CODE.match(f.name)
        if m:
            prefixes.add(m["prefix"])
            out.setdefault(m["code"], pd.read_csv(f, keep_default_na=True))
    if len(prefixes) > 1:
        raise ValueError(f"{Path(folder).name}: shared files of {len(prefixes)} site prefixes ({', '.join(sorted(prefixes))}). "
                         "Ask the site for one complete run (D2 must pass on it).")
    return out


def unreadable_sites(root: Path) -> list[str]:
    """Site folders that hold CSV files but none named <SITE>_<code>_... (e.g. renamed files or a
    lower-case site code): they would otherwise drop out of the pooling without a word."""
    root = Path(root)
    if not root.is_dir():
        return []
    return [d.name for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))
            if any(d.rglob("*.csv")) and not load_site(d)]


def load_sites(root: Path) -> dict[str, dict[str, pd.DataFrame]]:
    """{site name (folder name) -> {code -> table}} for every folder in root that holds CSVs."""
    root = Path(root)
    sites = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        tables = load_site(d)
        if tables:
            sites[d.name] = tables
    return sites


def time_zero_of(t: dict[str, pd.DataFrame]) -> str:
    """The site's time-zero rule as run: the full text of 01d's "Time zero" row (it names the rule and the
    vital-sign look-back, so ED arrival with and without the look-back differ); '—' without 01d (a kit
    older than 2026-12-11: ICU admission). Sites with different time zeros must not be pooled."""
    d = t.get("01d")
    if d is None or not {"Measure", "Value"} <= set(d.columns):
        return "—"
    row = d[d["Measure"].astype(str).str.strip() == "Time zero"]
    return str(row["Value"].iloc[0]).strip() if len(row) else "—"


def check_same_time_zero(inventory: pd.DataFrame) -> None:
    """Stop when the sites ran different time zeros: their windows, landmarks and survival times start at
    different moments, so their hazard ratios must not be pooled (code review 2026-12-12)."""
    if len(inventory) and inventory["Time zero (01d)"].nunique() > 1:
        groups = inventory.groupby("Time zero (01d)")["Site"].apply(lambda s: ", ".join(s)).to_dict()
        raise ValueError("The sites ran different time zeros ('—' = a kit before 2026-12-11, time zero ICU "
                         "admission); pool only sites with the same one. Move the others out of "
                         "coordinating_center/site_outputs/ and run again. Sites by time zero: " + repr(groups))


def arrest_rule_of(t: dict[str, pd.DataFrame]) -> str:
    """The site's cohort step-2 arrest-code rule as run (config arrest_poa_rule, 2026-12-12): 'present on admission'
    when 01a's "Arrest code present on admission" row says required, else 'any arrest code' (also a kit before
    2026-12-12, which had no such row and counted any arrest code)."""
    a = t.get("01a")
    if a is not None and {"Item", "Definition"} <= set(a.columns):
        row = a[a["Item"].astype(str).str.strip() == "Arrest code present on admission"]
        if len(row) and str(row["Definition"].iloc[0]).strip().startswith("required"):
            return "present on admission"
    return "any arrest code"


def check_same_arrest_rule(inventory: pd.DataFrame) -> None:
    """Stop when the sites counted different arrest codes at cohort step 2 (any code vs present on admission
    only): their cohorts differ, so their results must not be pooled."""
    if len(inventory) and inventory["Arrest codes (01a)"].nunique() > 1:
        groups = inventory.groupby("Arrest codes (01a)")["Site"].apply(lambda s: ", ".join(s)).to_dict()
        raise ValueError("The sites ran different cohort rules for the arrest code (config arrest_poa_rule); pool "
                         "only sites with the same one. Move the others out of coordinating_center/site_outputs/ "
                         "and run again. Sites by rule: " + repr(groups))


def inventory(sites: dict[str, dict[str, pd.DataFrame]], codes: list[str]) -> pd.DataFrame:
    """One row per site: cohort size (01b), time zero as run (01d), the arrest-code rule (01a) and which of
    the expected files are present."""
    rows = []
    for site, t in sites.items():
        n = to_number(t["01b"].iloc[-1]["Encounters"]) if "01b" in t else np.nan
        rows.append({"Site": site, "Cohort (01b)": n, "Time zero (01d)": time_zero_of(t),
                     "Arrest codes (01a)": arrest_rule_of(t), **{c: "✔" if c in t else "—" for c in codes}})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Hazard ratios
# ----------------------------------------------------------------------------------------------

def meta_rows(sites: dict[str, dict[str, pd.DataFrame]], code: str, keys: list[str], hr: str,
              lo: str | None = None, hi: str | None = None) -> pd.DataFrame:
    """Per site and analysis (rows identified by `keys` columns): log HR and SE from the 95% CI.
    Rows a site could not fit (blank HR) are dropped. The count columns (Patients, Events, Deaths)
    and 'Adjusted for' are carried along when the table has them."""
    if lo is None:
        lo = "95% CI low" if hr == "HR" else f"{hr}, 95% CI low"
    if hi is None:
        hi = "95% CI high" if hr == "HR" else f"{hr}, 95% CI high"
    parts = []
    for site, t in sites.items():
        if code not in t:
            continue
        d = t[code]
        if not {hr, lo, hi, *keys} <= set(d.columns):
            continue
        v = d[keys + [c for c in (*COUNTS, "Adjusted for") if c in d]].copy()
        v["site"] = site
        est, l, h = (d[c].map(to_number) for c in (hr, lo, hi))
        v["hr"], v["lo"], v["hi"] = est, l, h
        v["log_hr"] = np.log(est)
        v["se"] = (np.log(h) - np.log(l)) / (2 * Z)
        if hr == "HR" and {"log HR", "SE of log HR"} <= set(d.columns):   # full precision when the site sent it
            exact_lhr, exact_se = d["log HR"].map(to_number), d["SE of log HR"].map(to_number)
            use = exact_lhr.notna() & exact_se.notna() & est.notna()
            v.loc[use, "log_hr"], v.loc[use, "se"] = exact_lhr[use], exact_se[use]
        parts.append(v[np.isfinite(v["log_hr"]) & np.isfinite(v["se"]) & (v["se"] > 0)])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def meta_analysis(y, se) -> dict:
    """Random-effects meta-analysis of estimates y (log HR) with standard errors se.

    tau^2 by restricted maximum likelihood; 95% CI by Hartung-Knapp-Sidik-Jonkman with t(k-1) and
    the q factor floored at 1; 95% prediction interval with t(k-2) (k >= 3). k = 1 returns the site."""
    y, se = np.asarray(y, float), np.asarray(se, float)
    k = len(y)
    if k == 0:
        return {"k": 0}
    v = se ** 2
    if k == 1:
        return {"k": 1, "est": y[0], "se": se[0], "lo": y[0] - Z * se[0], "hi": y[0] + Z * se[0],
                "tau2": np.nan, "i2": np.nan, "q_p": np.nan, "pi_lo": np.nan, "pi_hi": np.nan}

    def neg_reml(t2):
        w = 1 / (v + t2)
        mu = np.sum(w * y) / np.sum(w)
        return 0.5 * (np.sum(np.log(v + t2)) + np.log(np.sum(w)) + np.sum(w * (y - mu) ** 2))

    t2 = optimize.minimize_scalar(neg_reml, bounds=(0, max(10 * np.var(y) + 10 * v.max(), 1e-8)),
                                  method="bounded", options={"xatol": 1e-10}).x
    if neg_reml(0.0) <= neg_reml(t2):   # the maximum is on the boundary: no between-site variance
        t2 = 0.0
    w = 1 / (v + t2)
    mu = np.sum(w * y) / np.sum(w)
    q_hk = max(1.0, np.sum(w * (y - mu) ** 2) / (k - 1))
    se_mu = np.sqrt(q_hk / np.sum(w))
    tq = stats.t.ppf(0.975, k - 1)
    w0 = 1 / v                                                    # Cochran's Q and I^2 (fixed-effect weights)
    mu0 = np.sum(w0 * y) / np.sum(w0)
    Q = np.sum(w0 * (y - mu0) ** 2)
    i2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    pi = (stats.t.ppf(0.975, k - 2) * np.sqrt(t2 + se_mu ** 2)) if k >= 3 else np.nan
    return {"k": k, "est": mu, "se": se_mu, "lo": mu - tq * se_mu, "hi": mu + tq * se_mu, "tau2": t2,
            "i2": i2, "q_p": float(stats.chi2.sf(Q, k - 1)), "pi_lo": mu - pi, "pi_hi": mu + pi}


def _total(g: pd.DataFrame, col: str):
    """Sum of a count column over the sites, or blank when a site hid its count (a partial sum would
    understate the total)."""
    x = g[col].map(to_number)
    return int(x.sum()) if x.notna().all() else pd.NA


def pool_hrs(rows: pd.DataFrame, keys: list[str], min_sites: int = 1) -> pd.DataFrame:
    """Meta-analysis per analysis (groups of `keys`), reported on the HR scale. Analyses shown by
    fewer than `min_sites` sites are left out. Patients / Events are the sums over the sites (blank if
    a site hid its count); 'Adjusted for' says whether the sites adjusted for the same variables."""
    out = []
    for key, g in rows.groupby(keys, sort=False):
        if g["site"].nunique() < min_sites:
            continue
        m = meta_analysis(g["log_hr"], g["se"])
        key = key if isinstance(key, tuple) else (key,)
        counts = {c: _total(g, c) for c in COUNTS if c in g}
        adjusted = {}
        if "Adjusted for" in g:
            _a = g["Adjusted for"].dropna().unique()
            adjusted["Adjusted for"] = _a[0] if len(_a) == 1 else "differs by site (see the per-site table)"
        out.append({**dict(zip(keys, key)), "Sites": m["k"], **counts,
                    "Pooled HR": round(float(np.exp(m["est"])), 3),
                    "95% CI low": round(float(np.exp(m["lo"])), 3), "95% CI high": round(float(np.exp(m["hi"])), 3),
                    "95% prediction low": round(float(np.exp(m["pi_lo"])), 3) if np.isfinite(m["pi_lo"]) else np.nan,
                    "95% prediction high": round(float(np.exp(m["pi_hi"])), 3) if np.isfinite(m["pi_hi"]) else np.nan,
                    "tau²": round(float(m["tau2"]), 4) if np.isfinite(m["tau2"]) else np.nan,
                    "I² (%)": round(100 * float(m["i2"]), 1) if np.isfinite(m["i2"]) else np.nan,
                    "Heterogeneity p": round(float(m["q_p"]), 3) if np.isfinite(m["q_p"]) else np.nan,
                    **adjusted,
                    "Method": "single site" if m["k"] == 1 else "random effects, REML τ², Hartung–Knapp CI"})
    res = pd.DataFrame(out)
    for c in COUNTS:
        if c in res:
            res[c] = res[c].astype("Int64")
    return res
