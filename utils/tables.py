"""Table 1, discharge disposition and hourly summaries (notebooks 04 and 06).

Ported unchanged from the original pipeline (python/04_table1_table2.py and
python/06_descriptive_summaries.py, 2026-11-05), including their small-cell rules, which the PI
reviewed (docs known_issues #14):
  * counts under 11 are hidden; categories are never merged;
  * extra cells are hidden when a small count could be worked out from totals (binary rows: the
    complement; race / ethnicity and disposition: the levels add up to the column total);
  * ONE mark for every hidden cell (an em dash), so readers cannot tell which hidden counts are small;
  * hidden disposition rows are listed alphabetically (their size order would leak).
The kit also runs its complementary-suppression engine (utils/disclosure_specs.py) over these tables
(together with the other shared tables if protect_across_tables is set), and the D2 audit re-checks the files.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats

from utils.outputs import fmt_p   # '<0.001', not '0.000' (buddy test 2026-12-12)

COMORBIDITY_VARS = [
    ("hypertension", "Hypertension"), ("diabetes_any", "Diabetes mellitus"),
    ("hyperlipidemia", "Hyperlipidemia"), ("cad", "Coronary artery disease"),
    ("afib", "Atrial fibrillation"), ("chf", "Heart failure"),
]
MISSING = "Missing"
# Race/ethnicity reference = the largest category at this site, never one of these catch-all levels
# (at some sites "Unknown" is the largest race category).
NON_REFERENCE_LEVELS = {"Unknown", "Other", MISSING}
REFERENCE_LABEL = " (reference)"   # build_table1 writes the reference level as "<level> (reference)"
SMALL_CELL = 11
HIDDEN = "—"  # one mark for every hidden cell (see suppress_small_cells)
COUNT_COLS = ["Overall", "Survivors", "NonSurvivors"]
# Sections whose levels split the cohort, so a column's levels add up to its N
PARTITION_SECTIONS = {"Race, n (%)", "Ethnicity, n (%)"}
WINDOW_HOURS = 72


def cont_stats(df, col, group_col="survived_to_discharge"):
    g0 = df.loc[df[group_col] == False, col]
    g1 = df.loc[df[group_col] == True, col]
    p = stats.ttest_ind(g0, g1, equal_var=False, nan_policy="omit").pvalue
    return (f"{df[col].mean():.1f} ({df[col].std():.1f})",
            f"{g1.mean():.1f} ({g1.std():.1f})",
            f"{g0.mean():.1f} ({g0.std():.1f})", p)


def cont_stats_precise(df, col, group_col="survived_to_discharge", decimals=2):
    g0 = df.loc[df[group_col] == False, col]
    g1 = df.loc[df[group_col] == True, col]
    p = stats.ttest_ind(g0, g1, equal_var=False, nan_policy="omit").pvalue
    fmt = f"{{:.{decimals}f}} ({{:.{decimals}f}})"
    return (fmt.format(df[col].mean(), df[col].std()),
            fmt.format(g1.mean(), g1.std()),
            fmt.format(g0.mean(), g0.std()), p)


def binary_stats(df, col, group_col="survived_to_discharge"):
    g0 = df.loc[df[group_col] == False, col]
    g1 = df.loc[df[group_col] == True, col]
    table = pd.crosstab(df[col], df[group_col])
    chi2, p, _, _ = stats.chi2_contingency(table)
    return (f"{int(df[col].sum())} ({100*df[col].mean():.1f}%)",
            f"{int(g1.sum())} ({100*g1.mean():.1f}%)",
            f"{int(g0.sum())} ({100*g0.mean():.1f}%)", p)


def cat_level_stats(df, col, level, group_col="survived_to_discharge"):
    tmp = df.assign(_flag=(df[col] == level).astype(int))
    return binary_stats(tmp, "_flag", group_col)


def cat_level_vs_reference(df, col, level, reference_level, group_col="survived_to_discharge"):
    """P-value from a reference-only comparison (excludes other categories),
    but percentages reported as share of the FULL column (all survivors /
    all non-survivors), consistent with every other row in the table."""
    subset = df[df[col].isin([level, reference_level])]
    n_overall = (df[col] == level).sum()
    pct_overall = 100 * n_overall / len(df)
    n_surv_total = int((df[group_col] == True).sum())
    n_non_total = int((df[group_col] == False).sum())
    n1 = int(((df[group_col] == True) & (df[col] == level)).sum())
    n0 = int(((df[group_col] == False) & (df[col] == level)).sum())
    pct1 = 100 * n1 / n_surv_total if n_surv_total else 0
    pct0 = 100 * n0 / n_non_total if n_non_total else 0
    table = pd.crosstab(subset[col], subset[group_col])
    chi2, p, _, _ = stats.chi2_contingency(table)
    return (f"{n_overall} ({pct_overall:.1f}%)", f"{n1} ({pct1:.1f}%)", f"{n0} ({pct0:.1f}%)", p)


def pick_reference(series):
    """Largest category, ignoring missing values and NON_REFERENCE_LEVELS."""
    counts = series.dropna().value_counts()
    counts = counts[~counts.index.isin(NON_REFERENCE_LEVELS)]
    if counts.empty:
        raise ValueError(f"No eligible reference category in {series.name!r}")
    return counts.index[0]


def build_table1(cohort):
    """Table 1 by survival to discharge (the original layout and formats, unchanged).
    Kit change: a missing race / ethnicity is shown as its own level "Missing" (only when there
    is any), so the levels of each block add up to N and the suppression check is complete."""
    cohort = cohort.assign(race_category=cohort["race_category"].fillna(MISSING),
                           ethnicity_category=cohort["ethnicity_category"].fillna(MISSING))
    rows = []
    n_total = len(cohort)
    n_surv = int(cohort["survived_to_discharge"].sum())
    n_non = int((~cohort["survived_to_discharge"]).sum())
    rows.append(["N", "", str(n_total), str(n_surv), str(n_non), ""])

    # Never divide by 0: with no survivor or no death, notebook 04 writes no Table 1 (it stops on this error); with
    # 1-10 in a group it hides both outcome columns. So a written Table 1 has 1 or more in each group (the audit
    # knows it: disclosure_specs.spec_04).
    if not (n_surv and n_non):
        raise ValueError("Table 1 needs at least one survivor and one non-survivor.")
    n_died = n_non
    pct_died = 100 * n_died / n_total
    rows.append(["Mortality, n (%)", "", f"{n_died} ({pct_died:.1f}%)", "", "", ""])

    m = cont_stats(cohort, "age_at_admission")
    rows.append(["Age, mean (SD)", "", m[0], m[1], m[2], fmt_p(m[3])])

    rows.append(["Sex, n (%)", "", "", "", "", ""])
    s = cat_level_stats(cohort, "sex_category", "Female")
    rows.append(["", "Female", s[0], s[1], s[2], fmt_p(s[3])])

    rows.append(["Race, n (%)", "", "", "", "", ""])
    race_reference = pick_reference(cohort["race_category"])
    print(f"Race reference category (largest at this site): {race_reference}")
    n_surv_total, n_non_total = n_surv, n_non
    race_ref_n = (cohort["race_category"] == race_reference).sum()
    race_ref_pct = 100 * race_ref_n / len(cohort)
    race_ref_surv = cohort[(cohort["race_category"] == race_reference) & (cohort["survived_to_discharge"] == True)].shape[0]
    race_ref_non = cohort[(cohort["race_category"] == race_reference) & (cohort["survived_to_discharge"] == False)].shape[0]
    rows.append(["", f"{race_reference} (reference)", f"{race_ref_n} ({race_ref_pct:.1f}%)",
                 f"{race_ref_surv} ({100*race_ref_surv/n_surv_total:.1f}%)",
                 f"{race_ref_non} ({100*race_ref_non/n_non_total:.1f}%)", ""])
    for lvl in sorted(cohort["race_category"].dropna().unique()):
        if lvl == race_reference:
            continue
        s = cat_level_vs_reference(cohort, "race_category", lvl, race_reference)
        rows.append(["", lvl, s[0], s[1], s[2], fmt_p(s[3])])

    rows.append(["Ethnicity, n (%)", "", "", "", "", ""])
    eth_reference = pick_reference(cohort["ethnicity_category"])
    print(f"Ethnicity reference category (largest at this site): {eth_reference}")
    ref_n = (cohort["ethnicity_category"] == eth_reference).sum()
    ref_pct = 100 * ref_n / len(cohort)
    ref_surv = cohort[(cohort["ethnicity_category"] == eth_reference) & (cohort["survived_to_discharge"] == True)].shape[0]
    ref_non = cohort[(cohort["ethnicity_category"] == eth_reference) & (cohort["survived_to_discharge"] == False)].shape[0]
    rows.append(["", f"{eth_reference} (reference)", f"{ref_n} ({ref_pct:.1f}%)",
                 f"{ref_surv} ({100*ref_surv/n_surv_total:.1f}%)",
                 f"{ref_non} ({100*ref_non/n_non_total:.1f}%)", ""])
    for lvl in sorted(cohort["ethnicity_category"].dropna().unique()):
        if lvl == eth_reference:
            continue
        s = cat_level_vs_reference(cohort, "ethnicity_category", lvl, eth_reference)
        rows.append(["", lvl, s[0], s[1], s[2], fmt_p(s[3])])

    m = cont_stats(cohort, "comorbidity_score_manual")
    rows.append(["Charlson comorbidity score, mean (SD)", "", m[0], m[1], m[2], fmt_p(m[3])])

    rows.append(["Comorbidities, n (%)", "", "", "", "", ""])
    for col, label in COMORBIDITY_VARS:
        s = binary_stats(cohort, col)
        rows.append(["", label, s[0], s[1], s[2], fmt_p(s[3])])

    rows.append(["Vasopressor exposure, mean (SD)", "", "", "", "", ""])
    m = cont_stats_precise(cohort, "mean_nee_72h", decimals=2)
    rows.append(["", "Mean NEE, first 72h (mcg/kg/min)", m[0], m[1], m[2], fmt_p(m[3])])
    m = cont_stats_precise(cohort, "peak_nee_72h", decimals=2)
    rows.append(["", "Peak NEE, first 72h (mcg/kg/min)", m[0], m[1], m[2], fmt_p(m[3])])

    return pd.DataFrame(rows, columns=["Variable", "Level", "Overall", "Survivors", "NonSurvivors", "PValue"])


def parse_count(cell):
    """The n from an 'n (p%)' cell, or None for any other kind of cell."""
    m = re.fullmatch(r"(\d+) \(\d+\.\d%\)", str(cell))
    return int(m.group(1)) if m else None


def suppress_small_cells(table):
    """Hide counts under SMALL_CELL so that none can be read or worked out.

    1. A count under 11 is hidden (the % would reveal it, so it goes too).
    2. A row with any hidden cell is hidden entirely, because
       Overall = Survivors + NonSurvivors. Its P value is dropped.
    3. Binary rows (sex, comorbidities): a row is also hidden when the
       complement (column N - n) is under 11.
    4. Race/ethnicity: levels add up to the column N, so in each column the
       hidden cells must total 11 or more. If not, the next-smallest cell is
       hidden too, then step 2 runs again, until nothing changes.
    Every hidden cell shows the same mark (HIDDEN, an em dash). A separate
    '<11' mark would tell readers that the other hidden cells are 11 or more,
    which narrows the range of the small ones.
    Returns the suppressed table and the number of rows touched.
    """
    t = table.copy()
    n_row = t[t["Variable"] == "N"].iloc[0]
    totals = {c: int(n_row[c]) for c in COUNT_COLS}
    section = t["Variable"].where(t["Variable"] != "").ffill()
    counts = {c: t[c].map(parse_count) for c in COUNT_COLS}
    is_count_row = (t["Variable"] == "") & counts["Overall"].notna()

    primary = pd.DataFrame({c: is_count_row & (counts[c] < SMALL_CELL) for c in COUNT_COLS})
    masked = primary.copy()

    for i in t.index[is_count_row & ~section.isin(PARTITION_SECTIONS)]:
        if any(counts[c][i] < SMALL_CELL or totals[c] - counts[c][i] < SMALL_CELL for c in COUNT_COLS):
            masked.loc[i, :] = True

    for sec in PARTITION_SECTIONS:
        idx = t.index[is_count_row & (section == sec)]
        changed = True
        while changed:
            changed = False
            for i in idx:
                if masked.loc[i].any() and not masked.loc[i].all():
                    masked.loc[i, :] = True
                    changed = True
            for c in COUNT_COLS:
                hidden = masked.loc[idx, c]
                if not hidden.any():
                    continue
                shown = counts[c][idx][~hidden]
                if totals[c] - shown.sum() < SMALL_CELL and not shown.empty:
                    masked.loc[shown.idxmin(), c] = True
                    changed = True

    for c in COUNT_COLS:
        t.loc[masked[c], c] = HIDDEN
    row_masked = masked.any(axis=1)
    t.loc[row_masked & (t["PValue"] != ""), "PValue"] = HIDDEN
    return t, int(row_masked.sum())


def hourly_summary(df, value_col, cohort):
    df = df.merge(cohort[["encounter_id", "survived_to_discharge"]],
                  on="encounter_id", how="inner")
    df = df[df["hour_bin"] < WINDOW_HOURS]
    out = (df.groupby(["survived_to_discharge", "hour_bin"])[value_col]
             .agg(mean="mean", sd="std", n="count").reset_index())
    out["sem"] = out["sd"] / np.sqrt(out["n"])
    # Hours with fewer than 11 patients in a group: no mean, n hidden
    small = out["n"] < SMALL_CELL
    out.loc[small, ["mean", "sem"]] = np.nan
    out["n"] = out["n"].astype(object)
    out.loc[small, "n"] = HIDDEN   # one mark rule
    return out[["hour_bin", "survived_to_discharge", "mean", "sem", "n"]]


def disposition_table(categories):
    """Discharge disposition counts with small-cell suppression.

    Categories are never merged (another site may have enough patients to
    show them). A count under 11 is hidden. If the hidden counts would add up
    to fewer than 11 (so they could be worked out from the total), the
    smallest shown category is hidden too. Every hidden cell, n and %, shows
    the same mark (an em dash), so readers cannot tell which hidden counts
    are under 11. Rows: shown categories largest first, then hidden
    categories in alphabetical order (their size order would leak), then Total.
    """
    counts = categories.fillna("Missing").value_counts().rename_axis("discharge_category").reset_index(name="n")
    total = int(counts["n"].sum())
    hidden = counts["n"] < SMALL_CELL
    while hidden.any() and (~hidden).any() and total - counts.loc[~hidden, "n"].sum() < SMALL_CELL:
        hidden[counts.loc[~hidden, "n"].idxmin()] = True
    counts["hidden"] = hidden
    counts = pd.concat([counts[~hidden], counts[hidden].sort_values("discharge_category")], ignore_index=True)
    table = pd.DataFrame({
        "discharge_category": counts["discharge_category"],
        "n": ["—" if h else f"{n:,}" for n, h in zip(counts["n"], counts["hidden"])],
        "pct": ["—" if h else f"{100 * n / total:.1f}" for n, h in zip(counts["n"], counts["hidden"])],
    })
    table.loc[len(table)] = ["Total", f"{total:,}", "100.0"]
    return table


def hide_whole_rows(table):
    """After complementary suppression: a count row with any hidden cell is hidden whole, with its
    P value (the original rule in suppress_small_cells, applied again to cells the engine hid).
    Kit addition (PHI audit, 2026-12-13): when the reference row of a race / ethnicity block is hidden, every P of
    the block goes too, since each compares a level with the reference and would help work out its hidden counts.
    Hiding more cells never lets a reader work out more, so this is always safe."""
    t = table.copy()
    is_count_row = (t["Variable"].fillna("") == "") & t["Overall"].astype(str).str.match(rf"^(\d+ \(|{HIDDEN}$)")
    hit = is_count_row & (t[COUNT_COLS] == HIDDEN).any(axis=1)
    t.loc[hit, COUNT_COLS] = HIDDEN
    t.loc[hit & (t["PValue"] != ""), "PValue"] = HIDDEN
    variable = t["Variable"].fillna("")
    section = variable.where(variable != "").ffill()
    is_reference = t["Level"].fillna("").astype(str).str.endswith(REFERENCE_LABEL)
    for sec in PARTITION_SECTIONS:
        block = is_count_row & (section == sec)
        if (block & is_reference & hit).any():
            t.loc[block & ~is_reference, "PValue"] = HIDDEN
    return t


def hourly_table(df, value_col, cohort, digits):
    """hourly_summary() with the kit's column names (06a / 06b; read by figures.trajectory_figure).

    Kit change: no per-hour patient count. In 06b (NEE over in-hospital hours) the count at hour h is
    the patients still in hospital, so the drop from one hour to the next is the exact number of
    deaths and discharges in that hour, and the count at hour L - 1 rebuilds the 07a landmark groups.
    The mean is still left blank for an hour with fewer than 11 patients in a group."""
    out = hourly_summary(df, value_col, cohort)
    return pd.DataFrame({
        "Hour since time zero": out["hour_bin"].astype(int),
        "Group": np.where(out["survived_to_discharge"].astype(bool), "Survivors", "Non-survivors"),
        "Mean": out["mean"].round(digits),
        "SEM": out["sem"].round(digits),
    }).sort_values(["Group", "Hour since time zero"], ascending=[False, True]).reset_index(drop=True)


def disposition_shared(categories):
    """disposition_table() with the kit's column names (06c; read by figures.disposition_figure)."""
    return disposition_table(categories).rename(columns={"discharge_category": "Discharge category",
                                                         "n": "Patients", "pct": "%"})
