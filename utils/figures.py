"""Every figure of the kit, in the original matplotlib style (user decision 2026-12-10).

Ported from the original figure scripts (figures/*.py, 2026-11-05). What changed:
  * each function takes a PROTECTED shared table (never patient-level data), so a figure can show
    nothing the tables do not; hidden counts appear as "—" exactly as in the tables;
  * the flow diagram takes any number of steps (the CONSORT gained an "Age < 18" row, open item D);
  * definitions are written on the figures (captions), so a figure explains itself;
  * new: the forest plot of the landmark Cox models (07).
Colours: survivors black / solid / circles, non-survivors grey / dashed / squares (utils/theme.py).
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from utils import theme

HIDDEN = "—"
HIDDEN_CAPTION = ("—: hidden under the small-cell rule (fewer than 11 patients, or hidden so that a count under "
                  "11 cannot be worked out from the other numbers).")


def _wrap(text: str, width: int) -> str:
    # matplotlib does not wrap text itself, and a long line inflates the canvas under bbox_inches='tight'
    return "\n".join(textwrap.wrap(text, width=width))


def n_text(cell) -> str:
    """'n = 1,234' from a shared table cell ('1,234', 1234 or the hidden mark)."""
    s = str(cell).strip()
    return "n = —" if s in ("", HIDDEN, "nan") else f"n = {s}"


# ----------------------------------------------------------------------------------------------
# Flow diagrams (01c CONSORT, 05g subset to the survival analyses)
# ----------------------------------------------------------------------------------------------

def flow_diagram(main_steps: list[dict], excluded_steps: list[dict | None], caption: str = ""):
    """Main boxes down the left; excluded_steps[i] (or None) branches off between main i and i + 1.
    A step: {"title", "detail" (or None), "n" (text), "final" (bool)}. Long titles wrap."""
    fig_w, main_x, main_w, excl_x, excl_w = 7.5, 0.4, 3.4, 4.5, 2.8
    line = 0.17

    def prep(step, width):
        if not step:
            return None, 0
        title = _wrap(step["title"], width)
        # each line of the detail is wrapped on its own (several exclusions can share one box)
        detail = "\n".join(_wrap(part, width) for part in (step.get("detail") or "").split("\n") if part)
        blocks = [title] + ([detail] if detail else []) + ([step["n"]] if step.get("n") else [])
        lines = sum(b.count("\n") + 1 for b in blocks)
        return {**step, "title": title, "detail": detail}, 0.28 + line * lines + 0.12 * (len(blocks) - 1)

    mains = [prep(s, 42) for s in main_steps]
    excls = [prep(s, 34) for s in excluded_steps]
    gaps = [max(0.55, h + 0.35) for _, h in excls] + [0]
    cap_lines = _wrap(caption, 115).count("\n") + 1 if caption else 0
    fig_h = 0.15 + sum(h for _, h in mains) + sum(gaps[: len(main_steps) - 1]) + 0.15 + 0.14 * cap_lines
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes((0, 0, 1, 1))          # data units = inches, no margins
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    def box(x, top, w, h, step, final=False):
        bottom = top - h
        ax.add_patch(FancyBboxPatch((x, bottom), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    linewidth=1.4 if final else 1.0, edgecolor=theme.BLACK,
                                    facecolor=theme.FINAL_BOX_GREY if final else theme.WHITE, mutation_aspect=1))
        text = [(step["title"], {"fontsize": 9, "fontweight": "bold"})]
        if step.get("detail"):
            text.append((step["detail"], {"fontsize": 8, "style": "italic"}))
        if step.get("n"):
            text.append((step["n"], {"fontsize": 8}))
        y = top - 0.14
        for t, kw in text:
            ax.text(x + w / 2, y, t, ha="center", va="top", linespacing=1.25, **kw)
            y -= line * (t.count("\n") + 1) + 0.12
        return bottom

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=theme.BLACK, linewidth=0.9, mutation_scale=12,
                                    shrinkA=0, shrinkB=0))

    top = fig_h - 0.15
    for i, (step, h) in enumerate(mains):
        bottom = box(main_x, top, main_w, h, step, final=step.get("final", False))
        if i == len(mains) - 1:
            break
        next_top = bottom - gaps[i]
        cx = main_x + main_w / 2
        arrow(cx, bottom, cx, next_top)
        ex, eh = excls[i] if i < len(excls) else (None, 0)
        if ex:
            mid = (bottom + next_top) / 2
            box(excl_x, mid + eh / 2, excl_w, eh, ex)
            arrow(cx, mid, excl_x, mid)
        top = next_top
    if caption:
        ax.text(0.15, 0.1 + 0.14 * cap_lines, _wrap(caption, 115), ha="left", va="top", fontsize=7, style="italic")
    return fig


# ----------------------------------------------------------------------------------------------
# Table figures (04b Table 1, 06f discharge disposition)
# ----------------------------------------------------------------------------------------------

def _is_section_header(row) -> bool:
    return row["Variable"] != "" and row["Level"] == "" and row["Overall"] == ""


def table1_footnote(df: pd.DataFrame) -> str:
    section = df["Variable"].replace("", pd.NA).ffill()
    refs = {}
    for sec, lvl in zip(section, df["Level"]):
        if str(lvl).endswith(" (reference)"):
            refs[str(sec).split(",")[0].lower()] = str(lvl).removesuffix(" (reference)")
    parts = []
    if refs:
        parts.append("Race and ethnicity P values compare each category with the reference category ("
                     + "; ".join(f"{k}: {v}" for k, v in refs.items())
                     + "), the largest category at this site excluding Unknown, Other and Missing. Other P values: "
                       "Welch's t-test for means, chi-square test for proportions.")
    parts.append("Survivors = alive at hospital discharge. NEE = norepinephrine equivalent dose over the "
                 "in-hospital hours of the first 72 h after time zero.")
    if (df[["Overall", "Survivors", "NonSurvivors"]] == HIDDEN).any().any():
        parts.append(HIDDEN_CAPTION + " P values are not shown for these rows.")
    return " ".join(parts)


def table1_figure(df: pd.DataFrame):
    """Table 1 drawn from the protected 04a table (original figures/table1_figure.py layout)."""
    df = df.fillna("").astype(str)
    n_row = df[df["Variable"] == "N"].iloc[0]
    headers = ["Characteristic", f"Overall\n(N={n_row['Overall']})", f"Survivors\n(n={n_row['Survivors']})",
               f"Non-survivors\n(n={n_row['NonSurvivors']})", "P value"]
    rows = df[df["Variable"] != "N"].reset_index(drop=True)
    row_h, header_h, top_m, bottom_m = 0.32, 0.55, 0.3, 0.3
    foot = textwrap.wrap(table1_footnote(df), width=125)
    fig_w = 7.5
    fig_h = top_m + header_h + len(rows) * row_h + bottom_m + (0.15 + 0.13 * len(foot) if foot else 0)
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes((0, 0, 1, 1))          # data units = inches, no margins
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    col_x, align = [0.15, 3.6, 4.85, 6.1, 7.15], ["left", "center", "center", "center", "center"]
    y = fig_h - top_m
    ax.add_line(Line2D([0, fig_w], [y, y], color=theme.BLACK, linewidth=1.2))
    for cx, text, a in zip(col_x, headers, align):
        ax.text(cx, y - header_h / 2, text, ha=a, va="center", fontsize=9, fontweight="bold", linespacing=1.3)
    y -= header_h
    ax.add_line(Line2D([0, fig_w], [y, y], color=theme.BLACK, linewidth=0.8))
    for _, row in rows.iterrows():
        y -= row_h
        cy = y + row_h / 2
        if _is_section_header(row):
            ax.text(col_x[0], cy, row["Variable"], ha="left", va="center", fontsize=9, fontweight="bold")
            continue
        label = row["Variable"] if row["Variable"] != "" else row["Level"]
        ax.text(col_x[0] + (0.25 if row["Variable"] == "" else 0), cy, label, ha="left", va="center", fontsize=8.5)
        for cx, val in zip(col_x[1:4], [row["Overall"], row["Survivors"], row["NonSurvivors"]]):
            ax.text(cx, cy, val, ha="center", va="center", fontsize=8.5)
        p = row["PValue"]
        if p != "":
            try:
                p = "<0.001" if float(p) < 0.001 else f"{float(p):.3f}"
            except ValueError:
                pass
            ax.text(col_x[4], cy, p, ha="center", va="center", fontsize=8.5)
    ax.add_line(Line2D([0, fig_w], [y, y], color=theme.BLACK, linewidth=1.2))
    if foot:
        ax.text(col_x[0], y - 0.12, "\n".join(foot), ha="left", va="top", fontsize=7, style="italic")
    return fig


def disposition_figure(df: pd.DataFrame):
    """Discharge disposition drawn from the protected 06c table (rows pre-ordered, last row Total)."""
    df = df.fillna("").astype(str)
    total = df[df["Discharge category"] == "Total"].iloc[0]
    body = df[df["Discharge category"] != "Total"].reset_index(drop=True)
    hidden = (body[["Patients", "%"]] == HIDDEN).any().any()
    row_h, header_h, top_m, bottom_m = 0.32, 0.5, 0.3, 0.15
    fig_w = 5.5
    fig_h = top_m + header_h + (len(body) + 1) * row_h + bottom_m + (0.45 if hidden else 0)
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes((0, 0, 1, 1))          # data units = inches, no margins
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    col_x, align = [0.15, 4.1, 5.1], ["left", "center", "center"]
    y = fig_h - top_m
    ax.add_line(Line2D([0, fig_w], [y, y], color=theme.BLACK, linewidth=1.2))
    for cx, text, a in zip(col_x, ["Discharge disposition", "n", "%"], align):
        ax.text(cx, y - header_h / 2, text, ha=a, va="center", fontsize=9, fontweight="bold")
    y -= header_h
    ax.add_line(Line2D([0, fig_w], [y, y], color=theme.BLACK, linewidth=0.8))
    for _, r in body.iterrows():
        y -= row_h
        cy = y + row_h / 2
        for cx, val, a in zip(col_x, [r["Discharge category"], r["Patients"], r["%"]], align):
            ax.text(cx, cy, val, ha=a, va="center", fontsize=8.5)
    y -= 0.02
    ax.add_line(Line2D([0, fig_w], [y, y], color=theme.BLACK, linewidth=0.6))
    y -= row_h
    for cx, val, a in zip(col_x, ["Total", total["Patients"], total["%"]], align):
        ax.text(cx, y + row_h / 2, val, ha=a, va="center", fontsize=8.5, fontweight="bold")
    ax.add_line(Line2D([0, fig_w], [y, y], color=theme.BLACK, linewidth=1.2))
    if hidden:
        ax.text(col_x[0], y - 0.1, _wrap(HIDDEN_CAPTION, 80), ha="left", va="top", fontsize=7, style="italic")
    return fig


# ----------------------------------------------------------------------------------------------
# Curves (05c outcome status over time, 07e hypotension burden, 06d / 06e hourly MAP / NEE)
# ----------------------------------------------------------------------------------------------

STATUS_STYLES = {"Died in hospital": (theme.GREY, "--", "s"), "Discharged alive": (theme.BLACK, "-", "o"),
                 "Still in hospital": (theme.BLACK, ":", "^")}


def status_figure(table: pd.DataFrame, footnote: str = "", t0_label: str = "time zero"):
    """05c: % of patients who died in hospital, were discharged alive or are still in hospital at each time point of
    the protected 05b table, with 95% CIs. Drawn only at those time points (a line between them is a guide, not an
    estimate), and a hidden value is not drawn."""
    body = table[pd.to_numeric(table["Hours since time zero"], errors="coerce") > 0]
    times = list(dict.fromkeys(body["Hours since time zero"].astype(int)))
    labels = [str(body.loc[body["Hours since time zero"].astype(int) == t, "Time point"].iloc[0]).replace(
        " (landmark)", "") for t in times]
    x = np.arange(len(times))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    handles = []
    for k, (status, (colour, ls, marker)) in enumerate(STATUS_STYLES.items()):
        rows = body[body["Status"] == status].set_index(body.loc[body["Status"] == status, "Hours since time zero"]
                                                        .astype(int)).reindex(times)
        p, lo, hi = (pd.to_numeric(rows[c], errors="coerce").to_numpy(float) for c in
                     ("%", "95% CI low (%)", "95% CI high (%)"))
        xs = x + (k - 1) * 0.08                       # small offsets so the intervals do not overlap
        ax.plot(xs, p, color=colour, linestyle=ls, linewidth=1.2, marker=marker, markersize=5,
                markerfacecolor=colour if status != "Still in hospital" else "white", clip_on=False, zorder=3)
        ok = ~np.isnan(p)
        ax.errorbar(xs[ok], p[ok], yerr=[p[ok] - lo[ok], hi[ok] - p[ok]], fmt="none", ecolor=colour, elinewidth=0.9,
                    capsize=2.5, clip_on=False)
        handles.append(Line2D([0], [0], color=colour, linestyle=ls, marker=marker, label=status,
                              markerfacecolor=colour if status != "Still in hospital" else "white"))
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_xlabel(f"Time since {t0_label}", fontsize=9)
    ax.set_ylabel("% of patients (95% CI)", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.4, len(times) - 0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    if footnote:
        ax.text(0, -0.16, _wrap(footnote, 110), transform=ax.transAxes, ha="left", va="top", fontsize=7, style="italic")
    plt.tight_layout()
    return fig


def burden_figure(table: pd.DataFrame, threshold: float = 65):
    """Survival to discharge by hypotension-burden bin, from the protected 07d table."""
    lab_col = table.columns[0]
    p = pd.to_numeric(table["Survival (%)" if "Survival (%)" in table else "Survival to discharge (%)"],
                      errors="coerce") / 100
    lo = pd.to_numeric(table["95% CI low (%)"], errors="coerce") / 100
    hi = pd.to_numeric(table["95% CI high (%)"], errors="coerce") / 100
    shown = p.notna().to_numpy()
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    err = np.vstack([(p - lo)[shown].to_numpy(float), (hi - p)[shown].to_numpy(float)])   # arrays, not Series
    ax.bar(x[shown], p[shown].to_numpy(float), color=theme.LIGHT_GREY, edgecolor="black", linewidth=0.9, width=0.6,
           yerr=err, capsize=3, error_kw={"elinewidth": 0.9, "ecolor": "black"})
    for xi, n, ok, top in zip(x, table["Patients"].astype(str), shown, hi.fillna(0)):
        if ok:
            ax.text(xi, top + 0.03, f"n={n}", ha="center", va="bottom", fontsize=7.5, color="#606060")
        elif n == "0":
            ax.text(xi, 0.03, "n=0", ha="center", va="bottom", fontsize=7.5, color="#606060")
        else:
            ax.text(xi, 0.03, f"n={n}\n(survival\nnot shown)", ha="center", va="bottom", fontsize=7.5, color="#606060")
    ax.set_xticks(x)
    ax.set_xticklabels(table[lab_col], fontsize=9)
    ax.set_xlabel(f"% of hours with MAP < {threshold:g} mmHg (first 72 h after time zero)", fontsize=9)
    ax.set_ylabel("Survival to discharge (proportion)", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
    note = ("Patients alive and in hospital 72 h after time zero with at least one MAP value in 0–72 h "
            "(the 72 h landmark MAP-model patients); survival to hospital discharge. Bars: 95% Wilson CI. A bar is "
            "shown only when its bin has at least 11 survivors and 11 deaths; — = hidden (small-cell rule).")
    ax.text(0, -0.17, _wrap(note, 100), transform=ax.transAxes, ha="left", va="top", fontsize=7, style="italic")
    plt.tight_layout()
    return fig


def trajectory_figure(df: pd.DataFrame, ylabel: str, footnote: str, threshold: float | None = None,
                      legend_loc: str = "best", t0_label: str = "time zero",
                      icu_band: tuple[float, float, float] | None = None):
    """Hourly mean +/- SEM, survivors vs non-survivors, from a protected 06a / 06b table. icu_band =
    (25th, 50th, 75th centile) of hours from time zero to ICU admission (01d): a shaded band and a dashed
    line show when patients typically reached the ICU."""
    d = df.copy()
    for c in ("Mean", "SEM"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if icu_band is not None:
        q1, med, q3 = icu_band
        ax.axvspan(q1, q3, color=theme.LIGHT_GREY, alpha=0.55, linewidth=0, zorder=0,
                   label="ICU admission (IQR)")
        ax.axvline(med, color=theme.GREY, linewidth=0.9, linestyle="-.", zorder=1, label="ICU admission (median)")
    for group, color, style, z in (("Survivors", theme.SURVIVOR_COLOR, theme.SURVIVOR_STYLE, 3),
                                   ("Non-survivors", theme.NONSURVIVOR_COLOR, theme.NONSURVIVOR_STYLE, 2)):
        g = d[d["Group"] == group].sort_values("Hour since time zero")
        ax.errorbar(g["Hour since time zero"], g["Mean"], yerr=g["SEM"], fmt=style, color=color, ecolor=color,
                    elinewidth=0.7, capsize=1.5, markersize=3, markevery=2, linewidth=1.1, errorevery=2,
                    label=group, zorder=z)
    if threshold is not None:
        ax.axhline(threshold, color=theme.REFERENCE_GREY, linewidth=0.8, linestyle=":", zorder=1)
        ax.text(0, threshold + 0.4, f"{threshold:g} mmHg", ha="left", va="bottom", fontsize=7,
                color=theme.GREY, style="italic")
    for h in (24, 48):
        ax.axvline(h, color="#D8D8D8", linewidth=0.7, zorder=0)
    ax.set_xlabel(f"Hours since {t0_label}", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xlim(-1, 73)
    ax.set_xticks(range(0, 73, 6))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc=legend_loc, fontsize=8.5)
    ax.text(0, -0.14, _wrap(footnote, 150), transform=ax.transAxes, ha="left", va="top", fontsize=7, style="italic")
    plt.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# Forest plot (07c landmark Cox models)
# ----------------------------------------------------------------------------------------------

def forest_figure(cox: pd.DataFrame, horizon_days: int = 30, min_events_per_term: int = 10):
    """HR and 95% CI per landmark x exposure, from the protected 07b table (rows without an HR are
    listed with their note). Log scale; dashed line at HR = 1."""
    d = cox.copy()
    for c in ("HR", "95% CI low", "95% CI high"):
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    d = d.iloc[::-1].reset_index(drop=True)          # first row at the top
    fitted = d["HR"].notna()
    lo = min(0.5, float(d.loc[fitted, "95% CI low"].min()) * 0.9) if fitted.any() else 0.5
    hi = max(2.0, float(d.loc[fitted, "95% CI high"].max()) * 1.1) if fitted.any() else 2.0
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(d) + 1.9))
    y = np.arange(len(d))
    ax.axvline(1.0, color=theme.GREY, linestyle="--", linewidth=0.8, zorder=0)
    ax.hlines(y[fitted], d.loc[fitted, "95% CI low"], d.loc[fitted, "95% CI high"], color=theme.BLACK, linewidth=1.4)
    ax.plot(d.loc[fitted, "HR"], y[fitted], "s", color=theme.BLACK, markersize=5)
    for yi, (_, r) in zip(y, d.iterrows()):
        if pd.isna(r["HR"]):
            ax.text(np.sqrt(lo * hi), yi, str(r.get("Note", "not fitted")), ha="center", va="center",
                    fontsize=7, style="italic", color=theme.GREY)
        else:
            ax.text(hi * 1.02, yi, f"{r['HR']:.2f} ({r['95% CI low']:.2f}–{r['95% CI high']:.2f})",
                    ha="left", va="center", fontsize=7.5)
    labels = [f"{r['Exposure']}  ·  {r['Landmark (h)']} h landmark\n{r['Unit']}  ·  patients {r['Patients']}, "
              f"deaths {r['Deaths']}" for _, r in d.iterrows()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Hazard ratio of in-hospital death (log scale; HR (95% CI) at right)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("MAP, vasopressor dose and in-hospital death: landmark Cox models (exploratory)",
                 fontsize=10, loc="left", fontweight="bold")
    note = (f"Patients alive and in hospital at the landmark (24 h or 72 h after time zero), followed to day "
            f"{horizon_days}; discharged alive = event-free. Exposures measured over 0 h to the landmark. One exposure "
            "per model, adjusted for age, sex, Charlson score and % of hours with measured MAP (MAP exposures: also any "
            f"vasopressor). Fitted only with at least {min_events_per_term} deaths per model term. Associations, not causal effects.")
    ax.text(0, -0.6 / max(len(d), 1) - 0.08, _wrap(note, 140), transform=ax.transAxes, ha="left", va="top",
            fontsize=7, style="italic")
    plt.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# Notebook 09: hemodynamic course (09b), early-to-late patterns (09d), two-window Cox forest plots
# (09f, 09i) and cumulative incidence of death (09h). Each drawn from its PROTECTED table.
# ----------------------------------------------------------------------------------------------

def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _course_style(group: str):
    """(color, line style, marker) of a 09a / 09j group: early deaths, deaths by day 30, alive."""
    if "before 72" in group:
        return "#5A5A5A", ":", "^"
    if group.startswith("Died"):
        return theme.NONSURVIVOR_COLOR, "--", "s"
    return theme.SURVIVOR_COLOR, "-", "o"


def course_figure(t: pd.DataFrame, footnote: str = "", t0_label: str = "time zero"):
    """Two panels (hypotension burden, mean NEE): median and IQR per block and outcome group (09a, 09j)."""
    measures = list(dict.fromkeys(t["Measure"]))
    blocks = list(dict.fromkeys(t["Hours after time zero"]))
    groups = list(dict.fromkeys(t["Group"]))
    fig, axes = plt.subplots(1, len(measures), figsize=(9.5, 4.2))
    for ax, measure, letter in zip(np.atleast_1d(axes), measures, "AB"):
        d = t[t["Measure"] == measure]
        for gi, group in enumerate(groups):
            color, ls, marker = _course_style(group)
            g = d[d["Group"] == group].set_index("Hours after time zero").reindex(blocks)
            x = np.arange(len(blocks)) + (gi - (len(groups) - 1) / 2) * 0.12
            med, q1, q3 = _num(g["Median"]), _num(g["Q1"]), _num(g["Q3"])
            ok = med.notna().to_numpy()
            ax.errorbar(x[ok], med[ok], yerr=np.vstack([(med - q1)[ok].to_numpy(float), (q3 - med)[ok].to_numpy(float)]),
                        color=color, linestyle=ls, marker=marker, markersize=5, capsize=3, linewidth=1.2,
                        elinewidth=0.9, label=group)
        ax.set_xticks(range(len(blocks)))
        ax.set_xticklabels(blocks)
        ax.set_xlabel(f"Hours after {t0_label}", fontsize=9)
        ax.set_ylabel(_wrap(measure, 40), fontsize=9)
        ax.set_title(f"{letter}", loc="left", fontsize=10, fontweight="bold")
        ax.set_ylim(0, ax.get_ylim()[1] * (1 + 0.13 * len(groups)))   # headroom: the legend never covers a bar
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc="upper left")
    if footnote:
        fig.text(0.01, -0.02, _wrap(footnote, 150), ha="left", va="top", fontsize=7, style="italic")
    plt.tight_layout()
    return fig


def transition_figure(t: pd.DataFrame, footnote: str = ""):
    """Two 2 x 2 heatmaps (09c): hypotension burden and vasopressor exposure, first 24 h (rows) by
    hours 24-72 (columns); each cell: pattern, % of patients and n (— = hidden)."""
    panels = [p for p in dict.fromkeys(t["Panel"])]
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 4.3))
    for ax, panel, letter in zip(np.atleast_1d(axes), panels, "AB"):
        d = t[(t["Panel"] == panel) & (t["Hours 0–24"].fillna("") != "")]
        rows = list(dict.fromkeys(d["Hours 0–24"]))
        cols = list(dict.fromkeys(d["Hours 24–72"]))
        total = t[(t["Panel"] == panel) & (t["Hours 0–24"].fillna("") == "")]
        grid = np.full((len(rows), len(cols)), np.nan)
        for _, r in d.iterrows():
            grid[rows.index(r["Hours 0–24"]), cols.index(r["Hours 24–72"])] = _num(pd.Series([r["%"]]))[0]
        ax.imshow(np.nan_to_num(grid, nan=0), cmap="Greys", vmin=0, vmax=100, aspect="equal")
        for _, r in d.iterrows():
            i, j = rows.index(r["Hours 0–24"]), cols.index(r["Hours 24–72"])
            pct = _num(pd.Series([r["%"]]))[0]
            txt = f"{r['Pattern']}\n" + (f"{pct:.1f}%" if pd.notna(pct) else HIDDEN) + f"\n{n_text(r['Patients'])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color=theme.WHITE if pd.notna(pct) and pct > 55 else theme.BLACK)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, fontsize=8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows, fontsize=8, rotation=90, va="center")
        ax.set_xlabel("Hours 24–72", fontsize=9)
        ax.set_ylabel("Hours 0–24", fontsize=9)
        n_tot = total["Patients"].iloc[0] if len(total) else ""
        ax.set_title(f"{letter}  {panel} ({n_text(n_tot)})", loc="left", fontsize=10, fontweight="bold")
    if footnote:
        fig.text(0.01, -0.02, _wrap(footnote, 150), ha="left", va="top", fontsize=7, style="italic")
    plt.tight_layout()
    return fig


def two_window_forest(cox: pd.DataFrame, title: str, footnote: str = ""):
    """HR and 95% CI per model, analysis and term (09e rows given), one panel per model (different
    units). Main analysis in black, sensitivity analyses in grey; unfitted rows listed with their note."""
    models = list(dict.fromkeys(cox["Model"]))
    heights = [len(cox[cox["Model"] == m]) for m in models]
    fig, axes = plt.subplots(len(models), 1, figsize=(9, 0.42 * sum(heights) + 1.4 * len(models) + 0.6),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    d_all = cox.copy()
    for c in ("HR", "95% CI low", "95% CI high"):
        d_all[c] = _num(d_all.get(c))
    fitted_all = d_all["HR"].notna()
    lo = min(0.5, float(d_all.loc[fitted_all, "95% CI low"].min()) * 0.9) if fitted_all.any() else 0.5
    hi = max(2.0, float(d_all.loc[fitted_all, "95% CI high"].max()) * 1.1) if fitted_all.any() else 2.0
    for ax, model, letter in zip(axes[:, 0], models, "ABCD"):
        d = d_all[d_all["Model"] == model].iloc[::-1].reset_index(drop=True)
        y = np.arange(len(d))
        main = (d["Analysis"] == d["Analysis"].iloc[-1]).to_numpy()   # the first analysis listed = main
        fitted = d["HR"].notna().to_numpy()
        ax.axvline(1.0, color=theme.GREY, linestyle="--", linewidth=0.8, zorder=0)
        for sel, color, size in ((fitted & main, theme.BLACK, 6), (fitted & ~main, theme.GREY, 4.5)):
            ax.hlines(y[sel], d.loc[sel, "95% CI low"], d.loc[sel, "95% CI high"], color=color, linewidth=1.4)
            ax.plot(d.loc[sel, "HR"], y[sel], "s", color=color, markersize=size)
        for yi, (_, r) in zip(y, d.iterrows()):
            if pd.isna(r["HR"]):
                ax.text(np.sqrt(lo * hi), yi, str(r.get("Note", "not fitted")), ha="center", va="center",
                        fontsize=7, style="italic", color=theme.GREY)
            else:
                ax.text(hi * 1.03, yi, f"{r['HR']:.2f} ({r['95% CI low']:.2f}–{r['95% CI high']:.2f})",
                        ha="left", va="center", fontsize=7.5)
        labels = [f"{r['Term']}  ·  {r['Analysis']}" + (f"\npatients {r['Patients']}, deaths {r['Deaths']}"
                                                         if r["Analysis"] == d["Analysis"].iloc[-1] else "")
                  for _, r in d.iterrows()]
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_ylim(-0.7, len(d) - 0.3)
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ticks = [v for v in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4) if lo <= v <= hi]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
        unit = d["Unit"].iloc[-1]
        ax.set_title(f"{letter}  {model}: HR {unit}", loc="left", fontsize=9, fontweight="bold")
    axes[-1, 0].set_xlabel("Hazard ratio of subsequent in-hospital death (log scale; HR (95% CI) at right)", fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, fontweight="bold")
    if footnote:
        fig.text(0.01, -0.01, _wrap(footnote, 150), ha="left", va="top", fontsize=7, style="italic")
    plt.tight_layout()
    return fig


CIF_STYLES = {"Remained lower": (theme.BLACK, "-"), "Became higher": (theme.BLACK, "--"),
              "Became lower": (theme.GREY, "-"), "Remained higher": (theme.GREY, "--")}


def cif_figure(t: pd.DataFrame, footnote: str = "", t0_label: str = "time zero"):
    """Cumulative incidence (%) of subsequent in-hospital death by early-to-late hypotension pattern (09g).
    Only shown days are drawn (markers): a step joins two consecutive shown days; a thin dotted line
    bridges days hidden under the small-cell rule (the curve there is not shown, not flat)."""
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(9, 4.6))
    handles = []
    for name, g in t.groupby("Pattern", sort=False):
        color, ls = CIF_STYLES.get(name, (theme.BLACK, ":"))
        g = g.sort_values("Day after time zero")
        c = _num(g["Cumulative incidence of death (%)"])
        x = g["Day after time zero"].astype(float)
        pts = [(xi, ci) for xi, ci in zip(x, c) if pd.notna(ci)]
        for (x0, c0), (x1, c1) in zip(pts, pts[1:]):
            if x1 - x0 == 1:
                ax.plot([x0, x1, x1], [c0, c0, c1], color=color, linestyle=ls, linewidth=1.5)
            else:
                ax.plot([x0, x1], [c0, c1], color=color, linestyle=":", linewidth=0.9)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=color, markersize=3)
        label = f"{name} ({n_text(g['Patients'].iloc[0])})" + ("" if pts else ": not shown")
        handles.append(Line2D([], [], color=color, linestyle=ls, linewidth=1.5, marker="o", markersize=3, label=label))
    handles.append(Line2D([], [], color=theme.GREY, linestyle=":", linewidth=0.9, label="days hidden (small-cell rule)"))
    ax.set_xlabel(f"Days after {t0_label}", fontsize=9)
    ax.set_ylabel("Cumulative incidence of subsequent\nin-hospital death (%)", fontsize=9)
    ax.set_xlim(3, float(t["Day after time zero"].max()))
    ax.set_ylim(0, None)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    if footnote:
        ax.text(0, -0.15, _wrap(footnote, 125), transform=ax.transAxes, ha="left", va="top", fontsize=7, style="italic")
    plt.tight_layout()
    return fig


def site_forest(by_site: pd.DataFrame, pooled: pd.DataFrame, analysis: str, term: str, title: str,
                footnote: str = ""):
    """Coordinating center: one panel per model (and unit). Each site's HR for one term of one analysis
    (grey squares, 95% CI), then the random-effects pooled HR (black diamond) when >= 2 sites fitted it.
    by_site / pooled: utils.pooling.meta_rows / pool_hrs of 09e (keys Model, Analysis, Term, Unit)."""
    d = by_site[(by_site["Analysis"] == analysis) & (by_site["Term"] == term)]
    p = pooled[(pooled["Analysis"] == analysis) & (pooled["Term"] == term)] if len(pooled) else pooled
    groups = list(d.groupby(["Model", "Unit"], sort=False))
    if not groups:
        return None
    heights = [g["site"].nunique() + 1.5 for _, g in groups]
    fig, axes = plt.subplots(len(groups), 1, figsize=(8.5, 0.42 * sum(heights) + 1.2 * len(groups) + 0.6),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    lo = min(0.5, float(d["lo"].min()) * 0.9)
    hi = max(2.0, float(d["hi"].max()) * 1.1)
    if len(p):
        lo = min(lo, float(_num(p["95% CI low"]).min()) * 0.9)
        hi = max(hi, float(_num(p["95% CI high"]).max()) * 1.1)
    for ax, ((model, unit), g), letter in zip(axes[:, 0], groups, "ABCDEFGH"):
        g = g.sort_values("site")
        y = np.arange(len(g), 0, -1)
        ax.axvline(1.0, color=theme.GREY, linestyle="--", linewidth=0.8, zorder=0)
        ax.hlines(y, g["lo"], g["hi"], color=theme.GREY, linewidth=1.2)
        ax.plot(g["hr"], y, "s", color=theme.GREY, markersize=5)
        labels = []
        for yi, (_, r) in zip(y, g.iterrows()):
            labels.append(f"{r['site']}  (patients {r.get('Patients', '')}, deaths {r.get('Deaths', '')})")
            ax.text(hi * 1.03, yi, f"{r['hr']:.2f} ({r['lo']:.2f}–{r['hi']:.2f})", ha="left", va="center", fontsize=7.5)
        pm = p[(p["Model"] == model) & (p["Unit"] == unit)] if len(p) else p
        if len(pm):
            r = pm.iloc[0]
            est, cl, ch = float(r["Pooled HR"]), float(r["95% CI low"]), float(r["95% CI high"])
            ax.hlines(0, cl, ch, color=theme.BLACK, linewidth=1.6)
            ax.plot(est, 0, "D", color=theme.BLACK, markersize=7)
            ax.text(hi * 1.03, 0, f"{est:.2f} ({cl:.2f}–{ch:.2f})", ha="left", va="center", fontsize=7.5,
                    fontweight="bold")
            labels.append(f"Pooled, {int(r['Sites'])} sites (I² {r['I² (%)']}%)")
        else:
            ax.text(np.sqrt(lo * hi), 0, "pooled HR shown once at least 2 sites fitted this model", ha="center",
                    va="center", fontsize=7, style="italic", color=theme.GREY)
            labels.append("Pooled")
        ax.set_yticks([*y, 0])
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_ylim(-0.8, len(g) + 0.6)
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ticks = [v for v in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4) if lo <= v <= hi]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{letter}  {model}, {term}: HR {unit}", loc="left", fontsize=9, fontweight="bold")
    axes[-1, 0].set_xlabel("Hazard ratio of subsequent in-hospital death (log scale; HR (95% CI) at right)", fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, fontweight="bold")
    if footnote:
        fig.text(0.01, -0.01, _wrap(footnote, 150), ha="left", va="top", fontsize=7, style="italic")
    plt.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# Notebook 09 (2026-12-14): hypotension burden and vasopressor use by outcome (09m, from 09l) and the
# landmark Cox models adjusted for illness severity (09o, from 09n). Each drawn from its PROTECTED table.
# ----------------------------------------------------------------------------------------------

def burden_vaso_figure(t: pd.DataFrame, footnote: str = "", t0_label: str = "time zero", threshold: float = 65):
    """Two panels from the protected 09l: (A) mean hypotension burden per interval with its bootstrap 95% CI,
    (B) % receiving a vasopressor at each checkpoint with its Wilson 95% CI, by outcome group."""
    groups = list(dict.fromkeys(t["Group"]))
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 4.6))
    handles = []
    for gi, g in enumerate(groups):
        color, ls, marker = _course_style(g)
        off = (gi - (len(groups) - 1) / 2) * 0.10          # small offsets so the intervals do not overlap
        for ax, panel in ((ax_a, "A"), (ax_b, "B")):
            d = t[(t["Panel"] == panel) & (t["Group"] == g)]
            est, lo, hi = (_num(d[c]).to_numpy(float) for c in ("Estimate (%)", "95% CI low (%)", "95% CI high (%)"))
            x = np.arange(len(d)) + off
            ok = ~np.isnan(est) & ~np.isnan(lo) & ~np.isnan(hi)
            if ok.any():
                ax.errorbar(x[ok], est[ok], yerr=[est[ok] - lo[ok], hi[ok] - est[ok]], color=color, linestyle=ls,
                            marker=marker, markersize=5, capsize=3, linewidth=1.2, elinewidth=0.9)
        sizes = t.loc[t["Group"] == g, "Patients in group"].astype(str).str.strip()
        n = sizes.iloc[0] if len(sizes) and sizes.nunique() == 1 and sizes.iloc[0] not in ("", "nan") else HIDDEN
        handles.append(Line2D([0], [0], color=color, linestyle=ls, marker=marker, label=f"{g} (n = {n})"))
    blocks = list(dict.fromkeys(t.loc[t["Panel"] == "A", "Hours after time zero"]))
    checkpoints = list(dict.fromkeys(t.loc[t["Panel"] == "B", "Hours after time zero"]))
    ax_a.set_xticks(range(len(blocks)), blocks)
    ax_a.set_xlabel(f"Interval after {t0_label}", fontsize=9)
    ax_a.set_ylabel(f"Mean % of observed hours with MAP < {threshold:g} mmHg\n(error bars: 95% CI)", fontsize=9)
    top = np.nanmax(_num(t.loc[t["Panel"] == "A", "95% CI high (%)"]).to_numpy(float), initial=0)
    ax_a.set_ylim(0, max(10.0, top * 1.15))
    ax_a.set_title("A   Hypotension burden", loc="left", fontsize=10, fontweight="bold")
    ax_b.set_xticks(range(len(checkpoints)), checkpoints)
    ax_b.set_xlabel(f"Checkpoint after {t0_label}", fontsize=9)
    ax_b.set_ylabel("% receiving a vasopressor (NEE > 0)\n(error bars: 95% CI)", fontsize=9)
    ax_b.set_ylim(0, 100)
    ax_b.set_title("B   Vasopressor use at each checkpoint", loc="left", fontsize=10, fontweight="bold")
    for ax, k in ((ax_a, len(blocks)), (ax_b, len(checkpoints))):
        ax.set_xlim(-0.4, max(k, 1) - 0.6)
        ax.spines[["top", "right"]].set_visible(False)
    if footnote:
        fig.text(0.01, -0.02, _wrap(footnote, 155), ha="left", va="top", fontsize=7, style="italic")
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=max(len(handles), 1),
               frameon=False, fontsize=8.5)
    return fig


SEVERITY_KEY = ["Landmark (h)", "Exposure", "Unit"]       # one landmark Cox model (07b / 09n)


def original_model_counts(t: pd.DataFrame, base: pd.DataFrame | None) -> list[tuple[str, str]] | None:
    """(patients, deaths) of each row's original model as the protected 07b shows them, matched row by row on
    landmark, exposure and unit; None when 07b is missing or does not have the same models in the same order."""
    need = SEVERITY_KEY + ["Patients", "Deaths"]
    if base is None or any(c not in base.columns for c in need) or len(base) != len(t):
        return None
    for c in SEVERITY_KEY:
        if [str(v).strip() for v in t[c]] != [str(v).strip() for v in base[c]]:
            return None
    return [(str(p).strip(), str(d).strip()) for p, d in zip(base["Patients"], base["Deaths"])]


def severity_forest(t: pd.DataFrame, base: pd.DataFrame | None = None, footnote: str = ""):
    """07c-style forest plot of the protected 09n (log scale, dashed line at HR = 1, rows without an HR listed
    with their note), with columns for the HR (95% CI) and each model's patients and deaths, shown as 'n of N'
    where N is the same model without the severity covariates (the protected 07b, when it matches)."""
    d = t.reset_index(drop=True).copy()
    for c in ("HR", "95% CI low", "95% CI high"):
        d[c] = _num(d[c])
    original = original_model_counts(d, base)
    n = len(d)
    yy = np.arange(n)[::-1].astype(float)                      # first row at the top
    fitted = d["HR"].notna().to_numpy()
    lo = min(0.5, float(d.loc[fitted, "95% CI low"].min()) * 0.9) if fitted.any() else 0.5
    hi = max(2.0, float(d.loc[fitted, "95% CI high"].max()) * 1.1) if fitted.any() else 2.0

    row_in, top_in, bottom_in, left_in, plot_in, right_in = 0.5, 0.8, 1.6, 3.3, 3.0, 3.75   # inches
    width, height = left_in + plot_in + right_in, row_in * max(n, 1) + top_in + bottom_in
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((left_in / width, bottom_in / height, plot_in / width, row_in * max(n, 1) / height))
    ax.set_ylim(-0.6, n - 0.4)
    ax.axvline(1.0, color=theme.GREY, linestyle="--", linewidth=0.8, zorder=0)
    ax.hlines(yy[fitted], d.loc[fitted, "95% CI low"], d.loc[fitted, "95% CI high"], color=theme.BLACK, linewidth=1.4)
    ax.plot(d.loc[fitted, "HR"], yy[fitted], "s", color=theme.BLACK, markersize=5)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [v for v in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4) if lo <= v <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.tick_params(axis="x", labelsize=8)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{r['Exposure']}  ·  {r['Landmark (h)']} h landmark\n{r['Unit']}" for _, r in d.iterrows()],
                       fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Hazard ratio of in-hospital death (log scale)", fontsize=9)

    def col(inches: float) -> float:              # x right of the plot, in axes fractions (1 = its right edge)
        return 1 + inches / plot_in

    def shown(v) -> str:
        s = str(v).strip()
        return HIDDEN if s in ("", "nan", "<NA>", HIDDEN) else s

    x_hr, x_patients, x_deaths = col(0.15), col(1.95), col(3.15)
    sub = "\n(of original model)" if original is not None else ""
    head = {"transform": ax.transAxes, "va": "bottom", "fontsize": 7.5, "fontweight": "bold"}
    ax.text(x_hr, 1.02, "HR (95% CI)", ha="left", **head)
    ax.text(x_patients, 1.02, "Patients" + sub, ha="center", **head)
    ax.text(x_deaths, 1.02, "Deaths" + sub, ha="center", **head)
    cell = {"transform": ax.get_yaxis_transform(), "va": "center", "fontsize": 7.5}
    for i, (yi, (_, r)) in enumerate(zip(yy, d.iterrows())):
        if pd.isna(r["HR"]):
            note = str(r.get("Note", "")).strip()
            ax.text(np.sqrt(lo * hi), yi, note if note not in ("", "nan") else "not fitted", ha="center",
                    va="center", fontsize=7, style="italic", color=theme.GREY,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        else:
            ax.text(x_hr, yi, f"{r['HR']:.2f} ({r['95% CI low']:.2f}–{r['95% CI high']:.2f})", ha="left", **cell)
        patients, deaths = shown(r["Patients"]), shown(r["Deaths"])
        if original is not None:
            pb, db = (shown(v) for v in original[i])
            patients, deaths = (HIDDEN if a == HIDDEN and b == HIDDEN else f"{a} of {b}"
                                for a, b in ((patients, pb), (deaths, db)))
        else:            # 'n = ...', a form D2's figure check reads (review 2026-12-14: bare numbers it did not)
            patients, deaths = f"n = {patients}", f"n = {deaths}"
        ax.text(x_patients, yi, patients, ha="center", **cell)
        ax.text(x_deaths, yi, deaths, ha="center", **cell)
    fig.text(0.01, 1 - 0.2 / height, "Landmark Cox models adjusted for illness severity (SOFA, lactate): exploratory",
             ha="left", va="top", fontsize=10, fontweight="bold")
    if footnote:
        counts = ("Patients and deaths: those in each severity-adjusted model (complete cases), of those in the same "
                  "model without the two severity values (the original model of 07b / 07c). " if original is not None
                  else "Patients and deaths: those in each severity-adjusted model (complete cases). ")
        fig.text(0.01, (bottom_in - 0.62) / height, _wrap(footnote.replace("{counts}", counts), 190), ha="left",
                 va="top", fontsize=7, style="italic")
    return fig
