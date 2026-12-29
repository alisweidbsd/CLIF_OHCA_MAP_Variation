"""09l / 09m (hypotension burden and vasopressor use by outcome) and 09n / 09o (landmark Cox models adjusted for
illness severity), added 2026-12-14. Every number in these tests is invented."""

import importlib.util

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from utils import course as cs
from utils.config import PROJECT_ROOT
from utils.disclosure_specs import audit_tables, protect_tables
from utils.outputs import fmt_count
from utils.survival import cox_rows, wilson_ci

DIED, ALIVE = cs.GROUP_DIED, cs.GROUP_ALIVE
B07, N09, L09 = "07b_cox_hazard_ratios", "09n_cox_hazard_ratios_severity_adjusted", "09l_burden_and_vasopressors_by_outcome"


def _d2():
    spec = importlib.util.spec_from_file_location("d2", PROJECT_ROOT / "code" / "D2_disclosure_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- 09n: the models ---------------------------------------------------------------------------------

def _cox_data(n=600, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(70, 10, n)
    t = rng.exponential(300 / np.exp(0.05 * (x - 70)), n)
    return pd.DataFrame({"lm_time_h": np.minimum(t, 696), "lm_event": (t < 696).astype(int), "mean_map": x,
                         "hypotension_burden_pct": rng.uniform(0, 50, n), "mean_nee": rng.uniform(0, 0.3, n),
                         "any_vasopressor": rng.integers(0, 2, n).astype(float), "age_per10": rng.normal(6, 1.5, n),
                         "male": rng.integers(0, 2, n).astype(float), "charlson": rng.integers(0, 8, n).astype(float),
                         "pct_hours_measured_map": rng.uniform(0, 100, n), "sofa_noncv_d1": rng.integers(0, 12, n),
                         "lactate_first": rng.uniform(0.5, 12, n)})


def test_cox_rows_extra_adds_the_severity_covariates_and_keeps_07b_without_them():
    d = _cox_data()
    assert cox_rows(d, 24, 65, 10) == cox_rows(d, 24, 65, 10, extra=None)      # 07b's models unchanged
    d.loc[:39, "lactate_first"] = np.nan                                       # 40 patients without a lactate
    rows = {r["Exposure"]: r for r in cox_rows(d, 24, 65, 10, extra=cs.SEVERITY_COVARIATES)}
    nee, mean_map = rows["Mean NEE (0–24 h)"], rows["Mean MAP (0–24 h)"]
    assert nee["Patients"] == "560" and mean_map["Patients"] == "560"          # complete cases
    assert nee["Adjusted for"].endswith("% of hours with measured MAP, non-cardiovascular SOFA day 1, first lactate day 1")
    assert "any vasopressor 0–24 h, non-cardiovascular SOFA day 1" in mean_map["Adjusted for"]


# ---- 09l: the table ----------------------------------------------------------------------------------

def _hourly(groups: dict[str, int], below: dict[str, int], missing_block=None):
    """hourly MAP / NEE for invented patients: in every 24 h block, `below[g]` of the 24 hours have MAP < 65.
    missing_block = (group, block, k): only k patients of that group have MAP values in that block."""
    rows, nee, kept = [], [], []
    for g, n in groups.items():
        for i in range(n):
            enc = f"{g[:4]}{i}"
            kept.append({"encounter_id": enc, "lm_event": int(g == DIED)})
            for h in range(72):
                nee.append({"encounter_id": enc, "hour_bin": h, "nee": 0.0})
                if missing_block and g == missing_block[0] and missing_block[1][0] <= h < missing_block[1][1] \
                        and i >= missing_block[2]:
                    continue
                rows.append({"encounter_id": enc, "hour_bin": h, "map_mean": 60.0 if h % 24 < below[g] else 75.0})
    return pd.DataFrame(rows), pd.DataFrame(nee), pd.DataFrame(kept)


def test_burden_vaso_table_means_counts_and_small_cells():
    hmap, hnee, kept = _hourly({DIED: 30, ALIVE: 100}, {DIED: 12, ALIVE: 6}, missing_block=(DIED, (48, 72), 8))
    ids = kept["encounter_id"]
    receiving = {24: (15, 60), 48: (5, 70), 72: (25, 80)}                      # (died, alive) with NEE > 0
    nee_at = pd.DataFrame(0.0, index=pd.Index(ids, name="encounter_id"), columns=list(cs.CHECKPOINTS))
    for h, (kd, ka) in receiving.items():
        nee_at.loc[ids[:kd], h] = 0.1
        nee_at.loc[ids[30:30 + ka], h] = 0.1
    t = cs.burden_vaso_table(hmap, hnee, kept, nee_at, 65, 30)
    assert list(t.columns) == cs.BURDEN_VASO_COLUMNS and len(t) == 12
    a = t[t["Panel"] == "A"].set_index(["Group", "Hours after time zero"])
    died, alive = cs.burden_vaso_labels(30)[DIED], cs.burden_vaso_labels(30)[ALIVE]
    assert a.loc[(died, "0–24 h"), "Estimate (%)"] == 50.0 and a.loc[(alive, "24–48 h"), "Estimate (%)"] == 25.0
    assert "Patients with a MAP value" not in t.columns          # not shared (review 2026-12-14)
    assert (a.loc[(died, "48–72 h"), ["Estimate (%)", "95% CI low (%)",
                                      "95% CI high (%)"]] == "—").all()          # 8 patients with MAP values
    b = t[t["Panel"] == "B"].set_index(["Group", "Hours after time zero"])
    p, lo, hi = wilson_ci(60, 100)
    assert b.loc[(alive, "24 h"), ["Patients receiving a vasopressor", "Estimate (%)", "95% CI low (%)",
                                   "95% CI high (%)"]].tolist() == ["60", 60.0, round(100 * lo, 1), round(100 * hi, 1)]
    assert (b.loc[(died, "48 h"), ["Patients receiving a vasopressor", "Estimate (%)"]] == "—").all()   # 5 receiving
    assert b.loc[(died, "72 h"), "Patients receiving a vasopressor"] == "25"                      # 5 not receiving:
    assert (b.loc[(died, "72 h"), ["Estimate (%)", "95% CI low (%)", "95% CI high (%)"]] == "—").all()   # no %


def _09l(n: dict, lmap: dict, k: dict) -> pd.DataFrame:
    """A 09l with these counts (invented): n = group sizes, lmap = patients with MAP per block (not shown: they decide
    which means are shown), k = receiving per checkpoint; estimates follow the builder's rules (shown from 11
    patients; B: k and n - k 0 or >= 11)."""
    labels, rows = cs.burden_vaso_labels(30), []
    for g, size in n.items():
        for b, m in zip(cs.BLOCKS, lmap[g]):
            ok = m >= 11
            rows.append({"Panel": "A", "Measure": "Hypotension burden", "Hours after time zero": cs.hours(b),
                         "Group": labels[g], "Patients in group": fmt_count(size), "Patients receiving a vasopressor": "",
                         "Estimate (%)": 20.0 if ok else "—", "95% CI low (%)": 15.0 if ok else "—",
                         "95% CI high (%)": 25.0 if ok else "—", "95% CI": "bootstrap", "Note": ""})
        for h, kk in zip(cs.CHECKPOINTS, k[g]):
            show = size >= 11 and not 1 <= kk < 11 and not 1 <= size - kk < 11
            p, lo, hi = wilson_ci(kk, size)
            rows.append({"Panel": "B", "Measure": "Receiving a vasopressor", "Hours after time zero": f"{h} h",
                         "Group": labels[g], "Patients in group": fmt_count(size),
                         "Patients receiving a vasopressor": fmt_count(kk),
                         "Estimate (%)": round(100 * p, 1) if show else "—",
                         "95% CI low (%)": round(100 * lo, 1) if show else "—",
                         "95% CI high (%)": round(100 * hi, 1) if show else "—", "95% CI": "Wilson", "Note": ""})
    return pd.DataFrame(rows, columns=cs.BURDEN_VASO_COLUMNS)


def _lm(rows) -> pd.DataFrame:
    """07b / 09n rows (invented): (landmark, exposure, patients, deaths, exposure in these patients, HR)."""
    out = []
    for L, expo, p, d, x, hr in rows:
        unit = {"Hypotension burden": "per 10 percentage points", "Mean MAP": "per 10 mmHg higher",
                "Mean NEE": "per 0.1 mcg/kg/min higher", "Any vasopressor": "yes vs no"}[expo]
        out.append({"Landmark (h)": L, "Exposure": f"{expo} (0–{L} h)", "Unit": unit, "Patients": p, "Deaths": d,
                    "Exposure in these patients": x, "HR": hr, "95% CI low": hr and hr * 0.8,
                    "95% CI high": hr and hr * 1.25, "Note": "exploratory association" if hr else "not fitted"})
    return pd.DataFrame(out).reindex(columns=cs.SEVERITY_COX_COLUMNS)


def _models(L, nee_p, nee_d, map_p, map_d, exposed, hr=1.2):
    pct = (f"{exposed} ({100 * int(exposed.replace(',', '')) / int(nee_p.replace(',', '')):.1f}%)"
           if nee_p.replace(",", "").isdigit() else "—")
    return [(L, "Hypotension burden", map_p, map_d, "8.0 [4.0–16.0]", hr), (L, "Mean MAP", map_p, map_d, "75.0 [70.0–80.0]", hr),
            (L, "Mean NEE", nee_p, nee_d, "0.05 [0.00–0.20]", hr), (L, "Any vasopressor", nee_p, nee_d, pct, hr)]


# 07b (invented): every difference between its counts is 0 or >= 11, as in a protected 07b, also across the landmarks
# (the kept without a MAP hour at 72 h are among those at 24 h: 60 / 15 deaths at 24 h, 30 / 15 at 72 h)
B07_ROWS = _models(24, "400", "80", "340", "65", "200") + _models(72, "300", "60", "270", "45", "150")


def test_09l_a_small_number_not_receiving_is_hidden_with_its_percentage():
    t = {L09: _09l({DIED: 60, ALIVE: 240}, {DIED: [45, 45, 45], ALIVE: [225, 225, 225]},
                   {DIED: [30, 40, 55], ALIVE: [100, 110, 120]})}                  # 60 - 55 = 5 not receiving
    ctx = {B07: _lm(B07_ROWS)}
    assert audit_tables({**ctx, **t})
    out = protect_tables(t, context=ctx)
    assert not audit_tables({**ctx, **out})
    b = out[L09][out[L09]["Panel"] == "B"]
    hidden = b["Patients receiving a vasopressor"] == "—"
    assert hidden.any() and (b.loc[hidden, ["Estimate (%)", "95% CI low (%)", "95% CI high (%)"]] == "—").all().all()


def test_09l_a_small_number_without_a_map_value_cannot_be_worked_out():
    t = {L09: _09l({DIED: 60, ALIVE: 240}, {DIED: [45, 40, 45], ALIVE: [225, 225, 225]},   # of 07b's 45 deaths in
                   {DIED: [30, 30, 30], ALIVE: [100, 100, 100]})}                   # the MAP models, 5 lack MAP in 24-48 h
    ctx = {B07: _lm(B07_ROWS)}
    assert not audit_tables({**ctx, **t})          # the per-interval counts are not shown (review 2026-12-14)
    out = protect_tables(t, context=ctx)
    a = out[L09][out[L09]["Panel"] == "A"]
    assert out[L09].equals(t[L09]) and (a["Estimate (%)"] != "—").all()   # nothing to hide; the means stay


def test_09l_those_receiving_at_24_h_are_among_07b_s_exposed():
    t = {L09: _09l({DIED: 60, ALIVE: 240}, {DIED: [45, 45, 45], ALIVE: [225, 225, 225]},
                   {DIED: [45, 30, 30], ALIVE: [100, 100, 100]})}                  # 150 exposed - 145 = 5
    ctx = {B07: _lm(B07_ROWS)}
    assert audit_tables({**ctx, **t})
    assert not audit_tables({**ctx, **protect_tables(t, context=ctx)})


# ---- 09n: small cells ------------------------------------------------------------------------------

def test_09n_a_small_drop_out_for_missing_severity_is_hidden():
    t = {N09: _lm(_models(24, "395", "79", "340", "55", "200") + _models(72, "250", "45", "230", "34", "120"))}
    ctx = {B07: _lm(B07_ROWS)}
    assert audit_tables({**ctx, **t})                                              # 400 - 395 = 5, 80 - 79 = 1
    out = protect_tables(t, context=ctx)[N09]
    assert not audit_tables({**ctx, N09: out})
    nee24 = out["Exposure"].str.startswith(("Mean NEE", "Any vasopressor")) & (out["Landmark (h)"] == 24)
    assert (out.loc[nee24, "Patients"] == "—").all() and (out.loc[nee24, "Deaths"] == "—").all()
    assert (out["HR"].notna()).all()                                               # the HRs stay


def test_09n_at_72_h_has_the_patients_of_09e_s_main_vasopressor_model():
    def e(rows):
        out = []
        for model, analysis, p, d in rows:
            for term in (cs.TERM_EARLY, cs.TERM_LATE):
                out.append({"Model": model, "Analysis": analysis, "Term": term, "Unit": "u", "Patients": p,
                            "Deaths": d, "HR": 1.1, "95% CI low": 0.9, "95% CI high": 1.3, "Note": "main analysis"})
        return pd.DataFrame(out).reindex(columns=cs.COX_COLUMNS)

    ctx = {B07: _lm(B07_ROWS)}
    t = {"09e_two_window_cox": e([(cs.VASO_MODEL, cs.PRIMARY, "295", "59"),
                                  (cs.VASO_MODEL, "Base adjustment (age, sex, Charlson)", "300", "60")]),
         N09: _lm(_models(24, "380", "80", "340", "55", "200") + _models(72, "295", "59", "250", "34", "150"))}
    assert audit_tables({**ctx, **t})                                              # 300 - 295 = 5 (09e and 09n)
    out = protect_tables(t, context=ctx)
    assert not audit_tables({**ctx, **out})
    n = out[N09]
    nee72 = n["Exposure"].str.startswith(("Mean NEE", "Any vasopressor")) & (n["Landmark (h)"] == 72)
    assert (n.loc[nee72, "Patients"] == "—").all()


# ---- 09m / 09o: figures from the protected tables; D2 reads 'n of N' ---------------------------------------

def test_severity_forest_shows_patients_of_the_original_model_and_d2_reads_it(tmp_path):
    from utils.figures import severity_forest
    base = _lm(B07_ROWS)
    t = _lm(_models(24, "380", "80", "340", "50", "200") + _models(72, "—", "—", "250", "34", "150"))
    t.loc[t["Exposure"].str.startswith("Mean MAP"), ["HR", "95% CI low", "95% CI high"]] = np.nan
    t.loc[t["Exposure"].str.startswith("Mean MAP"), "Note"] = "not fitted: needs >= 80 deaths"
    fig = severity_forest(t, base, footnote="Note. {counts}End.")
    svg = tmp_path / "X_09o_cox_forest_severity_adjusted.svg"
    fig.savefig(svg)
    plt.close(fig)
    text = svg.read_text(encoding="utf-8")
    assert "380 of 400" in text and "— of 300" in text and "{counts}" not in text and "not fitted" in text
    d2 = _d2()
    assert d2.figure_counts(svg) == []
    bad = tmp_path / "X_09o_bad.svg"
    bad.write_text("<svg><text>5 of 400</text><text>380 of 400</text><text>% of 12 hours</text></svg>")
    assert d2.figure_counts(bad) == ["5 of 4"]
    bad.write_text("<svg><text>395 of 400</text><text>1,389 of 1,400</text><text>1,390 of 1,400</text><text>80 of 80</text></svg>")
    assert d2.figure_counts(bad) == ["395 of 400", "1,390 of 1,400"]               # the 5 and the 10 left out


def test_figure_09o_protects_the_two_tables_it_shows_side_by_side(tmp_path):   # each is protected by itself (2026-12-28)
    from utils.figures import severity_forest
    from utils.outputs import protect_side_by_side
    from utils.outputs import protect_tables as protect_shared
    base = _lm(B07_ROWS)
    raw = _lm(_models(24, "395", "79", "340", "54", "200") + _models(72, "250", "45", "220", "33", "120"))
    t = protect_shared({N09: raw}, {"landmark_hours": (24, 72)}, {B07: base}, across_tables=False)[N09]
    assert t.equals(raw)                                                           # 09n by itself has nothing to hide
    drawn, shown_base = protect_side_by_side(N09, t, B07, base, (24, 72))
    assert shown_base is base and t.equals(raw)                                    # the shared tables stay as they are
    svg, unprotected = tmp_path / "X_09o_fig.svg", tmp_path / "X_09o_unprotected.svg"
    for path, table in ((svg, drawn), (unprotected, t)):
        fig = severity_forest(table, shown_base, footnote="Note. {counts}End.")
        fig.savefig(path)
        plt.close(fig)
    d2 = _d2()
    assert d2.figure_counts(unprotected) == ["395 of 400", "79 of 80"] * 2 and d2.figure_counts(svg) == []
    assert "— of 400" in svg.read_text(encoding="utf-8")
    # 07b by itself gives a small count away (400 - 395 without a MAP hour): nothing in 09n can stop that, so no "of N"
    leaking = _lm(_models(24, "400", "80", "395", "80", "200") + _models(72, "300", "60", "270", "45", "150"))
    assert protect_side_by_side(N09, t, B07, leaking, (24, 72)) == (t, None)
    assert protect_side_by_side(N09, t, B07, None, (24, 72)) == (t, None)          # no 07b to show it next to


def test_burden_vaso_figure_draws_hidden_cells_as_gaps():
    from utils.figures import burden_vaso_figure
    t = _09l({DIED: 60, ALIVE: 240}, {DIED: [45, 8, 45], ALIVE: [225, 225, 225]},
             {DIED: [30, 5, 30], ALIVE: [100, 100, 100]})
    t.loc[t["Group"].str.startswith("Died"), "Patients in group"] = "—"
    fig = burden_vaso_figure(t, footnote="f", t0_label="ED arrival", threshold=65)
    labels = [h.get_text() for h in fig.legends[0].get_texts()]
    assert labels[0].endswith("(n = —)") and labels[1].endswith("(n = 240)")
    plt.close(fig)


def test_burden_vaso_figure_explains_a_panel_whose_values_are_all_hidden(tmp_path):
    from utils.figures import burden_vaso_figure
    t = _09l({DIED: 60, ALIVE: 240}, {DIED: [45, 45, 45], ALIVE: [225, 225, 225]},
             {DIED: [30, 30, 30], ALIVE: [100, 100, 100]})
    b = t["Panel"] == "B"                         # e.g. both group sizes hidden: every panel-B % goes with them
    cols = ["Patients in group", "Patients receiving a vasopressor", "Estimate (%)", "95% CI low (%)", "95% CI high (%)"]
    t[cols] = t[cols].astype(object)
    t.loc[b, cols] = "—"
    fig = burden_vaso_figure(t, footnote="f", t0_label="ED arrival", threshold=65)
    ax_a, ax_b = fig.axes
    note = "No value shown at this site"
    assert any(note in x.get_text() for x in ax_b.texts) and not any(note in x.get_text() for x in ax_a.texts)
    svg = tmp_path / "X_09m_burden_and_vasopressors_by_outcome.svg"
    fig.savefig(svg)
    plt.close(fig)
    assert _d2().figure_counts(svg) == []              # the note is not read as a count


@pytest.mark.parametrize("code", ["09l", "09m", "09n", "09o"])
def test_09_writes_and_documents_the_new_outputs(code):
    nb = (PROJECT_ROOT / "code" / "09_hemodynamic_course.py").read_text(encoding="utf-8")
    guide = (PROJECT_ROOT / "docs" / "OUTPUT_GUIDE.md").read_text(encoding="utf-8")
    assert f'"{code}_' in nb and f"| {code} |" in guide
