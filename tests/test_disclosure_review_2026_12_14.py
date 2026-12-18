"""Review of the severity-adjusted models (2026-12-14): counts of 1-10 a reader could work out by combining 07b / 07a /
08a / 08b with 09e / 09l / 09n, which the protection did not model. Each test: the audit finds the count, protection
hides cells, and the audit of the protected tables is clean. Every number in these tests is invented (and fits every
rule of the audit, so no 'do not fit' message)."""

import importlib.util

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import course as cs
from utils.config import PROJECT_ROOT
from utils.disclosure_specs import _kkey, audit_tables, build_grid, protect_tables
from utils.outputs import fmt_count
from utils.survival import wilson_ci

DIED, ALIVE = cs.GROUP_DIED, cs.GROUP_ALIVE
A07, B07 = "07a_landmark_exclusions", "07b_cox_hazard_ratios"
A08, B08 = "08a_characteristics_by_outcome_and_disposition", "08b_missingness"
C09, E09, L09, N09 = ("09c_burden_transitions", "09e_two_window_cox", "09l_burden_and_vasopressors_by_outcome",
                      "09n_cox_hazard_ratios_severity_adjusted")
A05 = "05a_survival_exclusions"
COLS = ["Overall", "Died", "Survived", "Home", "Facility or other", "Hospice"]
NC = dict(zip(COLS, [360, 96, 264, 200, 50, 14]))          # 08a's N row (invented)


def _d2():
    spec = importlib.util.spec_from_file_location("d2", PROJECT_ROOT / "code" / "D2_disclosure_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lm(rows) -> pd.DataFrame:
    """07b / 09n rows: (landmark, exposure, patients, deaths, exposure in these patients, HR, note)."""
    units = {"Hypotension burden": "per 10 percentage points", "Mean MAP": "per 10 mmHg higher",
             "Mean NEE": "per 0.1 mcg/kg/min higher", "Any vasopressor": "yes vs no"}
    out = [{"Landmark (h)": L, "Exposure": f"{expo} (0–{L} h)", "Unit": units[expo], "Patients": p, "Deaths": d,
            "Exposure in these patients": x, "HR": hr, "95% CI low": hr and hr * 0.8, "95% CI high": hr and hr * 1.25,
            "Note": note} for L, expo, p, d, x, hr, note in rows]
    return pd.DataFrame(out).reindex(columns=cs.SEVERITY_COX_COLUMNS)


def _models(L, nee_p, nee_d, map_p, map_d, exposed, any_note=None):
    pct = f"{exposed} ({100 * int(exposed) / int(nee_p):.1f}%)"
    any_hr = None if any_note else 1.2
    ok = "exploratory association"
    return [(L, "Hypotension burden", map_p, map_d, "8.0 [4.0–16.0]", 1.2, ok),
            (L, "Mean MAP", map_p, map_d, "75.0 [70.0–80.0]", 1.2, ok),
            (L, "Mean NEE", nee_p, nee_d, "0.05 [0.00–0.20]", 1.2, ok),
            (L, "Any vasopressor", nee_p, nee_d, pct, any_hr, any_note or ok)]


def _07a(rows) -> pd.DataFrame:
    """(landmark, kept, died before, discharged alive before)"""
    out = []
    for L, k, db, ds in rows:
        out += [{"Landmark (h)": L, "Group": "Kept: alive and in hospital at the landmark", "Patients": fmt_count(k)},
                {"Landmark (h)": L, "Group": "Died before the landmark", "Patients": fmt_count(db)},
                {"Landmark (h)": L, "Group": "Discharged alive before the landmark", "Patients": fmt_count(ds)}]
    return pd.DataFrame(out)


def _09e(rows) -> pd.DataFrame:
    out = []
    for model, analysis, p, d in rows:
        for term in (cs.TERM_EARLY, cs.TERM_LATE):
            out.append({"Model": model, "Analysis": analysis, "Term": term, "Unit": "u", "Patients": p, "Deaths": d,
                        "HR": 1.1, "95% CI low": 0.9, "95% CI high": 1.3, "Note": "exploratory association"})
    return pd.DataFrame(out).reindex(columns=cs.COX_COLUMNS)


def _09c(hypo: dict, vaso: dict) -> pd.DataFrame:
    rows = []
    for panel, pats, total in ((cs.HYPO_PANEL, hypo, cs.HYPO_TOTAL), (cs.VASO_PANEL, vaso, cs.VASO_TOTAL)):
        tot = sum(pats.values())
        rows += [{"Panel": panel, "Hours 0–24": "", "Hours 24–72": "", "Pattern": k, "Patients": fmt_count(n),
                  "%": round(100 * n / tot, 1)} for k, n in pats.items()]
        rows.append({"Panel": panel, "Hours 0–24": "", "Hours 24–72": "", "Pattern": total, "Patients": fmt_count(tot),
                     "%": 100.0})
    return pd.DataFrame(rows)


def _09l(n: dict, k: dict) -> pd.DataFrame:
    """09l with group sizes n and receiving k per checkpoint (panel A means all shown)."""
    labels, rows = cs.burden_vaso_labels(30), []
    for g, size in n.items():
        for b in cs.BLOCKS:
            rows.append({"Panel": "A", "Measure": "Hypotension burden", "Hours after time zero": cs.hours(b),
                         "Group": labels[g], "Patients in group": fmt_count(size), "Patients receiving a vasopressor": "",
                         "Estimate (%)": 20.0, "95% CI low (%)": 15.0, "95% CI high (%)": 25.0, "95% CI": "bootstrap",
                         "Note": ""})
        for h, kk in zip(cs.CHECKPOINTS, k[g]):
            p, lo, hi = wilson_ci(kk, size)
            rows.append({"Panel": "B", "Measure": "Receiving a vasopressor", "Hours after time zero": f"{h} h",
                         "Group": labels[g], "Patients in group": fmt_count(size),
                         "Patients receiving a vasopressor": fmt_count(kk), "Estimate (%)": round(100 * p, 1),
                         "95% CI low (%)": round(100 * lo, 1), "95% CI high (%)": round(100 * hi, 1), "95% CI": "Wilson",
                         "Note": ""})
    return pd.DataFrame(rows, columns=cs.BURDEN_VASO_COLUMNS)


def _npct(n, d):
    return f"{n:,} ({100 * n / d:.1f}%)" if d else f"{n}"


def _08(rows_a=(), rows_b=()) -> dict:
    """08a (N row + yes / no rows: (section, label, counts)) and 08b ((section, value, missing counts))."""
    a = [{"Variable": "N", **{c: f"{v:,}" for c, v in NC.items()}}]
    for sec, label, vals in rows_a:
        a += [{"Variable": sec, **{c: "" for c in COLS}},
              {"Variable": label, **{c: _npct(v, NC[c]) for c, v in zip(COLS, vals)}}]
    out = {A08: pd.DataFrame(a).assign(**{"P, died vs survived": "", "P, across the four groups": ""})}
    if rows_b:
        out[B08] = pd.DataFrame([{"Section": s, "Value": v, **{c: _npct(x, NC[c]) for c, x in zip(COLS, vals)}}
                                 for s, v, vals in rows_b])
    return out


def _05a(n):
    return {A05: pd.DataFrame({"Reason": ["Final analytic cohort", "Missing time zero or discharge/death time",
                                          "Total excluded", "Valid survival time"],
                               "Patients": [str(n), "0", "0", str(n)]})}


def _check(t: dict, ctx: dict, changed: str):
    """The audit finds a count of 1-10; protection changes `changed`; the protected tables audit clean."""
    before = audit_tables({**ctx, **t})
    assert before and not any("do not fit" in m for m in before)
    out = protect_tables(t, context=ctx)
    assert not out[changed].equals(t[changed])
    assert audit_tables({**ctx, **out}) == []
    return out


# ---- the lattice of the kept: names ------------------------------------------------------------------------

def test_lattice_names_are_the_shared_counts_of_earlier_specs():
    assert _kkey("kept", "all", 24) == "kept_24" and _kkey("kept", "hs", "72") == "ksurv_72"
    assert _kkey("kept", "d30", 72, "sev") == "deaths_72_sev" and _kkey("map", "all", 24) == "map_patients_24"
    assert _kkey("map", "hd", 72) == "map_hdeaths_72" and _kkey("nomap", "all", 72, "inc") == "nomap_72_inc"
    assert _kkey("both", "d30", 72) == "both_deaths_72" and _kkey("knb", "alive30", 72) == "knb_alive30_72"


# ---- 07b x 09n x 09e: the 2 x 2 cells ------------------------------------------------------------------------

def test_kept_without_map_and_without_both_severity_values():
    # kept at 72 h: complete & MAP 150 (30 deaths), complete & no MAP 23 (12), incomplete & MAP 22 (11),
    # incomplete & no MAP 7 (0): (07b NEE - 07b MAP) - (09n NEE - 09n MAP) = 7
    ctx = {B07: _lm(_models(72, "202", "53", "172", "41", "150"))}
    t = {N09: _lm(_models(72, "173", "42", "150", "30", "135"))}
    _check(t, ctx, N09)


def test_incomplete_patients_who_left_between_the_landmarks():
    # kept 400 at 24 h, 300 at 72 h (30 died, 70 discharged in between); complete cases 360 / 268: of the 100 who
    # left, 8 lacked a severity value (4 died, 4 discharged)
    ctx = {A07: _07a([(24, 400, 150, 50), (72, 300, 180, 120)]),
           B07: _lm(_models(24, "400", "90", "400", "90", "200") + _models(72, "300", "60", "300", "60", "150"))}
    t = {N09: _lm(_models(24, "360", "75", "360", "75", "180") + _models(72, "268", "49", "268", "49", "134"))}
    _check(t, ctx, N09)


def test_figure_09m_keeps_its_points_when_09c_can_be_hidden_instead():
    # Invented: of the 160 kept with a vasopressor in 24-72 h (09c: later window only 35 + both windows 125), 40 deaths
    # and 115 survivors have one running at exactly 48 h (09l): 160 - 155 = 5 with none running at 48 h.
    ctx = {B07: _lm(_models(72, "300", "60", "270", "60", "200"))}
    t = {C09: _09c({"Remained lower": 60, "Became higher": 60, "Became lower": 60, "Remained higher": 58},
                   {"Neither window": 100, "Early window only": 40, "Later window only": 35, "Both windows": 125}),
         L09: _09l({DIED: 60, ALIVE: 240}, {DIED: [30, 40, 35], ALIVE: [100, 115, 90]})}
    out = _check(t, ctx, C09)              # 09c gives up cells ...
    assert out[L09].equals(t[L09])         # ... and every value of figure 09m stays
    g = build_grid(t, context=ctx)         # without the pins, a 09l count would have gone (one cell is enough)
    for cell in g.cells.values():
        cell.pinned = False
    assert any(g.cells[m].where and g.cells[m].where[0] == L09 for m in g.protect())


def test_map_patients_not_in_both_windows_without_both_severity_values():
    # (07b MAP 270 - 09e hypotension base 238) - (09n MAP 224 - 09e hypotension main 200) = 8
    ctx = {B07: _lm(_models(72, "300", "62", "270", "62", "200"))}
    t = {C09: _09c({"Remained lower": 60, "Became higher": 60, "Became lower": 60, "Remained higher": 58},
                   {"Neither window": 100, "Early window only": 50, "Later window only": 50, "Both windows": 100}),
         E09: _09e([(cs.HYPO_MODEL, cs.PRIMARY, "200", "40"),
                    (cs.HYPO_MODEL, "Base adjustment (age, sex, Charlson, MAP coverage)", "238", "51"),
                    (cs.VASO_MODEL, cs.PRIMARY, "239", "51"),
                    (cs.VASO_MODEL, "Base adjustment (age, sex, Charlson)", "300", "62")]),
         N09: _lm(_models(72, "239", "51", "224", "51", "160"))}
    _check(t, ctx, N09)


def test_09e_alone_kept_not_in_both_windows_without_both_severity_values():
    # (07b NEE 300 - hypotension base 238) - (vasopressor main 255 - hypotension main 200) = 7
    ctx = {B07: _lm(_models(72, "300", "62", "270", "62", "200"))}
    t = {E09: _09e([(cs.HYPO_MODEL, cs.PRIMARY, "200", "40"),
                    (cs.HYPO_MODEL, "Base adjustment (age, sex, Charlson, MAP coverage)", "238", "51"),
                    (cs.VASO_MODEL, cs.PRIMARY, "255", "51"),
                    (cs.VASO_MODEL, "Base adjustment (age, sex, Charlson)", "300", "62")])}
    _check(t, ctx, E09)


def test_09e_day2_analysis_not_in_both_windows_without_a_day2_value():
    # main / day-2 analysis of both models: (vaso main - hypo main) - (vaso day 2 - hypo day 2) = 55 - 50 = 5
    # (every other cell 0 or >= 11, so the earlier rules found nothing)
    ctx = {B07: _lm(_models(72, "300", "62", "270", "62", "200"))}
    day2 = "Day-2 non-cardiovascular SOFA added"
    t = {E09: _09e([(cs.HYPO_MODEL, cs.PRIMARY, "200", "40"), (cs.HYPO_MODEL, day2, "185", "40"),
                    (cs.HYPO_MODEL, "Base adjustment (age, sex, Charlson, MAP coverage)", "230", "51"),
                    (cs.VASO_MODEL, cs.PRIMARY, "255", "51"), (cs.VASO_MODEL, day2, "235", "51"),
                    (cs.VASO_MODEL, "Base adjustment (age, sex, Charlson)", "300", "62")])}
    _check(t, ctx, E09)


def test_09e_hospice_discharges_not_in_both_windows():
    # hospice discharges by day 30: 12 among the hypotension model's, 17 among the vasopressor model's -> 5
    ctx = {B07: _lm(_models(72, "300", "62", "270", "62", "200"))}
    hosp = "Hospice discharge counted as death"
    t = {E09: _09e([(cs.HYPO_MODEL, cs.PRIMARY, "200", "40"), (cs.HYPO_MODEL, hosp, "200", "52"),
                    (cs.HYPO_MODEL, "Base adjustment (age, sex, Charlson, MAP coverage)", "230", "51"),
                    (cs.VASO_MODEL, cs.PRIMARY, "255", "51"), (cs.VASO_MODEL, hosp, "255", "68"),
                    (cs.VASO_MODEL, "Base adjustment (age, sex, Charlson)", "300", "62")])}
    _check(t, ctx, E09)


# ---- 08a / 08b: missing values and vasopressors of every patient -------------------------------------------

SEV1 = "Severity on arrival (day 1: 6 h before to 24 h after ED arrival)"
LAB1 = "Laboratory values, first on day 1 (6 h before to 24 h after ED arrival)"
SEV2 = "Severity 24 h after ED arrival (day 2: 24–48 h)"
HEMO24 = "Hemodynamics, hours 0–24 after ED arrival"
HEMO72 = "Hemodynamics, hours 0–72 after ED arrival (in-hospital hours)"


def test_08b_missing_lactate_outside_the_kept():
    # no SOFA missing, 35 without a first lactate; 07b 300 kept at 24 h, 09n 270 complete cases: 35 - 30 = 5 not kept
    ctx = {**_05a(360), A07: _07a([(24, 300, 36, 24)]), B07: _lm(_models(24, "300", "60", "300", "60", "150")),
           **_08(rows_b=[(SEV1, "SOFA without the cardiovascular component, day 1", [0] * 6),
                         (LAB1, "Lactate (mmol/L)", [35, 11, 24, 13, 11, 0])])}
    t = {N09: _lm(_models(24, "270", "49", "270", "49", "135"))}
    _check(t, ctx, N09)


def test_08b_missing_map_in_0_24_h_outside_the_kept():
    # 08b: 35 without a MAP value in 0-24 h; 07b: 330 kept at 24 h, 300 with a MAP hour: 35 - 30 = 5 not kept
    ctx = {**_05a(360), A07: _07a([(24, 330, 18, 12)]), B07: _lm(_models(24, "330", "78", "300", "67", "150"))}
    t = _08(rows_b=[(HEMO24, "Mean MAP (mmHg)", [35, 11, 24, 13, 11, 0])])
    ctx[A08] = t.pop(A08)
    _check(t, ctx, B08)


def test_08b_missing_day2_sofa_outside_the_09e_patients():
    # 08b: 33 without a day-2 SOFA; 09e: of the 255 main vasopressor patients, 227 have one: 33 - 28 = 5
    ctx = {**_05a(360), A07: _07a([(72, 300, 36, 24)]), B07: _lm(_models(72, "300", "60", "270", "60", "200")),
           **_08(rows_b=[(SEV2, "SOFA without the cardiovascular component, day 2", [33, 11, 22, 11, 11, 0])])}
    day2 = "Day-2 non-cardiovascular SOFA added"
    t = {E09: _09e([(cs.VASO_MODEL, cs.PRIMARY, "255", "49"), (cs.VASO_MODEL, day2, "227", "38"),
                    (cs.VASO_MODEL, "Base adjustment (age, sex, Charlson)", "300", "60")])}
    _check(t, ctx, E09)


def test_08a_deaths_with_a_vasopressor_and_09l_receiving_at_24_h():
    # 08a: 40 in-hospital deaths with a vasopressor in 0-72 h; 09l: 33 of the deaths 72 h to day 30 receiving one at
    # 24 h, and no late deaths (04a / 08a deaths = died before 72 h + 07b's deaths): 40 - 33 = 7
    ctx = {**_05a(360), A07: _07a([(72, 300, 36, 24)]), B07: _lm(_models(72, "300", "60", "300", "60", "200")),
           **_08(rows_a=[(HEMO72, "Any vasopressor, n (%)", [245, 40, 205, 160, 31, 14])])}
    t = {L09: _09l({DIED: 60, ALIVE: 240}, {DIED: [33, 33, 33], ALIVE: [120, 120, 120]})}
    _check(t, ctx, L09)


# ---- notes, figures, and shown numbers that do not fit --------------------------------------------------------

def test_a_constant_exposure_note_says_exposed_equals_patients():
    # 07b: 150 of 300 exposed; 09n: 145 complete cases, all exposed (not fitted) -> 5 exposed without both values
    ctx = {B07: _lm(_models(72, "300", "60", "270", "49", "150"))}
    t = {N09: _lm(_models(72, "145", "30", "130", "30", "145",
                          any_note="not fitted: the exposure is the same for every patient"))}
    out = _check(t, ctx, N09)[N09]
    anyv = out["Exposure"].str.startswith("Any vasopressor")
    nee = out["Exposure"].str.startswith(("Mean NEE", "Any vasopressor"))
    assert (out.loc[anyv, "Exposure in these patients"] == "—").all()
    assert (out.loc[nee, "Patients"] == "—").all()           # = the exposed count, by the note: hidden with it


def test_not_fitted_notes_bound_the_hidden_counts():
    t = _lm(_models(24, "300", "60", "270", "49", "150"))
    t.loc[0, ["Patients", "Deaths", "HR"]] = ["—", "—", None]
    t.loc[0, "Note"] = "not fitted: fewer than 11 patients have every value the model needs"
    t.loc[2, ["Deaths", "HR"]] = ["—", None]
    t.loc[2, "Note"] = "not fitted: needs >= 20 deaths"
    g = build_grid({N09: t})
    ineq = {(tuple(terms), rhs) for terms, rhs in g.inequalities}
    assert (((N09, 0, "Patients"),), 10.0) in ineq and (((N09, 2, "Deaths"),), 19.0) in ineq


def test_shown_numbers_that_contradict_the_sums_fail_closed():
    # 09n: 90 of 250 complete cases exposed, 07b 150 of 300: 60 exposed without both values, more than the 50 kept
    # without them
    msgs = audit_tables({B07: _lm(_models(72, "300", "60", "270", "49", "150")),
                         N09: _lm(_models(72, "250", "45", "230", "34", "90"))})
    assert any("do not fit" in m for m in msgs)


def test_09l_has_no_count_of_patients_with_a_map_value():
    assert "Patients with a MAP value" not in cs.BURDEN_VASO_COLUMNS


def test_d2_reads_counts_next_to_a_hidden_original_and_the_09o_fallback(tmp_path):
    from utils.figures import severity_forest
    d2 = _d2()
    svg = tmp_path / "X_09o_a.svg"
    svg.write_text("<svg><text>7 of —</text><text>— of 300</text></svg>", encoding="utf-8")
    assert d2.figure_counts(svg) == ["7 of —"]
    t = _lm(_models(24, "300", "60", "270", "49", "150"))
    t.loc[2, "Patients"] = "7"                      # unprotected on purpose: the figure must show it so D2 sees it
    fig = severity_forest(t, None, footnote="{counts}")
    out = tmp_path / "X_09o_b.svg"
    fig.savefig(out)
    plt.close(fig)
    assert "n = 7" in out.read_text(encoding="utf-8") and d2.figure_counts(out) == ["n = 7"]
    assert np.isfinite(1.0)


# ---- second round (2026-12-14): two landmarks ------------------------------------------------------------------
# The engine sees a count a reader gets by subtracting two shown counts only if it is a count of the grid, so every
# nesting of the counts of the 24 h and 72 h landmarks has its own rest count (utils.disclosure_specs._cross_landmarks).
# Each case: kept 300 at 24 h (36 died, 24 discharged alive before), 260 at 72 h (20 died, 20 discharged in between;
# 07b's deaths: 60 at 24 h, 40 at 72 h). Every number is invented, and only the rest count of the case is 1-10.

A07_2L = [(24, 300, 36, 24), (72, 260, 56, 44)]
B07_2L = _models(24, "300", "60", "245", "44", "135") + _models(72, "260", "40", "238", "40", "150")


def _cross_case(name):
    """(tables, context, the table protection must change) of each finding of the second review."""
    if name == "B1":     # no MAP hour in 0-72 h implies none in 0-24 h: 07b's kept without MAP 37 and 30 -> 7
        return {B07: _lm(_models(24, "300", "60", "263", "45", "150") + _models(72, "260", "40", "230", "25", "150"))}, {}, B07
    if name == "B3":     # no vasopressor in 0-72 h implies none in 0-24 h: 07b's unexposed 157 and 150 -> 7
        return {B07: _lm(_models(24, "300", "60", "300", "60", "143") + _models(72, "260", "40", "260", "40", "110"))}, {}, B07
    if name == "B2":     # 08a, every patient exposed in 0-24 h / 0-72 h: not kept and exposed 37 and 42 -> 5
        ctx = {**_05a(360), A07: _07a(A07_2L),
               B07: _lm(_models(24, "300", "60", "300", "60", "133") + _models(72, "260", "40", "260", "40", "150"))}
        t = _08(rows_a=[(HEMO24, "Any vasopressor, n (%)", [170, 50, 120, 102, 18, 0]),
                        (HEMO72, "Any vasopressor, n (%)", [192, 61, 131, 113, 18, 0])])
        return t, ctx, A08
    if name == "B7":     # 09c's 238 with MAP in both windows had a MAP hour in 0-24 h: 07b's 245 - 238 = 7
        t = {C09: _09c({"Remained lower": 60, "Became higher": 60, "Became lower": 60, "Remained higher": 58},
                       {"Neither window": 110, "Early window only": 40, "Later window only": 30, "Both windows": 80})}
        return t, {B07: _lm(B07_2L)}, C09
    if name == "B8":     # 08b, no MAP hour in 0-24 h / 0-72 h (79 each): not kept with a MAP hour 36 and 43 -> 7
        ctx = {**_05a(360), A07: _07a(A07_2L), B07: _lm(B07_2L)}
        t = _08(rows_b=[(HEMO24, "Mean MAP (mmHg)", [79, 28, 51, 30, 21, 0]),
                        (HEMO72, "Mean MAP (mmHg)", [79, 28, 51, 30, 21, 0])])
        ctx[A08] = t.pop(A08)
        return t, ctx, B08
    raise KeyError(name)


def test_07b_patients_without_map_at_the_two_landmarks():
    _check(*_cross_case("B1"))


def test_07b_unexposed_at_the_two_landmarks():
    _check(*_cross_case("B3"))


def test_08a_exposed_patients_not_kept_at_the_two_landmarks():
    _check(*_cross_case("B2"))


def test_09c_map_in_both_windows_and_07b_map_patients_at_24_h():
    _check(*_cross_case("B7"))


def test_08b_map_patients_not_kept_at_the_two_landmarks():
    _check(*_cross_case("B8"))


def test_the_72_h_relations_hold_when_only_24_h_is_configured():
    # notebook 09 uses the 72 h kept even when 72 is not a configured landmark (B4)
    t, ctx, _ = _cross_case("B7")
    g = build_grid({**ctx, **t}, {"landmark_hours": [24]})
    assert {"nomap_rest_all_24_72", "both_rest_all_24_72", "unexp_rest_24_72"} <= set(g.shared)


def test_early_leavers_may_have_a_day2_value():
    # The day-2 window is not cut at discharge, so data recorded after discharge can give a patient who died before
    # 24 h a day-2 value: 08b's day-2 rows are not tied to them (no 'do not fit', no stop at such a site)
    ctx = {**_05a(360), A07: _07a([(24, 300, 36, 24)]), B07: _lm(_models(24, "300", "60", "300", "60", "150"))}
    t = _08(rows_b=[(SEV2, "SOFA without the cardiovascular component, day 2", [22, 11, 11, 0, 11, 0])])
    assert not any("do not fit" in m for m in audit_tables({**ctx, **t}))


def test_map_after_discharge_is_not_tied_to_invalid_survival_times():
    # MAP hours are not cut at discharge (unlike NEE): a patient not kept at 24 h with a MAP hour only in 24-72 h
    # need not have an invalid survival time
    t, ctx, _ = _cross_case("B8")
    g = build_grid({**ctx, **t})
    excl = {g.shared[k] for k in ("excl_deaths", "excl_surv", "excl_total") if k in g.shared}
    nkml = {g.shared[k] for k in g.shared if k.startswith("nkml_")}
    assert nkml and not any(tot in excl and nkml.intersection(parts) for tot, parts, _ in g.constraints)


def _05a_excl(n, excl):
    return {A05: pd.DataFrame({"Reason": ["Final analytic cohort", "Missing time zero or discharge/death time",
                                          "Total excluded", "Valid survival time"],
                               "Patients": [str(n), str(excl), str(excl), str(n - excl)]})}


def _05b_status(n_valid, rows):
    """05b (invented): rows = {hour: (died, discharged alive, still in hospital)}."""
    from utils.survival import STATUS_ALL, STATUS_COLUMNS, STATUSES
    out = [[0, "Time zero", STATUS_ALL, f"{n_valid:,}", "", "", ""]]
    for t, vals in rows.items():
        label = f"{t} h (landmark)" if t in (24, 72) else f"Day {t // 24}"
        for status, k in zip(STATUSES, vals):
            pct = 100 * k / n_valid
            out.append([t, label, status, f"{k:,}", round(pct, 1), round(max(pct - 3, 0), 1), round(min(pct + 3, 100), 1)])
    return {"05b_outcome_status": pd.DataFrame(out, columns=STATUS_COLUMNS)}


def test_in_hospital_deaths_not_counted_by_day_30():
    # 08a: 96 in-hospital deaths; 05b: 92 died by day 30 among the 345 with a valid survival time (15 invalid):
    # 96 - 92 = 4 died after day 30 or have an invalid survival time (each part alone unknown)
    ctx = {**_05a_excl(360, 15), **_05b_status(345, {24: (30, 20, 295), 72: (50, 40, 255), 168: (65, 65, 215),
                                                     336: (80, 95, 170), 720: (92, 130, 123)})}
    _check(_08(), ctx, A08)


def test_exposed_not_kept_at_72_h_other_than_the_early_exposed_who_left():
    # the exposed who left between the landmarks (09c / 07b: exposed_early_gone_24_72) are among 08a's exposed not
    # kept at 72 h: the rest is a count of the grid (generic reader on an invented site, 2026-12-14)
    t, ctx, _ = _cross_case("B2")
    g = build_grid({**ctx, **t})
    s = g.shared
    assert (s["exposed_not_kept_72"], (s["xg_24_72"], s["enk_o_24_72"])) in {(c[0], tuple(c[1])) for c in g.constraints}
