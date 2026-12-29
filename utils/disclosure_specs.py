"""Which cells of each shared table add up to which - one spec per output code.

A spec reads the formatted tables (exactly what a reader sees) and tells the engine in
utils/disclosure.py which counts sum to which totals and which counts have an implied
complement. `protect_tables` runs every spec whose tables are present, hides what must be
hidden, and returns the protected tables. Notebooks call it through utils.outputs.write_tables.

Study-wide counts link the tables of different notebooks: the cohort size N is the last row of
01b, the N row of 04a, the first row of 05a and 05f and the Total of 06c. Each such count is ONE
cell of the grid (`_shared`), so a reader who combines tables can be modelled too:
    N          cohort size                 01b, 01d (sources of time zero), 04a, 05a, 05f, 06c, D1b
    N_died     in-hospital deaths          04a, 06c ('Expired')
    N_valid    valid survival time         05a, 05b (time zero; and died + discharged + still at each time), 07a
    excl_total invalid survival time       05a
    with_map / no_map   >= 1 / no MAP hour in 0-72 h   03a, 05f, D1b
    any_vaso   patients with NEE > 0 in 0-72 h         03a
    kept_L     alive and in hospital at L  05b ('Still in hospital' at L h), 07a, 07b (NEE models)
    died_before_L / disch_before_L         07a
    deaths_L   deaths L to day 30          07b (NEE models)
    exposed_L  any vasopressor in 0-L h    07b ('Any vasopressor', NEE model = every kept patient)
    map_patients_L / map_deaths_L          07b (MAP models); map_patients_72 = the 07d bins
    map_hdeaths_72                         in-hospital deaths (any time) of the 07d patients
    any_vaso_24  NEE > 0 in 0-24 h (all patients)    08a ('Any vasopressor', hours 0-24, Overall)
    exposed_early_72  kept at 72 h, NEE > 0 in 0-24 h  09c ('Early window only' + 'Both windows')
    exposed_later_72  kept at 72 h, NEE > 0 in 24-72 h 09c ('Later window only' + 'Both windows'); 09l's
                      receiving at 24 / 48 h are among them (and among exposed_72)
    alive30_72    kept at 72 h without death by day 30 (kept_72 - deaths_72)   09a / 09l outcome groups;
                  map_alive30_72 / both_alive30_72 the same among map_patients_72 / both_72
    lmap_72_<died|alive>_<a>_<b>  a 72 h outcome group's patients with a MAP value in block a-b h   09a's
                  burden medians (09j's too for the deaths 72 h to day 30), 09l's per-block counts (2026-12-14)
    htn_<col> / nohtn_<col>   prior hypertension yes / no   04a (Comorbidities: Hypertension)
    disp_hospice  hospice discharges           06c, 08a (Hospice N)
    osh_kept4b    transfers from another hospital ('osh') kept at 01b step 4b   01f; 08a's transfers are among them
    cif_<status>_<hour>  died / discharged alive / still in hospital by that hour   05b
    rec_<step>    vasopressor / MAP records at each step of notebook 03     03a, D1a, D1c, D1d, D1e
    Lattice of the kept at L (_kept_lattice, review 2026-12-14), each count also split by severity: suffix _sev =
                  both day-1 severity values (the complete cases of 09n and 09e's main models), _inc = not both:
                  kept_L, deaths_L (by day 30), alive30_L, hdeaths_L (in-hospital, any time), ksurv_L (discharged
                  alive), late_L (in-hospital death after day 30); the same with prefix map_ / nomap_ (>= 1 / no MAP
                  hour in 0-L h; map_patients_L for all of them) and at 72 h both_ / mnb_ / knb_ (09's both windows)
                  09n = kept_L_sev / deaths_L_sev and map_patients_L_sev / map_deaths_L_sev, 09e = kept_72(_sev) /
                  deaths_72(_sev) and both_72(_sev) / both_deaths_72(_sev)
    exposed_L_sev / exposed_L_inc (and unexposed_)   any vasopressor in 0-L h by severity layer   09n ('Any vasopressor')
    died_L1_L2 / disch_L1_L2   died / discharged alive between two landmarks (also _sev / _inc)
    Two landmarks L1 < L2 (_cross_landmarks, second review 2026-12-14; p = L1_L2), one rest count per nesting:
                  gone_p = died_p + disch_p; nomap_rest_<out>_p (no MAP hour by L2 -> none by L1), both_rest_<out>_p
                  (MAP values in both windows of 09 -> a MAP hour by 24 h); xk_p / xg_p (kept at L1 and exposed by L1,
                  then kept at L2 = exposed_early_72 / gone = exposed_early_gone_24_72), lo_p (kept at L2, exposed only
                  between the landmarks), ug_p (gone, not exposed), unexp_rest_p = lo_p + ug_p; every patient (08a,
                  03a): ugl_p / ugn_p, nkl_p / nkn_p, enk_rest_p, vlo_p; 24 h / 72 h MAP classes mk / nk / fl /
                  m24o_<out>_p, mgd / mgs / ngd / ngs_p, per 08b column gml / gnone / nkml / nknone / mnk_rest / mo_p_<col>,
                  with_map24_<col>, map_not_kept_L_<col>; split by severity layer (_sev / _inc) where 09n splits them
    N_surv     discharged alive, every cohort patient     08 ('Survived' column; N = N_died + N_surv)
    deaths_rest_30 / disch_rest_30   in-hospital deaths / discharges alive not counted by 05b's day 30 (an invalid
                  survival time, or after day 30); enk_o_L1_L2 the exposed not kept at L2 other than xg
    nonboth_deaths_72_h<t> / _after_h<t>   deaths by day 30 of the kept at 72 h without MAP values in both windows,
                  by / after hour t (05b's days 7 and 14; 09g has those in both windows)
    miss_<lac|sofa1|sofa2|map24|map72>_<Overall|Died|Survived>   08b's missing first lactate, day-1 / day-2 SOFA,
                  0-24 / 0-72 h MAP (D8_SHARED_MISSING); _kept_L_<col> / _notkept_L_<col> their kept / not-kept parts,
                  nomap_not_kept_L(_<col>) the not kept without a MAP hour; nk_deaths_L / nk_surv_L / notkept_L the
                  not kept at L (invalid survival time, died or discharged alive before L) by in-hospital death
    any_vaso_Died / any_vaso_Survived   NEE > 0 in 0-72 h by in-hospital death   08a (hours 0-72), 09l's receiving
Medians are shown only from >= 11 patients with a value (Grid.median): 08a's from the patients with a value
of the same 08b row (column N - missing), 09a's / 09j's from the patients of a group (07a / 07b counts),
09a's burden medians (and 09j's of the deaths 72 h to day 30) and 09l's means from the group's patients with a
MAP value in the block (lmap_72_*).
And unseen ones that tie them together (spec_links): deaths among valid / invalid survival times,
in-hospital deaths among those kept at L (by day 30 and later, with and without MAP). Counts are
never negative, which the engine also uses (utils/disclosure.py).
By default (user decision 2026-12-28) every table is protected, and audited by D2, by itself (`table_units`; 00a-00d
count as one table, and so do 08a and 08b): the links above then only join counts within one table. A count of 1-10
can often still be worked out by combining tables. The rest of this paragraph is for a site that sets
protect_across_tables = true:
Each notebook protects its own tables with the tables of the earlier notebooks as fixed context
(they are already written: `context`), and D2 re-audits each finished folder as one grid.
Counts of a later table that an earlier notebook must allow for are passed to it (`public`): the 72 h counts of 07b
to notebook 05, and the zeros of 08b's missing-MAP rows to notebook 07 (a zero is always shown, so notebook 08 could
not hide it; site report, 2026-12-28).

Scope: every table with counts, record counts included (user decision 2026-12-12: 00a-00d, 03a records,
D1a and D1c-D1e are protected like the patient tables). Only the hourly tables (06a, 06b) keep the primary
rule alone: they show no patient counts. No exception for numbers at risk any more (05b is the outcome-status
table since 2026-12-12, protected like the others).

Priorities: 9 = never hide (cohort size, totals that are published elsewhere anyway),
4 = the counts of the last landmark (72 h: the cohort of 07d and notebook 09), hidden after the 24 h ones,
3 = hide only if nothing else works (main funnel / landmark counts), 1 = default.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from utils.disclosure import CONST, MASKED, MIN_CELL, PRIMARY, SHOWN, Grid, plain_loc
from utils.tables import NON_REFERENCE_LEVELS, REFERENCE_LABEL

KEEP, MAIN = 9, 3
LAST_LM = 4      # counts of the last landmark (72 h: the cohort of 07d and notebook 09): hidden after the 24 h ones
FIGURE_09M = 8   # 09l's cells (figure 09m): pinned too (_pin), shown again first when the clean-up allows it
CIF_KEYS = {"Died in hospital": "died", "Discharged alive": "disch", "Still in hospital": "still"}   # 05b statuses
CIF_PCT_COLS = ["%", "95% CI low (%)", "95% CI high (%)"]
PERSON_TABLES = ("hospitalization", "patient")   # tables with one row per encounter / patient


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------

def _shared(g: Grid, pub: dict, key: str):
    """The one cell of a study-wide count (see the module docstring). Known if the notebook passed
    it in `public`, otherwise unseen until a table shows it (linked with g.same)."""
    if key not in g.shared:
        g.shared[key] = g.const(pub[key]) if pub.get(key) is not None else g.hidden()
    return g.shared[key]


def _text(df: pd.DataFrame, col: str) -> pd.Series:
    """A label column as text; empty and missing cells (CSV read-back) are both ''."""
    return df[col].fillna("").astype(str).str.strip()


def _starts(df: pd.DataFrame, col: str, prefix: str) -> list:
    return list(df.index[_text(df, col).str.startswith(prefix.strip())])


def _first(df, col, prefix):
    r = _starts(df, col, prefix)
    return r[0] if r else None


def _link(g: Grid, cell, name: str, row, cols) -> None:
    """When `cell` is hidden for protection, hide these cells of its row too (e.g. its %)."""
    if cell is not None and g.cells[cell].where is not None:
        g.cells[cell].links += [(name, row, c) for c in cols if c in g.tables[name].columns]


def _once(g: Grid, tag) -> bool:
    """True the first time a relation tagged `tag` is added to this grid: relations that several specs need (e.g.
    a landmark's lattice of kept-patient counts) are added once."""
    done = g.__dict__.setdefault("_spec_done", set())
    if tag in done:
        return False
    done.add(tag)
    return True


def _lm(L) -> int:
    """A landmark hour as written in a table ('24', 24, '24.0') -> 24."""
    return int(float(str(L).strip()))


# The patients kept at a landmark L (alive and in hospital at L) as a lattice of study-wide counts (review of the
# severity-adjusted models, 2026-12-14: 07b and 09n / 09e show the same patients split two ways, with and without
# the two severity values; each split of a split must be a count of the grid, or a difference of differences, e.g.
# the kept without a MAP hour and without both severity values, goes unseen). Three ways to split them:
#   class:    kept = map (>= 1 MAP hour in 0-L h, 07b's MAP models) + nomap; at 72 h also map = both (MAP values in
#             both windows of notebook 09) + mnb, and knb (kept, not both) = mnb + nomap
#   outcome:  all = d30 (death by day 30, 07b's deaths) + alive30; alive30 = hs (discharged alive) + late (in-hospital
#             death after day 30); hd (in-hospital death at any time) = d30 + late
#   severity: all = sev (both severity values: non-cardiovascular SOFA and first lactate on day 1, the complete cases
#             of 09n and of 09e's main models) + inc (without one of them)
LATTICE_OUTCOMES = ("all", "d30", "alive30", "hd", "hs", "late")
SEV_LAYERS = ("", "sev", "inc")
L9 = 72        # notebook 09's landmark (utils.course.LANDMARK_H)


def _kkey(cls: str, out: str, L, layer: str = "") -> str:
    """Name of a lattice count: class kept / map / nomap (at 72 h also both / mnb / knb), outcome, severity layer.
    The names of the whole layer are those used since 2026-12-12 (kept_L, deaths_L, map_patients_L, nomap_hsurv_L,
    both_deaths_72, ...)."""
    names = {"d30": "deaths", "alive30": "alive30", "hd": "hdeaths", "hs": "hsurv", "late": "late"}
    if cls == "kept":
        base = {"all": "kept", "hs": "ksurv"}.get(out, names.get(out))
    elif out == "all":
        base = "map_patients" if cls == "map" else cls
    else:
        base = f"{cls}_{names[out]}"
    return f"{base}_{_lm(L)}" + (f"_{layer}" if layer else "")


def _kept_lattice(g: Grid, pub: dict, L) -> None:
    """The sums of the lattice of the patients kept at L (see LATTICE_OUTCOMES), every one in every severity layer,
    and exposure x severity (09n's 'Any vasopressor': exposed among the complete cases)."""
    L = _lm(L)
    if not _once(g, ("lattice", L)):
        return
    S = lambda k: _shared(g, pub, k)   # noqa: E731
    K = lambda cls, out, layer="": S(_kkey(cls, out, L, layer))   # noqa: E731
    classes = ("kept", "map", "nomap") + (("both", "mnb", "knb") if L == L9 else ())
    for layer in SEV_LAYERS:
        for cls in classes:
            g.add(K(cls, "all", layer), [K(cls, "d30", layer), K(cls, "alive30", layer)])
            g.add(K(cls, "alive30", layer), [K(cls, "hs", layer), K(cls, "late", layer)])
            g.add(K(cls, "hd", layer), [K(cls, "d30", layer), K(cls, "late", layer)])
            g.add(K(cls, "all", layer), [K(cls, "hd", layer), K(cls, "hs", layer)])
        for out in LATTICE_OUTCOMES:
            g.add(K("kept", out, layer), [K("map", out, layer), K("nomap", out, layer)])
            if L == L9:
                g.add(K("map", out, layer), [K("both", out, layer), K("mnb", out, layer)])
                g.add(K("knb", out, layer), [K("mnb", out, layer), K("nomap", out, layer)])
                g.add(K("kept", out, layer), [K("both", out, layer), K("knb", out, layer)])
    for cls in classes:
        for out in LATTICE_OUTCOMES:
            g.add(K(cls, out), [K(cls, out, "sev"), K(cls, out, "inc")])
    for layer in ("sev", "inc"):
        g.add(K("kept", "all", layer), [S(f"exposed_{L}_{layer}"), S(f"unexposed_{L}_{layer}")])
    for x in ("exposed", "unexposed"):
        g.add(S(f"{x}_{L}"), [S(f"{x}_{L}_sev"), S(f"{x}_{L}_inc")])


_NEEDS_DEATHS = re.compile(r"needs >= (\d+) deaths")


def _note_rules(g: Grid, t: pd.DataFrame, i, p, d, x=None, x_col: str = "Exposure in these patients") -> None:
    """What a 'not fitted' note of a landmark Cox model (07b, 09n) tells a reader (review 2026-12-14): 'fewer than
    11 patients' -> patients <= 10; 'needs >= X deaths' -> deaths <= X - 1; 'the exposure is the same for every
    patient' next to the exposed count of 'Any vasopressor' -> exposed = patients unless it reads 0 (a hidden count
    is never 0: zeros are always shown)."""
    note = str(t.at[i, "Note"]).strip() if "Note" in t.columns else ""
    if not note.startswith("not fitted"):
        return
    if note.startswith("not fitted: fewer than") and p is not None:
        g.leq({p: 1.0}, MIN_CELL - 1)
    m = _NEEDS_DEATHS.search(note)
    if m and d is not None:
        g.leq({d: 1.0}, int(m.group(1)) - 1)
    if (x is not None and p is not None and "the same for every patient" in note
            and not str(t.at[i, x_col]).strip().startswith("0")):
        g.same(x, p)


def _sum_of(g: Grid, parts: list):
    """An unseen cell holding the sum of these cells (None members ignored); 0 (known) when there are none."""
    parts = [x for x in parts if x is not None]
    if not parts:
        return g.const(0)
    total = g.hidden()
    g.add(total, parts)
    return total


def _funnel(g, name, df, label_col, count_col, final_prefix):
    """A funnel of main steps with indented 'excluded:' rows between them: each step = the next
    step + the exclusions between them. Returns {row: cell} of the main steps."""
    is_excl = _text(df, label_col).str.startswith("excluded:")
    mains = [i for i in df.index if not is_excl[i]]
    final = _first(df, label_col, final_prefix)
    enc = {i: g.count(name, i, count_col, priority=KEEP if i in (final, mains[0]) else MAIN, nan="none")
           for i in mains}
    _pin(g, enc.get(final))      # the cohort size, which later tables show too: hide the steps before it instead
    excl = {k: [g.count(name, j, count_col, nan="none") for j in df.index if mains[k - 1] < j < mains[k] and is_excl[j]]
            for k in range(1, len(mains))}
    link = {k: g.hidden() for k in excl if not excl[k]}      # a step with no listed exclusion
    # Each step: previous = this step + its exclusions. Longer spans are checked as sums only
    # (a reader reaches them by chaining the steps).
    for a in range(len(mains)):
        for z in range(a + 1, len(mains)):
            between = [c for k in range(a + 1, z + 1) for c in (excl[k] or [link[k]])]
            g.add(enc[mains[a]], [enc[mains[z]], *between], derive=(z == a + 1))
    return enc, final


# ----------------------------------------------------------------------------------------------
# 00 data checks
# ----------------------------------------------------------------------------------------------

def spec_00(g, pub):
    """00a rows per table; 00b filled values per column (the empty ones are implied); 00c rows per category
    value, which add up to the table's rows (GROUP BY lists every value, an empty one too); 00d hospitalizations
    per admission year. Every table, records included (user decision 2026-12-12: protect record counts too)."""
    a_name, a = g.table("00a")
    rows = {}
    if a is not None:
        for i in a.index:
            rows[a.at[i, "Table"]] = g.count(a_name, i, "Rows", priority=KEEP, nan="none")
    b_name, b = g.table("00b")
    if b is not None:
        for i in b.index:
            table = b.at[i, "Table"]
            if rows.get(table) is not None:
                filled = g.count(b_name, i, "Non-empty values", nan="none")
                g.complement(rows[table], filled)          # the empty ones are implied
                _link(g, filled, b_name, i, ["% filled"])
    c_name, c = g.table("00c")
    if c is not None and rows:
        for (table, _col), grp in c.groupby(["Table", "Column"], sort=False):
            # Rows added for a study value that is missing ('NOT FOUND', 'ONLY IN ANOTHER CASE') are not values.
            grp = grp[~grp["Used by this study"].astype(str).isin(["NOT FOUND", "ONLY IN ANOTHER CASE"])]
            g.add(rows.get(table), [g.count(c_name, i, "Rows", nan="none") for i in grp.index])
    d_name, d = g.table("00d")
    if d is not None and rows.get("hospitalization") is not None:
        # The years, plus the hospitalizations with no admission time, add up to the table's rows.
        yrs = _starts(d, "Measure", "Hospitalizations admitted in") + _starts(d, "Measure", "Hospitalizations with no")
        g.add(rows["hospitalization"], [g.count(d_name, i, "Value", nan="none") for i in yrs])


# ----------------------------------------------------------------------------------------------
# 01 cohort funnel
# ----------------------------------------------------------------------------------------------

def spec_01(g, pub):
    S = lambda key: _shared(g, pub, key)   # noqa: E731
    name, b = g.table("01b")
    if b is not None:
        enc, final = _funnel(g, name, b, "Step", "Encounters", "FINAL")
        if final is not None:
            g.same(enc[final], _shared(g, pub, "N"))
        # Step 4 (ICU stay) and 4b (ICU within 24 h) and the exclusion between them: the 01e / 01f audit counts.
        i4, i4b = _first(b, "Step", "At least one ICU stay"), _first(b, "Step", "ICU admission within")
        if i4 is not None and i4b is not None and i4 in enc and i4b in enc:
            g.same(enc[i4], S("icu_any"))
            g.same(enc[i4b], S("icu_kept"))
            between = [j for j in b.index if i4 < j < i4b]
            if between:
                g.same(g.count(name, between[0], "Encounters", nan="none"), S("icu_left"))
        i_noed = _first(b, "Step", "excluded: no ED visit")
        if i_noed is not None:   # step 2's arrest-coded encounters with no ED visit: 01f's first column is among them
            g.same(g.count(name, i_noed, "Encounters", nan="none"), S("step2_no_ed"))
    e_name, e = g.table("01e")
    if e is not None:   # audit of step 4b (user request 2026-12-12)
        lab = _text(e, "Group")
        cell = lambda i: g.count(e_name, i, "Encounters", nan="none")   # noqa: E731
        top = [i for i in e.index if not lab[i].startswith(("…", "of these"))]
        rows = {k: _first(e, "Group", k) for k in ("At least one ICU stay", "First ICU admission 0 to",
                                                    "First ICU admission before", "First ICU admission more than",
                                                    "ED arrival or ICU admission time missing")}
        if None not in rows.values():
            g.same(cell(rows["At least one ICU stay"]), S("icu_any"))
            g.same(cell(rows["First ICU admission 0 to"]), S("icu_kept"))
            left = [cell(rows[k]) for k in ("First ICU admission before", "First ICU admission more than",
                                            "ED arrival or ICU admission time missing")]
            g.add(S("icu_left"), left)
            g.add(S("icu_any"), [S("icu_kept"), S("icu_left")])
            for k, i in enumerate(top):                       # each group = its '…' bins; 'of these' rows are parts
                below = [j for j in e.index if i < j < (top[k + 1] if k + 1 < len(top) else float("inf"))]
                bins = [cell(j) for j in below if lab[j].startswith("…")]
                if bins:
                    g.add(cell(i), bins)
                for j in below:
                    if lab[j].startswith("of these"):
                        g.add(cell(i), [cell(j), g.hidden()])
    f_name, f = g.table("01f")
    if f is not None:   # admission types (user request 2026-12-12): each column adds up to its Total row
        tot = _first(f, "Admission type", "Total")
        if tot is not None:
            for col in f.columns[1:]:
                total = g.count(f_name, tot, col, nan="none")
                g.add(total, [g.count(f_name, i, col, nan="none") for i in f.index if i != tot])
                if str(col).startswith("Kept at 01b step 4b"):
                    g.same(total, S("icu_kept"))
                    osh = _first(f, "Admission type", "osh")
                    if osh is not None:                # 08a's transfers (the cohort) are among them
                        g.same(g.count(f_name, osh, col, nan="none"), S("osh_kept4b"))
                elif str(col).startswith("Left out at 01b step 4b"):
                    g.same(total, S("icu_left"))
                elif "no ED row" in str(col):          # adults with an ICU stay among 01b's step-2 'no ED visit'
                    g.add(S("step2_no_ed"), [total, g.hidden()])
    h_name, h = g.table("01g")
    if h is not None:   # follow-up of 01e / 01f (user request 2026-12-12): each section adds up to its column's count
        sec = _text(h, "Section")
        top = _first(h, "Section", "Encounters")
        e_lab = _text(e, "Group") if e is not None else None
        f_lab = _text(f, "Admission type") if f is not None else None
        f_col = next((c for c in f.columns[1:] if "no ED row" in str(c)), None) if f is not None else None

        def f_cell(value):                             # 01f, first column (no ED row), one admission-type row
            rows = [i for i in f.index if f_lab[i] == value] if f_col is not None else []
            return g.count(f_name, rows[0], f_col, nan="none") if rows else None

        no_ed = []
        for col in (h.columns[2:] if top is not None else []):
            total = g.count(h_name, top, col, nan="none")
            for s in dict.fromkeys(x for x in sec if x and x != "Encounters"):
                g.add(total, [g.count(h_name, i, col, nan="none") for i in h.index if sec[i] == s])
            c = str(col)
            if c.startswith("Kept at 01b step 4b"):
                g.same(total, S("icu_kept"))
            elif c.startswith("First ICU admission") and e is not None:
                want = c.removeprefix("First ICU admission ").removesuffix(" ED arrival")
                rows = [i for i in e.index if e_lab[i] in (c, f"… {want}")]
                if rows:
                    g.same(total, g.count(e_name, rows[0], "Encounters", nan="none"))
            elif "no ED row" in c:
                no_ed.append(total)
                for value in ("ed", "osh"):
                    if c.endswith(f"admission type {value}") and f_cell(value) is not None:
                        g.same(total, f_cell(value))
        if len(no_ed) == 3 and f_cell("Total") is not None:      # ed + osh + the rest = 01f's no-ED-row total
            g.add(f_cell("Total"), no_ed)
    d_name, d = g.table("01d")
    if d is not None:                                  # patients per source of time zero add up to N
        rows = _starts(d, "Measure", "Time zero = ")
        g.add(_shared(g, pub, "N"), [g.count(d_name, i, "Patients", nan="none") for i in rows])


# ----------------------------------------------------------------------------------------------
# 03 MAP / NEE extraction (patients rows only; records and patient-hours: primary rule)
# ----------------------------------------------------------------------------------------------

def _rows_by_prefix(df, col, prefixes):
    """{prefix: first row whose label starts with it} for the prefixes found."""
    out = {}
    for p in prefixes:
        r = _first(df, col, p)
        if r is not None:
            out[p] = r
    return out


P03 = {   # 03a record rows (labels as written by notebook 03)
    "map": "MAP records (vital_category", "map_excl": "… excluded by the vital_name rule",
    "pairs": "SBP / DBP pairs charted together", "out_range": "MAP readings outside",
    "weight": "Weight records", "weight_out": "… outside 30",
    "pressor": "Vasopressor records for the cohort", "no_time": "… dropped: no admin_dttm",
    "rate0": "… rate set to 0", "unsupported": "… dropped: dose unit not supported",
    "converted": "… converted with the patient's weight", "no_weight": "… dropped: needs a weight",
    "cap": "… dropped: above the plausibility cap", "merged": "… merged: same patient", "used": "… used",
}


def spec_03(g, pub):
    """03a. Patients rows: linked to the cohort (N) and to 03a's study-wide counts. Record rows (user decision
    2026-12-12): every vasopressor record is dropped at one step or used (records = no time + unit not supported
    + no weight + above the cap + merged + used); rate-0 records are kept, so they are among the merged + used,
    and the records converted with a weight among the merged + used + above the cap; out-of-range weights are
    among the weight records. The D1 tables split the same records (spec_d1, shared counts 'rec_*')."""
    name, a = g.table("03a")
    if a is None:
        return
    S = lambda k: _shared(g, pub, k)   # noqa: E731
    r = _rows_by_prefix(a, "Measure", P03.values())
    cell = {k: g.count(name, r[v], "Count", priority=MAIN if k in ("map", "pressor", "weight", "used") else 1,
                       nan="none") if v in r else None for k, v in P03.items()}
    for k in ("map", "map_excl", "pairs", "out_range", "pressor", "no_time", "rate0", "unsupported", "converted",
              "no_weight", "cap", "merged", "used"):
        if cell[k] is not None:
            g.same(cell[k], S(f"rec_{k}"))
    if cell["pressor"] is not None:
        g.add(cell["pressor"], [cell[k] for k in ("no_time", "unsupported", "no_weight", "cap", "merged", "used")])
        kept = g.hidden()                                      # records left after the drops, before merging
        g.add(kept, [cell["merged"], cell["used"]])
        g.add(kept, [cell["rate0"], g.hidden()])
        g.add(S("rec_dropped_late"), [cell["unsupported"], cell["no_weight"], cell["cap"]])
        g.add(_sum_of(g, [kept, cell["cap"]]), [cell["converted"], g.hidden()])
    if cell["weight"] is not None:
        g.complement(cell["weight"], cell["weight_out"])
    if cell["map"] is not None:
        g.complement(cell["map"], cell["map_excl"])
    N = _shared(g, pub, "N")
    i = _first(a, "Measure", "Patients with at least one MAP hour")
    if i is not None:
        g.same(g.count(name, i, "Count", nan="none"), _shared(g, pub, "with_map"))
        g.add(N, [_shared(g, pub, "with_map"), _shared(g, pub, "no_map")])
    for i in _starts(a, "Measure", "Patients with"):
        if not str(a.at[i, "Measure"]).startswith("Patients with at least one MAP hour"):
            c = g.count(name, i, "Count", nan="none")
            g.complement(N, c)
            if str(a.at[i, "Measure"]).startswith("Patients with any vasopressor"):
                g.same(c, _shared(g, pub, "any_vaso"))   # 07b's 72 h exposed patients are among them


# ----------------------------------------------------------------------------------------------
# 04 Table 1 (original layout: Variable, Level, Overall, Survivors, NonSurvivors, PValue)
# ----------------------------------------------------------------------------------------------

T1_COLS = ["Overall", "Survivors", "NonSurvivors"]
T1_PARTITIONS = ("Race, n (%)", "Ethnicity, n (%)")         # levels add up to the column N
T1_BINARY = ("Sex, n (%)", "Comorbidities, n (%)")          # each row has an implied 'no'


def spec_04(g, pub):
    name, df = g.table("04a")
    if df is None:
        return
    var = _text(df, "Variable")
    if not (var == "N").any():
        return
    n_row = df.index[var == "N"][0]
    # Which '—' of Table 1 may be 0. Notebook 04 hides counts under 11 with zeros included (utils.tables.
    # suppress_small_cells), then whole rows, and both outcome columns when there are fewer than 11 survivors or
    # deaths: a survivor / non-survivor cell, and any cell of a yes/no row, may be 0 (buddy test round 2, 2026-12-13:
    # read as 1 or more, a small site's sums did not fit). Never 0, as a reader of utils/tables.py knows (PHI audit,
    # 2026-12-13): the N and Mortality rows (build_table1 needs a survivor and a death) and the Overall of a race /
    # ethnicity level (listed only when a patient has it); read as possibly 0, the audit would miss counts.
    Nc = {c: g.count(name, n_row, c, priority=KEEP, nan="none") for c in T1_COLS}
    g.add(Nc["Overall"], [Nc["Survivors"], Nc["NonSurvivors"]])
    g.same(Nc["Overall"], _shared(g, pub, "N"))
    g.same(Nc["NonSurvivors"], _shared(g, pub, "N_died"))
    mort = _first(df, "Variable", "Mortality")
    if mort is not None:
        m = g.count(name, mort, "Overall", priority=KEEP, nan="none")
        g.same(m, Nc["NonSurvivors"])
        g.percent_of(m, Nc["Overall"])
    # Only the count sections are parsed: a mean (SD) such as "1.00 (0.50)" would read as a count.
    section = var.where(var != "").ffill()
    level = _text(df, "Level")
    for sec in T1_PARTITIONS + T1_BINARY:
        rows = [i for i in df.index if section[i] == sec and var[i] == ""]
        cells = {}
        for i in rows:
            vals = {c: g.count(name, i, c, nan="none") for c in T1_COLS}
            if any(v is None for v in vals.values()):
                continue
            g.may_be_zero(*(vals.values() if sec in T1_BINARY else (vals["Survivors"], vals["NonSurvivors"])))
            g.add(vals["Overall"], [vals["Survivors"], vals["NonSurvivors"]])
            for c in T1_COLS:
                g.percent_of(vals[c], Nc[c])
            if sec == "Sex, n (%)" and level[i] == "Female":   # repeated in 08a
                for c in T1_COLS:
                    g.same(vals[c], _shared(g, pub, f"female_{c}"))
            cells[i] = vals
            if sec in T1_BINARY:
                no = {c: g.complement(Nc[c], vals[c]) for c in T1_COLS}
                g.add(no["Overall"], [no["Survivors"], no["NonSurvivors"]])
                if level[i] == "Hypertension":      # the 09e prior-hypertension subgroups
                    for c in T1_COLS:
                        g.same(vals[c], _shared(g, pub, f"htn_{c}"))
                        g.same(no[c], _shared(g, pub, f"nohtn_{c}"))
        if sec in T1_PARTITIONS and cells:
            for c in T1_COLS:
                g.add(Nc[c], [v[c] for v in cells.values()])
            _t1_reference(g, name, level, cells)


def _t1_reference(g, name, level, cells):
    """A race / ethnicity block's reference level is its largest level (never Unknown, Other or Missing:
    utils.tables.pick_reference), and each P of the block compares a level with it, so the P values go with the
    reference's counts (PHI audit, 2026-12-13: with the reference row hidden, both help work out hidden counts)."""
    ref = [i for i in cells if level[i].endswith(REFERENCE_LABEL)]
    if not ref:
        return
    r = cells[ref[0]]
    for i, vals in cells.items():
        if i == ref[0]:
            continue
        for c in T1_COLS:
            _link(g, r[c], name, i, ["PValue"])
        if level[i] not in NON_REFERENCE_LEVELS:
            g.leq({vals["Overall"]: 1.0, r["Overall"]: -1.0}, 0)      # this level <= the reference


# ----------------------------------------------------------------------------------------------
# 05 survival: exclusions, outcome status over time, analysis-subset flow
# ----------------------------------------------------------------------------------------------

def spec_05(g, pub):
    N = _shared(g, pub, "N")
    a_name, a = g.table("05a")
    if a is not None:
        first = _first(a, "Reason", "Final analytic cohort")
        total = _first(a, "Reason", "Total excluded")
        valid = _first(a, "Reason", "Valid survival time")
        reasons = [i for i in a.index if i not in (first, total, valid)]
        if first is not None:
            g.same(g.count(a_name, first, "Patients", priority=KEEP, nan="none"), N)
        t = g.count(a_name, total, "Patients", priority=MAIN, nan="none") if total is not None else g.hidden()
        g.add(t, [g.count(a_name, i, "Patients", nan="none") for i in reasons])
        g.same(t, _shared(g, pub, "excl_total"))
        if valid is not None:
            g.same(g.count(a_name, valid, "Patients", priority=MAIN, nan="none"), _shared(g, pub, "N_valid"))
        g.add(N, [_shared(g, pub, "N_valid"), _shared(g, pub, "excl_total")])

    b_name, b = g.table("05b")
    if b is not None and "Status" in b.columns:
        # Cumulative incidence (2026-12-12, replaces the Kaplan-Meier table): at each time point the valid survival
        # times split into died / discharged alive / still in hospital (shared 'cif_<status>_<hour>', tied to 07a,
        # 07b and 09g in spec_links). A count goes with its % and Wilson CI (the CI gives the count back); when the
        # number of patients is hidden, every % and CI goes (n with its % gives the denominator back).
        hours = pd.to_numeric(b["Hours since time zero"], errors="coerce")
        status = _text(b, "Status")
        last_lm = max((int(L) for L in pub.get("landmark_hours", (24, 72))), default=None)
        nv = None
        for i in b.index[hours == 0]:
            nv = g.count(b_name, i, "Patients", priority=MAIN, nan="none")
            g.same(nv, _shared(g, pub, "N_valid"))
        for t in sorted({int(h) for h in hours[hours > 0]}):
            cells = []
            for i in b.index[hours == t]:
                key = CIF_KEYS.get(status[i])
                if key is None:
                    continue
                c = g.count(b_name, i, "Patients", priority=LAST_LM if t == last_lm else MAIN, nan="none")
                _link(g, c, b_name, i, CIF_PCT_COLS)
                _link(g, nv, b_name, i, CIF_PCT_COLS)
                g.percent_of(c, nv if nv is not None else _shared(g, pub, "N_valid"), pct_cell=(b_name, i, "%"))
                g.same(c, _shared(g, pub, f"cif_{key}_{t}"))
                cells.append(c)
            g.add(_shared(g, pub, "N_valid"), cells)

    f_name, f = g.table("05f")
    if f is not None:
        first = _first(f, "Step", "Final analytic cohort")
        no_map = _first(f, "Step", "excluded: no MAP")
        invalid = _first(f, "Step", "excluded: invalid survival time")
        subset = _first(f, "Step", "MAP/NEE/survival analysis subset")
        if first is not None:
            g.same(g.count(f_name, first, "Patients", priority=KEEP, nan="none"), N)
        nm = g.count(f_name, no_map, "Patients", nan="none") if no_map is not None else None
        inv = g.count(f_name, invalid, "Patients", nan="none") if invalid is not None else None
        sub = g.count(f_name, subset, "Patients", priority=MAIN, nan="none") if subset is not None else None
        with_map = _shared(g, pub, "with_map")
        if nm is not None:
            g.same(nm, _shared(g, pub, "no_map"))
        g.add(N, [with_map, _shared(g, pub, "no_map")])
        g.add(with_map, [inv, sub])
        g.add(N, [nm, inv, sub], derive=False)
        g.add(_shared(g, pub, "excl_total"), [inv, g.hidden()])   # invalid among patients without MAP
        g.add(_shared(g, pub, "N_valid"), [sub, g.hidden()])      # valid patients without MAP


# ----------------------------------------------------------------------------------------------
# 06 discharge disposition (hourly tables 06a / 06b: primary rule only)
# ----------------------------------------------------------------------------------------------

def spec_06(g, pub):
    name, c = g.table("06c")
    if c is None:
        return
    total = _first(c, "Discharge category", "Total")
    if total is None:
        return
    t = g.count(name, total, "Patients", priority=KEEP, nan="none")
    g.same(t, _shared(g, pub, "N"))
    parts, other = [], []
    for i in c.index:
        if i == total:
            continue
        p = g.count(name, i, "Patients", nan="none")
        _link(g, p, name, i, ["%"])
        # n with its % gives the total back (several rounded % pin it to one value): when the total
        # is hidden, every % goes too.
        if "%" in c.columns:
            g.percent_of(p, t, pct_cell=(name, i, "%"))
        parts.append(p)
        cat = _text(c, "Discharge category")[i].lower()
        if cat == "expired":
            g.same(p, _shared(g, pub, "N_died"))
        elif cat in ("home", "hospice"):                       # the 08a disposition columns
            g.same(p, _shared(g, pub, f"disp_{cat}"))
        else:
            other.append(p)
    g.add(t, parts)
    g.add(_shared(g, pub, "disp_other"), other)


# ----------------------------------------------------------------------------------------------
# 07 landmark Cox models and survival by hypotension burden (07d)
# ----------------------------------------------------------------------------------------------

MAP_EXPOSURES = ("Hypotension burden", "Mean MAP")      # complete cases: kept with >= 1 MAP hour
NEE_EXPOSURES = ("Mean NEE", "Any vasopressor")         # complete cases: every kept patient
LM_GROUPS = {"Kept": "kept", "Died before": "died_before", "Discharged alive before": "disch_before"}


def spec_07(g, pub):
    a_name, a = g.table("07a")
    if a is not None:
        for L, grp in a.groupby(a["Landmark (h)"].astype(str), sort=False):
            cells = []
            last = str(L) == str(max((int(x) for x in pub.get("landmark_hours", (24, 72))), default=""))
            for i in grp.index:
                group = next((v for k, v in LM_GROUPS.items() if str(a.at[i, "Group"]).startswith(k)), None)
                c = g.count(a_name, i, "Patients", priority=(LAST_LM if last else MAIN) if group == "kept" else 1,
                            nan="none")
                cells.append(c)
                if group:
                    g.same(c, _shared(g, pub, f"{group}_{L}"))
            # kept + died before + discharged alive before = every valid survival time (05a). No exception for a
            # small drop any more (it was the Kaplan-Meier number at risk, 05b, replaced 2026-12-12).
            g.add(_shared(g, pub, "N_valid"), cells)
    b_name, b = g.table("07b")
    if b is not None:
        for i in b.index:
            L = str(b.at[i, "Landmark (h)"])
            expo = str(b.at[i, "Exposure"])
            # The Cox table's own counts are hidden only if nothing cheaper (e.g. a 07d bin) works; those of the last
            # landmark (72 h, repeated in notebook 09) after those of the earlier one.
            prio = LAST_LM if L == str(max((int(x) for x in pub.get("landmark_hours", (24, 72))), default="")) else MAIN
            p = g.count(b_name, i, "Patients", priority=prio, nan="none")
            d = g.count(b_name, i, "Deaths", priority=prio, nan="none")
            # The model's patients and deaths by day 30 (their survivors to day 30: the lattice of spec_links).
            if expo.startswith(NEE_EXPOSURES):
                g.same(p, _shared(g, pub, _kkey("kept", "all", L)))
                g.same(d, _shared(g, pub, _kkey("kept", "d30", L)))
            elif expo.startswith(MAP_EXPOSURES):
                g.same(p, _shared(g, pub, _kkey("map", "all", L)))
                g.same(d, _shared(g, pub, _kkey("map", "d30", L)))
            else:
                g.complement(p, d)                                # alive at day 30 in the model
            n = None
            if expo.startswith("Any vasopressor"):                # 'n (p%)' exposed among the model's patients
                n = g.count(b_name, i, "Exposure in these patients", nan="none")
                g.percent_of(n, p)
                g.same(n, _shared(g, pub, f"exposed_{_lm(L)}"))   # the unexposed: kept_L = exposed + unexposed
            _note_rules(g, b, i, p, d, n)
    d_name, d = g.table("07d")
    if d is not None:   # survival to discharge by hypotension-burden bin: the 72 h MAP-model patients
        surv_col = "Survival to discharge (%)"
        parts, deaths, survivors = [], [], []
        for i in d.index:
            p = g.count(d_name, i, "Patients", nan="none")
            parts.append(p)
            _link(g, p, d_name, i, [surv_col, "95% CI low (%)", "95% CI high (%)"])
            if p is not None and surv_col in d.columns:
                s = g.pct_count(d_name, i, surv_col, denom=p)
                # The Wilson CI gives the survival back ((lo + hi) / 2 with n), so it goes with it.
                _link(g, s, d_name, i, ["95% CI low (%)", "95% CI high (%)"])
                survivors.append(s)
                deaths.append(g.complement(p, s))                 # in-hospital deaths in the bin
        g.add(_shared(g, pub, "map_patients_72"), parts)
        if deaths:
            g.add(_shared(g, pub, "map_hdeaths_72"), deaths)
            g.add(_shared(g, pub, "map_hsurv_72"), survivors)


# ----------------------------------------------------------------------------------------------
# 08 characteristics by outcome and disposition (08a), missingness (08b); 08c lab units: records only
# ----------------------------------------------------------------------------------------------

D8_COLS = ["Overall", "Died", "Survived", "Home", "Facility or other", "Hospice"]
# 08b rows with the same missing patients (same source and window), and rows whose missing patients
# include another row's (nested: (outer, inner)). Keys: (section prefix, value prefix).
D8_SAME = [
    (("Hemodynamics, hours 0–24", "Hypotension burden"), ("Hemodynamics, hours 0–24", "Mean MAP")),
    (("Hemodynamics, hours 0–72", "Hypotension burden"), ("Hemodynamics, hours 0–72", "Mean MAP")),
    (("Hemodynamics, hours 0–24", "Mean NEE"), ("Hemodynamics, hours 0–72", "Mean NEE")),
    (("Hemodynamics, hours 0–72", "Peak NEE"), ("Hemodynamics, hours 0–72", "Mean NEE")),
    (("Hemodynamics, hours 0–72", "Hours with a vasopressor"), ("Hemodynamics, hours 0–72", "Mean NEE")),
    (("Laboratory values", "Lactate, highest"), ("Laboratory values", "Lactate (mmol/L)")),
    (("SOFA components, day 1", "Renal"), ("Laboratory values", "Creatinine")),
    (("SOFA components, day 1", "Coagulation"), ("Laboratory values", "Platelets")),
    (("SOFA components, day 1", "Liver"), ("Laboratory values", "Bilirubin")),
    (("SOFA components, day 1", "Central nervous system"), ("Severity on arrival", "GCS total")),
]
# (outer, inner): every patient missing inner is also missing outer. SOFA total is missing only when all
# six components are; the non-cardiovascular SOFA when all five others are (utils.severity.sofa_scores).
D8_NONCV = ("Coagulation", "Liver", "Respiratory", "Central nervous system", "Renal")
D8_NESTED = [(("Hemodynamics, hours 0–24", "Mean MAP"), ("Hemodynamics, hours 0–72", "Mean MAP"))] + [
    pair
    for d, sec in (("1", "Severity on arrival"), ("2", "Severity 24 h after"))
    for pair in [((f"SOFA components, day {d}", "Cardiovascular"), (sec, f"SOFA, day {d}")),
                 ((sec, "SOFA without"), (sec, f"SOFA, day {d}"))]
    + [((f"SOFA components, day {d}", comp), (sec, "SOFA without")) for comp in D8_NONCV]] + [
    (("Temperature", "Lowest temperature"), ("Temperature", "Highest temperature"))]   # no reading in 0-72 h: none in 0-24 h
# Yes / no rows of 08a (mentor review 2026-12-12) whose 'yes' is among the patients with a value of an 08b row (a
# patient with no value counts as 'no'): label prefix -> the 08b row.
D8_YES_AMONG_VALUES = {"Comatose": ("Severity on arrival", "GCS motor"),
                       "Fever": ("Temperature", "Highest temperature")}
# 08b rows whose missing patients (Overall, Died, Survived) are study-wide counts (review 2026-12-14): the severity
# values of 09n / 09e (complete cases have both day-1 values; 09e's day-2 analysis also the day-2 value) and the
# MAP windows of 07b's MAP models (a kept patient without a MAP hour in 0-L h is missing in the 0-L h row).
D8_SHARED_MISSING = {
    "miss_lac": ("Laboratory values, first on day 1", "Lactate (mmol/L)"),
    "miss_sofa1": ("Severity on arrival", "SOFA without the cardiovascular component, day 1"),
    "miss_sofa2": ("Severity 24 h after", "SOFA without the cardiovascular component, day 2"),
    "miss_map24": ("Hemodynamics, hours 0–24", "Mean MAP"),
    "miss_map72": ("Hemodynamics, hours 0–72", "Mean MAP"),
}
D8_OUTCOME_COLS = {"Overall": "all", "Died": "hd", "Survived": "hs"}   # 08 column -> lattice outcome of the kept


def _d8_counts(g, name, i, Nc):
    """One row of n (%) counts across the six group columns: Overall = Died + Survived, Survived = Home +
    Facility or other + Hospice, each with its implied complement (column N - n), split the same way."""
    vals = {c: g.count(name, i, c, nan="none") for c in D8_COLS}
    if any(v is None for v in vals.values()):
        return None, None
    rest = {}
    for c in D8_COLS:
        g.percent_of(vals[c], Nc[c])
        rest[c] = g.complement(Nc[c], vals[c])
        # A chi-square p (08a) with the column totals known could give a hidden count back: blank it too.
        _link(g, vals[c], name, i, ["P, died vs survived"] if c in ("Died", "Survived") else [])
        _link(g, vals[c], name, i, ["P, across the four groups"] if c in ("Died", "Home", "Facility or other", "Hospice") else [])
    for v in (vals, rest):
        g.add(v["Overall"], [v["Died"], v["Survived"]])
        g.add(v["Survived"], [v["Home"], v["Facility or other"], v["Hospice"]])
    return vals, rest


def spec_08(g, pub):
    a_name, a = g.table("08a")
    if a is None:
        return
    var = _text(a, "Variable")
    if not (var == "N").any():
        return
    n_row = a.index[var == "N"][0]
    Nc = {c: g.count(a_name, n_row, c, priority=KEEP if c == "Overall" else MAIN, nan="none") for c in D8_COLS}
    g.add(Nc["Overall"], [Nc["Died"], Nc["Survived"]])
    g.add(Nc["Survived"], [Nc["Home"], Nc["Facility or other"], Nc["Hospice"]])
    for c, key in (("Overall", "N"), ("Died", "N_died"), ("Survived", "N_surv"), ("Home", "disp_home"),
                   ("Hospice", "disp_hospice"), ("Facility or other", "disp_other")):
        g.same(Nc[c], _shared(g, pub, key))
    # A chi-square p of a yes / no row, with the row's counts, can give back a hidden column total (code
    # review 2026-12-12): when a column total is hidden for protection, blank those p values too.
    # (a yes / no row left empty, with no source at the site, has no p: nothing to blank)
    filled = pd.concat([_text(a, c) != "" for c in D8_COLS], axis=1).any(axis=1)
    bin_rows = list(a.index[var.str.endswith("n (%)") & filled])
    for c in D8_COLS:
        cols = (["P, died vs survived"] if c in ("Died", "Survived") else []) + \
               (["P, across the four groups"] if c in ("Died", "Home", "Facility or other", "Hospice") else [])
        for i in bin_rows:
            _link(g, Nc[c], a_name, i, cols)
    # Section rows are empty; a yes / no row ('n (%)') left empty (no source at the site, e.g. no code_status) is not one.
    is_section = pd.concat([_text(a, c) == "" for c in D8_COLS], axis=1).all(axis=1) & ~var.str.endswith("n (%)")
    section = pd.Series(np.where(is_section & (var != "N"), var, None), index=a.index, dtype=object).ffill()
    section = section.where(section.notna(), "").astype(str)
    vaso, vaso_no, pre, flags, era = {}, {}, {}, {}, []
    era_rows = [i for i in a.index if section[i].startswith("Year of") and var[i].endswith("n (%)")]
    for i in a.index[var.str.endswith("n (%)")]:
        vals, rest = _d8_counts(g, a_name, i, Nc)
        if vals is None:
            continue
        if i in era_rows:
            era.append(vals)
        for prefix in (*D8_YES_AMONG_VALUES, "Transferred from another hospital"):
            if var[i].startswith(prefix):
                flags[prefix] = vals
        if var[i].startswith("Limitation of care"):
            flags["stay" if "during the hospital stay" in var[i] else "by 72 h"] = vals
        if var[i].startswith("Female"):                          # = the Female row of 04a
            for c, c4 in (("Overall", "Overall"), ("Survived", "Survivors"), ("Died", "NonSurvivors")):
                g.same(vals[c], _shared(g, pub, f"female_{c4}"))
        if var[i].startswith("Any vasopressor"):
            vaso["0–72" if "0–72" in section[i] else "0–24"] = vals
            vaso_no["0–72" if "0–72" in section[i] else "0–24"] = rest
        if var[i].startswith(("Vasopressor running before ICU", "MAP value before ICU")):
            pre["vaso" if var[i].startswith("Vasopressor") else "map"] = vals
    if "0–24" in vaso:                                           # 07b's 24 h exposed are among them (spec_links)
        g.same(vaso["0–24"]["Overall"], _shared(g, pub, "any_vaso_24"))
        g.same(vaso_no["0–24"]["Overall"], _shared(g, pub, "no_vaso_24"))   # and the unexposed among the rest
    if "0–72" in vaso:                                           # = 03a 'Patients with any vasopressor'
        g.same(vaso["0–72"]["Overall"], _shared(g, pub, "any_vaso"))
        g.same(vaso_no["0–72"]["Overall"], _shared(g, pub, "no_vaso"))
        # By outcome: 09l's patients receiving a vasopressor at 24 / 48 h are among them (review 2026-12-14).
        g.same(vaso["0–72"]["Died"], _shared(g, pub, "any_vaso_Died"))
        g.same(vaso["0–72"]["Survived"], _shared(g, pub, "any_vaso_Survived"))
        for inner in (vaso.get("0–24"), pre.get("vaso")):        # exposed in 0-24 h / before ICU: among them
            if inner:
                for c in D8_COLS:
                    g.add(vaso["0–72"][c], [inner[c], g.hidden()])
    # Mentor review (2026-12-12): the years of time zero add up to each column; limitation of care by 72 h is among
    # those during the stay; the cohort's transfers are among 01f's transfers kept at step 4b.
    if era and len(era) == len(era_rows):
        for c in D8_COLS:
            g.add(Nc[c], [e[c] for e in era])
    if "by 72 h" in flags and "stay" in flags:
        for c in D8_COLS:
            g.add(flags["stay"][c], [flags["by 72 h"][c], g.hidden()])
    if "Transferred from another hospital" in flags:
        g.add(_shared(g, pub, "osh_kept4b"), [flags["Transferred from another hospital"]["Overall"], g.hidden()])
    b_name, b = g.table("08b")
    if b is None:
        return
    rows = {}
    # 08a's medians: each from the patients with a value in the same 08b row (column N - missing). A shown
    # median says >= 11 of them, a '—' 1-10, an empty cell none (code review 2026-12-12). Sections: the 08b
    # section names (a value row with no patient at all is empty like a section row).
    b_sec, b_val = _text(b, "Section"), _text(b, "Value")
    a_sec = pd.Series(np.where(var.isin(set(b_sec)) | (is_section & (var != "N") & ~var.isin(set(b_val))),
                               var, None), index=a.index, dtype=object).ffill().fillna("").astype(str)
    a_cont = {(a_sec[j], var[j]): j for j in a.index
              if var[j] != "N" and not var[j].endswith("n (%)") and a_sec[j] != var[j]}
    for i in b.index:
        vals, rest = _d8_counts(g, b_name, i, Nc)
        if vals is None:
            continue
        rows[i] = vals
        j = a_cont.get((b_sec[i], b_val[i]))
        if j is not None:
            for c in D8_COLS:
                m = g.median(a_name, j, c, rest[c], dash_min=1)
                # A rank-test p is shown only when every group it compares has >= 11 patients with a value: next to a
                # median hidden for protection it would still say so (and with 08b give the hidden count back), so the
                # median takes the p values of its column with it (buddy test 2026-12-13).
                _link(g, m, a_name, j, (["P, died vs survived"] if c in ("Died", "Survived") else []) +
                      (["P, across the four groups"] if c in ("Died", "Home", "Facility or other", "Hospice") else []))

    def find(key):
        sec, val = key
        hit = [i for i in rows if _text(b, "Section")[i].startswith(sec) and _text(b, "Value")[i].startswith(val)]
        return rows[hit[0]] if hit else None

    for k1, k2 in D8_SAME:
        r1, r2 = find(k1), find(k2)
        if r1 and r2:
            for c in D8_COLS:
                g.same(r1[c], r2[c])
    for outer, inner in D8_NESTED:
        r1, r2 = find(outer), find(inner)
        if r1 and r2:
            for c in D8_COLS:
                g.add(r1[c], [r2[c], g.hidden()])
    # No relation ties the day-2 rows to the patients who left before 24 h: the day-2 window (utils.severity.DAY2) is
    # not cut at discharge, so data recorded after discharge give an early leaver a value (the synthetic data do), and
    # a relation that does not hold at a site stops the audit ('do not fit'). Only relations the code makes true.
    for key, row in D8_SHARED_MISSING.items():                   # linked to the kept in spec_links / spec_09
        r = find(row)
        if r:
            for c in D8_OUTCOME_COLS:
                g.same(r[c], _shared(g, pub, f"{key}_{c}"))
    r = find(("Hemodynamics, hours 0–72", "Mean MAP"))
    if r:                                                        # no MAP hour in 0-72 h (03a, 05f, D1b)
        g.same(r["Overall"], _shared(g, pub, "no_map"))
        if "map" in pre:                                         # MAP before ICU admission: among those with MAP
            for c in D8_COLS:
                g.add(Nc[c], [pre["map"][c], g.hidden(), r[c]])
    first = find(("Time zero and ICU admission", "Hour of the first vasopressor"))
    if first and "0–72" in vaso:                                 # missing = no vasopressor in 0-72 h, exactly
        for c in D8_COLS:
            g.add(Nc[c], [vaso["0–72"][c], first[c]])
    for prefix, key in D8_YES_AMONG_VALUES.items():              # yes: among the patients with a value
        r = find(key)
        if r and prefix in flags:
            for c in D8_COLS:
                g.add(Nc[c], [flags[prefix][c], g.hidden(), r[c]])


def spec_08d(g, pub):
    """08d (user request 2026-12-12): the arrival rows of 08a and in-hospital death by the arrest code's
    present-on-admission flag. The group N add up to the cohort N; each yes / no row adds up to the same row's
    Overall count in 08a (deaths: the cohort's deaths), with its implied 'no' and its chi-square p; each median
    comes from the group's patients with a value, which add up to 08a's (cohort N - 08b's Overall missing)."""
    name, t = g.table("08d")
    if t is None:
        return
    var = _text(t, "Variable")
    if not (var == "N").any():
        return
    p_col = "P, present vs not present on admission"
    cols = [c for c in t.columns[1:] if c != p_col]
    n_row = t.index[var == "N"][0]
    N = _shared(g, pub, "N")
    Nc = {c: g.count(name, n_row, c, nan="none") for c in cols}
    g.add(N, list(Nc.values()))
    a_name, a = g.table("08a")
    b_name, b = g.table("08b")
    a_var = _text(a, "Variable") if a is not None else None
    b_sec = _text(b, "Section") if b is not None else None
    b_val = _text(b, "Value") if b is not None else None
    # Section rows: 08b's section names (a value row with no patient at all is empty like a section row).
    blank = pd.concat([_text(t, c) == "" for c in cols], axis=1).all(axis=1) & (var != "N")
    is_section = var.isin(set(b_sec) | {"Outcome"}) if b is not None else blank
    section = pd.Series(np.where(is_section, var, None), index=t.index, dtype=object).ffill().fillna("").astype(str)
    for i in t.index:
        if var[i] == "N" or is_section[i]:
            continue
        if var[i].endswith("n (%)"):
            vals = {c: g.count(name, i, c, nan="none") for c in cols}
            if any(v is None for v in vals.values()):
                continue
            for c in cols:
                g.percent_of(vals[c], Nc[c])
                g.complement(Nc[c], vals[c])
                if c in cols[:2]:   # present | not present (poa_table): the two columns the chi-square p compares
                    _link(g, vals[c], name, i, [p_col])      # with their counts it could give one back
                    _link(g, Nc[c], name, i, [p_col])
            if var[i].startswith("In-hospital death"):
                g.add(_shared(g, pub, "N_died"), list(vals.values()))
            elif a is not None:
                hit = [j for j in a.index if a_var[j] == var[i]]
                if hit:
                    g.add(g.count(a_name, hit[0], "Overall", nan="none"), list(vals.values()))
        elif b is not None:
            hit = [j for j in b.index if b_sec[j] == section[i] and b_val[j] == var[i]]
            miss = g.count(b_name, hit[0], "Overall", nan="none") if hit else None
            sizes = {c: g.hidden() for c in cols}
            if miss is not None:
                g.add(g.complement(N, miss), list(sizes.values()))
            for c in cols:
                m = g.median(name, i, c, sizes[c], dash_min=1)
                if c in cols[:2]:       # present | not present, the two columns the rank test compares (as 08a)
                    _link(g, m, name, i, [p_col])


# ----------------------------------------------------------------------------------------------
# 09 hemodynamic course: patterns (09c), two-window Cox models (09e), cumulative incidence (09g).
# 09a and 09j show medians, no counts (_course_medians). Everything is about the 72 h landmark cohort (kept_72); the
# prior-hypertension subgroups of 09e add up to the main model's patients and deaths (the flag is never missing).
# ----------------------------------------------------------------------------------------------

D9_HYPO_MODEL, D9_VASO_MODEL, D9_MAIN = "Hypotension burden", "Vasopressor dose", "Main analysis"


def spec_09(g, pub):
    S = lambda k: _shared(g, pub, k)   # noqa: E731
    c_name, c = g.table("09c")
    pattern_n = {}
    if c is not None:
        for panel, grp in c.groupby(_text(c, "Panel"), sort=False):
            total_i = next((i for i in grp.index if _text(c, "Pattern")[i].startswith("Total")), None)
            if total_i is None:
                continue
            total = g.count(c_name, total_i, "Patients", priority=MAIN, nan="none")
            parts = []
            for i in grp.index:
                if i == total_i:
                    continue
                n = g.count(c_name, i, "Patients", nan="none")
                _link(g, n, c_name, i, ["%"])
                g.percent_of(n, total, pct_cell=(c_name, i, "%"))
                parts.append(n)
                pattern_n[(panel.split()[0], _text(c, "Pattern")[i])] = n
            g.add(total, parts)
            if panel.startswith("Hypotension"):        # patients with MAP values in both windows
                g.same(total, S("both_72"))
            else:                                      # every kept patient: NEE > 0 in 0-24 / 24-72 h
                g.same(total, S("kept_72"))
                vaso = {k[1]: v for k, v in pattern_n.items() if k[0] == panel.split()[0]}
                g.add(S("exposed_72"), [v for k, v in vaso.items() if not k.startswith("Neither")])
                early = [v for k, v in vaso.items() if k.startswith(("Early", "Both"))]
                if early:                                  # among 07b's 24 h exposed (spec_links)
                    g.add(S("exposed_early_72"), early)
                later = [v for k, v in vaso.items() if k.startswith(("Later", "Both"))]
                if later:                                  # NEE > 0 in 24-72 h (09l's checkpoints 24 / 48 h)
                    g.add(S("exposed_later_72"), later)
                if "Neither window" in vaso:
                    g.same(vaso["Neither window"], S("unexposed_72"))
    e_name, e = g.table("09e")
    cells = {}                                         # (model, analysis) -> (patients, deaths); also used by 09n
    if e is not None:
        for i in e.index:
            key = (_text(e, "Model")[i], _text(e, "Analysis")[i])
            p = g.count(e_name, i, "Patients", priority=MAIN, nan="none")
            d = g.count(e_name, i, "Deaths", priority=MAIN, nan="none")
            if key in cells:                           # the second term row of the same model
                g.same(p, cells[key][0])
                g.same(d, cells[key][1])
                continue
            g.complement(p, d)                         # alive at day 30 in the model
            cells[key] = (p, d)

        def get(model, analysis_prefix):
            return next((v for (m, a), v in cells.items() if m.startswith(model) and a.startswith(analysis_prefix)), None)

        def subset(outer, inner):                      # inner patients (and deaths) are among outer's
            if outer and inner:
                _nested(g, outer, inner)

        def equal(a, b):
            if a and b:
                g.same(a[0], b[0])
                g.same(a[1], b[1])

        # Base models: every kept patient has age, sex, Charlson (09 asserts), so their patients are the pool (kept /
        # MAP values in both windows); main models: those of the pool with both severity values (09 asserts both),
        # the 'sev' layer of the lattice of spec_links (review 2026-12-14: with separate remainders, 07b / 09n / 09e
        # gave the kept without both values and without a MAP hour, or not in both windows).
        pools = {D9_HYPO_MODEL: "both", D9_VASO_MODEL: "kept"}
        extra, rests = {}, {}
        for model, cls in pools.items():
            main, base = get(model, D9_MAIN), get(model, "Base adjustment")
            yes, no = get(model, "Prior hypertension"), get(model, "No prior hypertension")
            if main and yes and no:                    # the two subgroups split the main model's patients
                g.add(main[0], [yes[0], no[0]])
                g.add(main[1], [yes[1], no[1]])
            for sub, key in ((yes, "htn"), (no, "nohtn")):  # among 04a's patients / deaths with(out) hypertension
                if sub:
                    g.add(S(f"{key}_Overall"), [sub[0], g.hidden()])
                    g.add(S(f"{key}_NonSurvivors"), [sub[1], g.hidden()])
            equal(base, (S(_kkey(cls, "all", L9)), S(_kkey(cls, "d30", L9))))
            equal(main, (S(_kkey(cls, "all", L9, "sev")), S(_kkey(cls, "d30", L9, "sev"))))
            for (m, a), v in cells.items():
                if not m.startswith(model) or v in (main, base):
                    continue
                if a.startswith(("Threshold", "Rates carried")) and main:      # the main model's patients
                    equal(v, main)
                elif a.startswith("Hospice") and main:                         # same patients, more deaths
                    g.same(v[0], main[0])
                    # hospice discharges by day 30 among the model's patients: discharged alive (by day 30), and among
                    # all hospice discharges (08a / 06c)
                    extra[model] = g.hidden()
                    g.add(v[1], [main[1], extra[model]])
                    g.add(S("disp_hospice"), [extra[model], g.hidden()])
                    g.add(S(_kkey(cls, "hs", L9, "sev")), [extra[model], g.hidden()])
                    g.add(S(f"kdisch30_{L9}"), [extra[model], g.hidden()])
                elif main:                                                    # an extra covariate: a part of main
                    rests[(model, a)] = _nested(g, main, v)
        # The hypotension model's patients are the vasopressor model's with MAP values in both windows, in
        # every analysis both models report (subgroups, day-2 SOFA, hospice; main and base: the lattice; code review
        # 2026-12-12). So are the patients an extra covariate leaves out, and the hospice discharges (review
        # 2026-12-14: the 4th cell of each 2 x 2 is a count of the grid).
        hypo_a = {a: v for (m, a), v in cells.items() if m.startswith(D9_HYPO_MODEL)}
        vaso_a = {a: v for (m, a), v in cells.items() if m.startswith(D9_VASO_MODEL)}
        for a in sorted(hypo_a.keys() & vaso_a.keys()):
            if a.startswith(D9_MAIN):
                continue
            subset(vaso_a[a], hypo_a[a])
            if (D9_VASO_MODEL, a) in rests and (D9_HYPO_MODEL, a) in rests:
                _nested(g, rests[(D9_VASO_MODEL, a)][:2], rests[(D9_HYPO_MODEL, a)][:2])
        if D9_VASO_MODEL in extra and D9_HYPO_MODEL in extra:
            g.add(extra[D9_VASO_MODEL], [extra[D9_HYPO_MODEL], g.hidden()])
        # Day-2 SOFA: the main vasopressor model's patients without a day-2 value are among 08b's patients missing it
        # (every patient), their in-hospital deaths among its Died column, their survivors among its Survived column.
        day2 = next((v for (m, a), v in rests.items() if m == D9_VASO_MODEL and a.startswith("Day-2")), None)
        if day2:
            rest_p, rest_d, rest_alive = day2
            late, surv = g.hidden(), g.hidden()
            g.add(rest_alive, [surv, late])
            g.add(S(_kkey("kept", "late", L9, "sev")), [late, g.hidden()])
            g.add(S(_kkey("kept", "hs", L9, "sev")), [surv, g.hidden()])
            g.add(S("miss_sofa2_Overall"), [rest_p, g.hidden()])
            g.add(S("miss_sofa2_Died"), [rest_d, late, g.hidden()])
            g.add(S("miss_sofa2_Survived"), [surv, g.hidden()])
    _course_medians(g, pub, "09a", all_patients=False)
    _course_medians(g, pub, "09j", all_patients=True)
    _spec_09l(g, pub)
    _spec_09n(g, pub)
    i_name, ci = g.table("09g")
    if ci is not None:
        col = "Cumulative incidence of death (%)"
        last, by_day = [], {}
        for pattern, grp in ci.groupby(_text(ci, "Pattern"), sort=False):   # the 09c hypotension patterns
            n09g = g.count(i_name, grp.index[0], "Patients", nan="none")
            g.same(n09g, pattern_n.get(("Hypotension", pattern)))
            prev = None
            for i in grp.index:
                n_i = g.count(i_name, i, "Patients", nan="none")
                g.same(n_i, n09g)                      # repeated on every day
                # Nobody is censored before day 30, so every % is deaths / patients: a few days of %s and Wilson
                # CIs give a hidden pattern size back (and with it a small group of 09c). They go with it, as in
                # 07d (review of the first real run, 2026-12-12).
                _link(g, n_i, i_name, i, [col, "95% CI low (%)", "95% CI high (%)"])
                dead = g.pct_count(i_name, i, col, denom=n09g)
                _link(g, dead, i_name, i, ["95% CI low (%)", "95% CI high (%)"])
                g.complement(n09g, dead)
                if prev is not None:
                    g.add(dead, [prev, g.hidden()])    # deaths by this day = by the day before + since
                prev = dead
                day = pd.to_numeric(ci.at[i, "Day after time zero"], errors="coerce")
                if pd.notna(day):
                    by_day.setdefault(int(day), []).append(dead)
            last.append(prev)                          # deaths by day 30 in the pattern
        g.add(S("both_deaths_72"), last)
        for day, cells in by_day.items():              # deaths by hour 24 x day among the 72 h kept with MAP in both
            if len(cells) == len(last):                # windows (05b's days 7 and 14 link to them, spec_links)
                g.add(S(f"both_deaths_72_h{24 * day}"), cells)


def _nested(g, outer, inner):
    """(patients, deaths) of a model whose patients are among another's, with the same outcome: the patients left
    out and their deaths are linked (deaths among them <= their number), so that equal patient counts give equal
    deaths (PHI audit of the first real run, 2026-12-12: separate remainders let 09e show 07b's hidden deaths).
    Returns the patients left out, their deaths and their survivors (to day 30)."""
    rest_p, rest_d, rest_alive = g.hidden(), g.hidden(), g.hidden()
    g.add(outer[0], [inner[0], rest_p])
    g.add(outer[1], [inner[1], rest_d])
    g.add(rest_p, [rest_d, rest_alive])
    return rest_p, rest_d, rest_alive


def _course_medians(g, pub, code, all_patients):
    """09a / 09j medians (code review 2026-12-12): each is shown only from >= 11 patients of its group with a
    value in the block ('—' = 0-10), so it tells a reader a range of the group's size, which 07a / 07b show
    or imply. Mean NEE: a patient counts in a block when it is in hospital at the block's first hour, i.e. its
    survival time is longer than the block's start (hourly NEE stops at discharge / death). 09a: every patient
    kept at 72 h is in hospital in all three blocks; deaths = 07b's deaths at 72 h. 09j: died before 72 h =
    07a; died 72 h to day 30 = 07b's deaths at 72 h (in hospital in every block); alive = the rest of the
    valid survival times (05a / 07a); in 24-48 h, 07a / 07b at 24 h give the patients still in hospital.
    Hypotension burden: patients with a MAP value in the block, a part of the group; for 09a and for 09j's deaths
    72 h to day 30 (09a's deaths) the shared count of 09l's per-block patients with a MAP value (_map_block)."""
    from utils.course import BLOCKS, GROUP_ALIVE, GROUP_DIED, GROUP_EARLY_DEATH, GROUP_LATER_DEATH, hours

    name, t = g.table(code)
    if t is None or not {"Measure", "Hours after time zero", "Group", "Median"} <= set(t.columns):
        return
    S = lambda k: _shared(g, pub, k)   # noqa: E731
    lms = {int(L) for L in pub.get("landmark_hours", (24, 72))}
    early_blk, mid_blk, late_blk = BLOCKS

    def part_of(whole):                                # patients among `whole` (an unseen count)
        w = g.hidden()
        g.add(whole, [w, g.hidden()])
        return w

    if all_patients:
        alive = g.hidden()
        g.add(S("N_valid"), [S("died_before_72"), S("deaths_72"), alive])
        group = {GROUP_EARLY_DEATH: S("died_before_72"), GROUP_LATER_DEATH: S("deaths_72"), GROUP_ALIVE: alive}
        nee = {(GROUP_LATER_DEATH, b): S("deaths_72") for b in BLOCKS}
        nee[(GROUP_EARLY_DEATH, early_blk)] = S("died_before_72")
        nee[(GROUP_ALIVE, early_blk)] = alive
        if 24 in lms:                                  # in hospital at 24 h: 07a / 07b at the 24 h landmark
            nee[(GROUP_EARLY_DEATH, mid_blk)] = S("died_24_72")
            nee[(GROUP_ALIVE, mid_blk)] = S("alive30_24")      # kept at 24 h, no death by day 30 (the lattice)
        for grp in (GROUP_EARLY_DEATH, GROUP_ALIVE):   # later blocks: a part of the block before
            for prev, b in ((early_blk, mid_blk), (mid_blk, late_blk)):
                if (grp, b) not in nee:
                    nee[(grp, b)] = part_of(nee[(grp, prev)])
    else:
        group = {GROUP_DIED: S("deaths_72"), GROUP_ALIVE: _alive30_72(g, pub)}
        nee = {(grp, b): cell for grp, cell in group.items() for b in BLOCKS}
    label = {hours(b): b for b in BLOCKS}
    gk = {GROUP_DIED: "died", GROUP_ALIVE: "alive"}
    for i in t.index:
        grp, b = _text(t, "Group")[i], label.get(_text(t, "Hours after time zero")[i])
        if grp not in group or b is None:
            continue
        if _text(t, "Measure")[i].startswith("Mean NEE"):
            size = nee[(grp, b)]
        elif all_patients and grp != GROUP_LATER_DEATH:
            size = part_of(group[grp])
        else:   # 09a, and 09j's deaths 72 h to day 30 (= 09a's deaths): the patients of 09l's per-block counts
            size = _map_block(g, pub, "died" if grp == GROUP_LATER_DEATH else gk[grp], b)
        med = g.median(name, i, "Median", size, dash_min=0)
        _link(g, med, name, i, ["Q1", "Q3"])


def _alive30_72(g, pub):
    """Kept at 72 h and not dead by day 30 (kept_72 = deaths_72 + alive30_72, the lattice of spec_links): 09a's /
    09l's survivor group."""
    return _shared(g, pub, "alive30_72")


def _map_block(g, pub, group: str, block):
    """Patients of a 72 h outcome group ('died' / 'alive') with a MAP value in a block (0-24, 24-48 or 48-72 h):
    09a's burden medians and 09l's per-interval means. Part of the group, and part of 07b's 72 h MAP-model patients
    of that outcome (a block lies inside 0-72 h). Block 0-24 h is the early window, so it holds every patient with MAP
    values in both windows (09c's hypotension total, both_72; their deaths both_deaths_72); with both groups it is a
    part of 07b's 24 h MAP-model patients (kept at 24 h with a MAP hour in 0-24 h)."""
    S = lambda k: _shared(g, pub, k)   # noqa: E731
    key = f"lmap_72_{group}_{block[0]}_{block[1]}"
    if _once(g, ("lmap", key)):
        died = group == "died"
        g.add(S("deaths_72") if died else _alive30_72(g, pub), [S(key), g.hidden()])
        g.add(S("map_deaths_72") if died else S("map_alive30_72"), [S(key), g.hidden()])
        if tuple(block) == (0, 24):
            g.add(S(key), [S("both_deaths_72") if died else S("both_alive30_72"), g.hidden()])
            if _once(g, "lmap_72_0_24"):
                g.add(S("lmap_72_0_24"), [S("lmap_72_died_0_24"), S("lmap_72_alive_0_24")])
                g.add(S("map_patients_24"), [S("lmap_72_0_24"), g.hidden()])
    return S(key)


def _pin(g: Grid, cell) -> None:
    """Hide this cell only when no other cell on the derivation can be hidden instead (figure 09m's cells, and the
    final cohort of 01b and its flow chart 01c)."""
    if cell is not None and g.cells[cell].where is not None:
        g.cells[cell].pinned = True


def _spec_09l(g, pub):
    """09l (2026-12-14): hypotension burden per interval (panel A) and vasopressor running at 24 / 48 / 72 h
    (panel B) in the 72 h cohort's two outcome groups (09a's). Group sizes = 07b's 72 h deaths and survivors.
    A: the mean (with its bootstrap CI) is shown only from >= 11 patients with a MAP value in the interval ('—' =
    0-10), 09a's burden-median patients (_map_block); their number is not shown (review 2026-12-14: with 07b and 08b
    it gave the patients not kept without a MAP value; a table of an older kit that shows it is still read).
    B: those receiving, with an implied complement (not receiving); the % and its Wilson CI give the count back,
    so they go with it and with the group size. Running at 24 or 48 h = NEE > 0 in an hour of 0-72 h and of 24-72 h
    (07b's / 09c's exposed; and 08a's patients with a vasopressor in 0-72 h of the same outcome: in-hospital deaths
    for the deaths by day 30 and the survivors' late deaths, discharged alive for the others); at 72 h the hour lies
    outside both windows (no link).
    Figure 09m first: the group sizes, panel A's means and panel B's counts are pinned (_pin), so when one of their
    derivations must be broken, the engine hides cells of notebook 09's other tables (e.g. 09c's patterns) and hides
    a 09l cell only when nothing else can. Tables of earlier notebooks are already written and cannot change."""
    from utils.course import BLOCKS, CHECKPOINTS, EARLY, LANDMARK_H, LATE, hours

    name, t = g.table("09l")
    if t is None:
        return
    S = lambda k: _shared(g, pub, k)   # noqa: E731
    group_cell = {"died": S("deaths_72"), "alive": _alive30_72(g, pub)}
    blocks = {hours(b): b for b in BLOCKS}
    cps = {f"{h} h": h for h in CHECKPOINTS}
    pct_cols = ["Estimate (%)", "95% CI low (%)", "95% CI high (%)"]
    rec = {}
    for i in t.index:
        label = _text(t, "Group")[i]
        gk = "died" if label.startswith("Died") else "alive" if label.startswith("No in-hospital death") else None
        if gk is None:
            continue
        n_grp = g.count(name, i, "Patients in group", priority=FIGURE_09M, nan="none")
        g.same(n_grp, group_cell[gk])
        _pin(g, n_grp)
        hl, panel = _text(t, "Hours after time zero")[i], _text(t, "Panel")[i]
        if panel == "A" and hl in blocks:
            key = _map_block(g, pub, gk, blocks[hl])
            if "Patients with a MAP value" in t.columns:      # older kit only
                g.same(g.count(name, i, "Patients with a MAP value", nan="none"), key)
            med = g.median(name, i, "Estimate (%)", key, dash_min=0, priority=FIGURE_09M)
            _pin(g, med)
            _link(g, med, name, i, pct_cols[1:])
        elif panel == "B" and hl in cps:
            k = g.count(name, i, "Patients receiving a vasopressor", priority=FIGURE_09M, nan="none")
            _pin(g, k)
            g.complement(n_grp, k)
            g.percent_of(k, n_grp, pct_cell=(name, i, "Estimate (%)"))
            _link(g, k, name, i, pct_cols)
            _link(g, n_grp, name, i, pct_cols)
            rec[(gk, cps[hl])] = k
    for h in CHECKPOINTS:
        parts = [rec[(gk, h)] for gk in ("died", "alive") if rec.get((gk, h)) is not None]
        if not parts:
            continue
        if h < LANDMARK_H:
            g.add(S("exposed_72"), [*parts, g.hidden()])
        if EARLY[0] <= h < EARLY[1]:
            g.add(S("exposed_early_72"), [*parts, g.hidden()])
        if LATE[0] <= h < LATE[1]:
            g.add(S("exposed_later_72"), [*parts, g.hidden()])
        if h < LANDMARK_H:     # among 08a's patients with a vasopressor in 0-72 h, by in-hospital outcome
            died, alive = rec.get(("died", h)), rec.get(("alive", h))
            late = []
            if alive is not None:          # survivors to day 30: discharged alive, or an in-hospital death after it
                surv, late_d = g.hidden(), g.hidden()
                g.add(alive, [surv, late_d])
                g.add(S("any_vaso_Survived"), [surv, g.hidden()])
                g.add(S("ksurv_72"), [surv, g.hidden()])
                g.add(S("late_72"), [late_d, g.hidden()])
                late = [late_d]
            if died is not None or late:
                g.add(S("any_vaso_Died"), [*([died] if died is not None else []), *late, g.hidden()])


def _spec_09n(g, pub):
    """09n (2026-12-14): 07b's landmark Cox models with non-cardiovascular SOFA and first lactate on day 1 added
    (complete cases; 09 asserts each). Per landmark, the NEE models (mean NEE, any vasopressor) share their patients:
    the kept with both severity values (the 'sev' layer of the lattice of spec_links); the MAP models (hypotension
    burden, mean MAP) those of them with >= 1 MAP hour in 0-L h. So, as counts of the lattice, they are tied to 07b
    (the same models with every kept patient), to the other landmark, and at 72 h to 09e's main models (vasopressor:
    the same patients; hypotension: those with MAP values in both windows). Any vasopressor: 'n (p%)' exposed among
    the complete cases (and the unexposed: the rest); the other exposures' median [IQR] from the model's patients."""
    name, t = g.table("09n")
    if t is None:
        return
    S = lambda k: _shared(g, pub, k)   # noqa: E731
    for i in t.index:
        L, expo = _text(t, "Landmark (h)")[i], _text(t, "Exposure")[i]
        family = "kept" if expo.startswith(NEE_EXPOSURES) else "map" if expo.startswith(MAP_EXPOSURES) else None
        if family is None:
            continue
        p = g.count(name, i, "Patients", nan="none")
        d = g.count(name, i, "Deaths", nan="none")
        g.same(p, S(_kkey(family, "all", L, "sev")))
        g.same(d, S(_kkey(family, "d30", L, "sev")))
        col = "Exposure in these patients"
        x = None
        if expo.startswith("Any vasopressor"):
            x = g.count(name, i, col, nan="none")
            if x is not None and p is not None:
                g.percent_of(x, p)
                g.same(x, S(f"exposed_{_lm(L)}_sev"))
        elif p is not None:
            g.median(name, i, col, p, dash_min=1)
        _note_rules(g, t, i, p, d, x)


def spec_links(g, pub):
    """Relations between study-wide counts that no single table shows (always added; they cost
    nothing when the counts are unseen). Deaths: N_died = deaths with a valid survival time + deaths
    among the invalid ones. Per landmark L (07a / 07b / 07d / 05b):
        valid deaths    = died before L + in-hospital deaths of those kept (hdeaths_L)
        valid survivors = discharged alive before L + kept who survived (ksurv_L)
    and the kept as a lattice (_kept_lattice: by MAP in 0-L h, at 72 h also MAP values in both windows of notebook 09;
    by outcome; by the two severity values of 09n / 09e), e.g.
        kept_L          = hdeaths_L + ksurv_L = patients with MAP (map_patients_L) + without = kept_L_sev + kept_L_inc
        hdeaths_L       = deaths by day 30 (deaths_L, 07b) + later deaths
                        = deaths of the kept with MAP (map_hdeaths_L, 07d at 72 h) + without MAP
    At 72 h, 07b's exposed patients are among 03a's 'Patients with any vasopressor'.
    Landmarks are nested (utils.survival.landmark_frame: kept = survival time >= L; both landmarks
    before the day-30 horizon). For consecutive landmarks L1 < L2, with the patients who died /
    were discharged alive between them (died_L1_L2 / disch_L1_L2), in each severity layer (review 2026-12-14):
        died_before_L2  = died_before_L1 + died_L1_L2      disch_before_L2 = disch_before_L1 + disch_L1_L2
        kept_L1         = kept_L2 + died_L1_L2 + disch_L1_L2
        deaths_L1       = died_L1_L2 + deaths_L2           (all who die between them die by day 30)
        hdeaths_L1      = died_L1_L2 + hdeaths_L2          ksurv_L1 = disch_L1_L2 + ksurv_L2
        alive30_L1      = disch_L1_L2 + alive30_L2
        late_L1         = late_L2                          (a death after day 30 is kept at L2)
    e.g. the two 07b death counts give died_L1_L2, then 07a's died before L2 gives died before L1.
    The MAP-model subsets are not nested (a first MAP hour can fall between the landmarks).
    08b's missing values of the severity values and of MAP (_missing_links) tie them to the cohort."""
    S = lambda k: _shared(g, pub, k)   # noqa: E731
    g.add(S("N_died"), [S("valid_deaths"), S("excl_deaths")])
    g.add(S("excl_total"), [S("excl_deaths"), S("excl_surv")])
    g.add(S("N_valid"), [S("valid_deaths"), S("valid_surv")])
    g.add(S("N"), [S("N_died"), S("N_surv")])               # 08's Died / Survived columns: every cohort patient
    # Notebook 09 uses the 72 h kept even when 72 is not a configured landmark: every landmark relation also holds for
    # it, and leaving it out would leave 09's tables untied to the configured landmarks (review 2026-12-14, B4).
    landmarks = sorted({int(L) for L in pub.get("landmark_hours", (24, 72))} | {L9})
    for L in landmarks:
        _kept_lattice(g, pub, L)
    for L in landmarks:
        g.add(S("valid_deaths"), [S(f"died_before_{L}"), S(f"hdeaths_{L}")])
        g.add(S("valid_surv"), [S(f"disch_before_{L}"), S(f"ksurv_{L}")])
        g.add(S(f"kept_{L}"), [S(f"exposed_{L}"), S(f"unexposed_{L}")])
        if L == 72:   # 03a counts NEE > 0 over hours 0-71 for every cohort patient; 07b only the kept
            g.add(S("any_vaso"), [S("exposed_72"), S("exposed_not_kept_72")])
        if L == 24:   # 08a: NEE > 0 in hours 0-23, every patient; 09c: the 72 h kept exposed in 0-24 h
            g.add(S("any_vaso_24"), [S("exposed_24"), S("exposed_not_kept_24")])
            g.add(S("exposed_24"), [S("exposed_early_72"), S("exposed_early_gone_24_72")])
    for L in landmarks:
        # Everyone in the cohort who is not kept at L (invalid survival time, or died / discharged alive before L),
        # split by any vasopressor in 0-L h: 08a shows the exposure of every patient in 0-24 h and 0-72 h, 07b of the
        # kept (PHI audit B1, 2026-12-12: cohort - kept - (08a exposed - 07b exposed) was a count of 1-10).
        g.add(S("N"), [S(f"kept_{L}"), S(f"notkept_{L}")])
        g.add(S(f"notkept_{L}"), [S("excl_total"), S(f"died_before_{L}"), S(f"disch_before_{L}")])
        exposure = ALL_VASO.get(L)
        if exposure:
            g.add(S("N"), [S(exposure[0]), S(exposure[1])])
            g.add(S(exposure[1]), [S(f"unexposed_{L}"), S(f"unexposed_not_kept_{L}")])
            g.add(S(f"notkept_{L}"), [S(f"exposed_not_kept_{L}"), S(f"unexposed_not_kept_{L}")])
        if L == 72:   # >= 1 MAP hour in 0-72 h: every patient (03a, D1b) vs the kept (07b / 07d MAP models)
            g.add(S("with_map"), [S("map_patients_72"), S("map_not_kept_72")])
            # no MAP hour: 08b's 0-72 h MAP row (spec_08) = nomap_72 + nomap_not_kept_72 (_missing_links)
            g.same(S("miss_map72_Overall"), S("no_map"))
    _missing_links(g, pub, landmarks)
    _cif_links(g, pub, landmarks)
    _cross_landmarks(g, pub, landmarks)


EARLY_END = 24     # notebook 09's early window ends at 24 h (utils.course.EARLY): MAP / NEE windows 0-24 and 24-72 h
# Outcomes of a patient who leaves between two landmarks: died (a death by day 30, in hospital) or discharged alive.
GONE_OUTCOMES = {"all": ("died", "disch"), "d30": ("died",), "hd": ("died",), "alive30": ("disch",),
                 "hs": ("disch",), "late": ()}
ALL_VASO = {24: ("any_vaso_24", "no_vaso_24"), 72: ("any_vaso", "no_vaso")}   # every patient, NEE > 0 in 0-L h (08a, 03a)


def _slice_sums(g: Grid, V) -> None:
    """The outcome and severity-layer sums of _kept_lattice for a class of counts V(out, layer)."""
    for layer in SEV_LAYERS:
        g.add(V("all", layer), [V("d30", layer), V("alive30", layer)])
        g.add(V("alive30", layer), [V("hs", layer), V("late", layer)])
        g.add(V("hd", layer), [V("d30", layer), V("late", layer)])
        g.add(V("all", layer), [V("hd", layer), V("hs", layer)])
    for out in LATTICE_OUTCOMES:
        g.add(V(out, ""), [V(out, "sev"), V(out, "inc")])


def _cross_landmarks(g: Grid, pub: dict, landmarks) -> None:
    """Two landmarks L1 < L2 (every pair; review of the severity-adjusted models, second round, 2026-12-14). The
    engine sees a count that a reader gets by subtracting two shown counts only if it is a count of the grid (or the
    hidden part of one sum), so every nesting of the counts of two landmarks gets its own rest count:
        kept_L1         = kept_L2 + gone (died_L1_L2 + disch_L1_L2), by outcome and severity layer (as before)
        nomap_L1        = nomap_L2 + rest      (no MAP hour in 0-L2 h: none in 0-L1 h; each outcome and layer; B1)
        map_L1          = both_72 + rest       (MAP values in both windows of 09: a MAP hour in 0-24 h; L1 >= 24; B7)
        unexposed_L1    = unexposed_L2 + rest  (no NEE > 0 in 0-L2 h: none in 0-L1 h; each layer; B3)
        exposed_L1      = xk + xg, exposed_L2 = xk + lo, gone = xg + ug  (kept at L1 and exposed in 0-L1 h, then kept
                          at L2 (xk) or gone (xg); kept at L2 with NEE > 0 only in L1-L2 h (lo); gone, not exposed (ug))
    and, for every patient (08a / 03a exposure, 08b's MAP rows, _cross_vaso_all / _cross_map), the patients not kept
    at L1 and those who left between the landmarks by exposure / MAP in each window (B2, B8)."""
    S = lambda k: _shared(g, pub, k)   # noqa: E731
    for i, L1 in enumerate(landmarks):
        for L2 in landmarks[i + 1:]:
            if not _once(g, ("cross", L1, L2)):
                continue
            p = f"{L1}_{L2}"
            g.add(S(f"died_before_{L2}"), [S(f"died_before_{L1}"), S(f"died_{p}")])
            g.add(S(f"disch_before_{L2}"), [S(f"disch_before_{L1}"), S(f"disch_{p}")])
            g.add(S(f"notkept_{L2}"), [S(f"notkept_{L1}"), S(f"gone_{p}")])
            for layer in SEV_LAYERS:
                sfx = f"_{layer}" if layer else ""
                P = lambda k: S(f"{k}_{p}{sfx}")   # noqa: E731,B023
                K1 = lambda cls, out: S(_kkey(cls, out, L1, layer))   # noqa: E731,B023
                K2 = lambda cls, out: S(_kkey(cls, out, L2, layer))   # noqa: E731,B023
                died, disch, gone = P("died"), P("disch"), P("gone")
                g.add(gone, [died, disch])
                g.add(K1("kept", "all"), [K2("kept", "all"), died, disch])
                g.add(K1("kept", "all"), [K2("kept", "all"), gone])
                g.add(K1("kept", "d30"), [died, K2("kept", "d30")])     # all who die between them die by day 30
                g.add(K1("kept", "hd"), [died, K2("kept", "hd")])
                g.add(K1("kept", "hs"), [disch, K2("kept", "hs")])
                g.add(K1("kept", "alive30"), [disch, K2("kept", "alive30")])
                g.same(K1("kept", "late"), K2("kept", "late"))           # a death after day 30 is kept at L2
                for out in LATTICE_OUTCOMES:
                    g.add(K1("nomap", out), [K2("nomap", out), S(f"nomap_rest_{out}_{p}{sfx}")])
                    if L2 == L9 and L1 >= EARLY_END:
                        g.add(K1("map", out), [K2("both", out), S(f"both_rest_{out}_{p}{sfx}")])
                g.add(S(f"exposed_{L1}{sfx}"), [P("xk"), P("xg")])
                g.add(S(f"exposed_{L2}{sfx}"), [P("xk"), P("lo")])
                g.add(S(f"unexposed_{L1}{sfx}"), [S(f"unexposed_{L2}{sfx}"), P("unexp_rest")])
                g.add(P("unexp_rest"), [P("lo"), P("ug")])
                g.add(gone, [P("xg"), P("ug")])
            for k in ("died", "disch", "gone", "xk", "xg", "lo", "ug", "unexp_rest"):
                g.add(S(f"{k}_{p}"), [S(f"{k}_{p}_sev"), S(f"{k}_{p}_inc")])
            if L1 in ALL_VASO and L2 in ALL_VASO:
                _cross_vaso_all(g, S, p, L1, L2)
            if L1 == EARLY_END and L2 == L9:               # notebook 09's windows are these two landmarks' windows
                g.same(S(f"xk_{p}"), S("exposed_early_72"))
                g.same(S(f"xg_{p}"), S("exposed_early_gone_24_72"))
                _cross_map(g, S, p, L1, L2)


def _cross_vaso_all(g: Grid, S, p: str, L1: int, L2: int) -> None:
    """Every patient's exposure (NEE > 0) in 0-L1 h and 0-L2 h (08a's 0-24 h and 0-72 h rows, 03a) by landmark status.
    Not kept at L1 with NEE > 0 only in L1-L2 h (nkl) or in neither window (nkn); gone between the landmarks with NEE > 0
    only in L1-L2 h (ugl) or in neither (ugn). Only an invalid survival time can be nkl: NEE hours end at discharge /
    death (utils.hemodynamics.hourly_nee, #11), the time the survival time ends at."""
    P = lambda k: S(f"{k}_{p}")   # noqa: E731
    any1, no1 = ALL_VASO[L1]
    any2, no2 = ALL_VASO[L2]
    g.add(P("ug"), [P("ugl"), P("ugn")])
    g.add(S(f"exposed_not_kept_{L2}"), [S(f"exposed_not_kept_{L1}"), P("enk_rest")])
    g.add(P("enk_rest"), [P("xg"), P("ugl"), P("nkl")])
    # the exposed who left between the landmarks (xg = 09c's exposed_early_gone at 24 / 72 h) are not kept at L2:
    # their own remainder, as a reader subtracts them directly (invented site of the generic reader, 2026-12-14)
    g.add(S(f"exposed_not_kept_{L2}"), [P("xg"), P("enk_o")])
    g.add(P("enk_o"), [S(f"exposed_not_kept_{L1}"), P("ugl"), P("nkl")])
    g.add(S(f"unexposed_not_kept_{L1}"), [P("nkl"), P("nkn")])
    g.add(S(f"unexposed_not_kept_{L2}"), [P("ugn"), P("nkn")])
    g.add(S("excl_total"), [P("nkl"), g.hidden()])
    g.add(S(any2), [S(any1), P("vlo")])                      # NEE > 0 only in L1-L2 h, every patient
    g.add(P("vlo"), [P("lo"), P("ugl"), P("nkl")])
    g.add(S(no1), [S(no2), P("vlo")])


def _cross_map(g: Grid, S, p: str, L1: int, L2: int) -> None:
    """MAP across the 24 h and 72 h landmarks (L1 = the end of 09's early window, L2 = 72 h), each outcome and severity
    layer: the kept at 72 h with a MAP hour in 0-24 h (mk: MAP values in both windows (both_72) or only in 0-24 h (m24o))
    or without (nk: a first MAP hour in 24-72 h (fl) or none (nomap_72)); the gone between the landmarks with / without
    a MAP hour in 0-24 h (died: mgd / ngd, discharged: mgs / ngs). For every patient (08b's 0-24 h and 0-72 h MAP rows by
    column, 03a): the gone without a MAP hour in 0-24 h have one only in 24-72 h (gml) or none (gnone); the not kept at
    24 h: a MAP hour in 0-24 h (map_not_kept_24), only in 24-72 h (nkml) or none (nknone). Unlike NEE, MAP hours are not
    cut at discharge (utils.hemodynamics.hourly_map), so nkml is not tied to the invalid survival times: a relation the
    code does not make true could stop the audit at a site. 09a's 0-24 h block of the 72 h outcome groups
    (lmap_72_*_0_24) is mk."""
    V = lambda kind: (lambda out, layer: S(f"{kind}_{out}_{p}" + (f"_{layer}" if layer else "")))   # noqa: E731
    mk, nk, fl, m24o = V("mk"), V("nk"), V("fl"), V("m24o")
    for cls in (mk, nk, fl, m24o):
        _slice_sums(g, cls)
    for layer in SEV_LAYERS:
        sfx = f"_{layer}" if layer else ""
        gm = {"died": S(f"mgd_{p}{sfx}"), "disch": S(f"mgs_{p}{sfx}")}
        gn = {"died": S(f"ngd_{p}{sfx}"), "disch": S(f"ngs_{p}{sfx}")}
        g.add(S(f"died_{p}{sfx}"), [gm["died"], gn["died"]])
        g.add(S(f"disch_{p}{sfx}"), [gm["disch"], gn["disch"]])
        for out in LATTICE_OUTCOMES:
            K1 = lambda cls: S(_kkey(cls, out, L1, layer))   # noqa: E731,B023
            K2 = lambda cls: S(_kkey(cls, out, L2, layer))   # noqa: E731,B023
            mg = [gm[x] for x in GONE_OUTCOMES[out]]
            ng = [gn[x] for x in GONE_OUTCOMES[out]]
            a, b, f, m = mk(out, layer), nk(out, layer), fl(out, layer), m24o(out, layer)
            g.add(K1("map"), [a, *mg])
            g.add(K1("nomap"), [b, *ng])
            g.add(a, [K2("both"), m])
            g.add(b, [K2("nomap"), f])
            g.add(K2("map"), [a, f])
            g.add(K2("mnb"), [m, f])
            g.add(K2("knb"), [m, b])
            g.add(K2("kept"), [a, b])
            g.add(S(f"nomap_rest_{out}_{p}{sfx}"), [f, *ng])
            g.add(S(f"both_rest_{out}_{p}{sfx}"), [m, *mg])
    for x in ("mgd", "mgs", "ngd", "ngs"):
        g.add(S(f"{x}_{p}"), [S(f"{x}_{p}_sev"), S(f"{x}_{p}_inc")])
    g.same(S("lmap_72_died_0_24"), mk("d30", ""))
    g.same(S("lmap_72_alive_0_24"), mk("alive30", ""))
    g.same(S("lmap_72_0_24"), mk("all", ""))
    # Every patient, by 08b column (Died = in-hospital death at any time, Survived = discharged alive)
    cols = {"Died": ("mgd", "ngd", "hd", "N_died"), "Survived": ("mgs", "ngs", "hs", "N_surv")}
    for c, (mg_key, ng_key, out, n_col) in cols.items():
        C = lambda k: S(f"{k}_{p}_{c}")   # noqa: E731,B023
        g.add(S(f"{ng_key}_{p}"), [C("gml"), C("gnone")])
        g.add(S(f"nomap_not_kept_{L1}_{c}"), [C("nkml"), C("nknone")])
        g.add(S(f"nomap_not_kept_{L2}_{c}"), [C("gnone"), C("nknone")])
        g.add(S(f"map_not_kept_{L2}_{c}"), [S(f"map_not_kept_{L1}_{c}"), C("mnk_rest")])
        g.add(C("mnk_rest"), [S(f"{mg_key}_{p}"), C("gml"), C("nkml")])
        g.add(S(f"miss_map24_{c}"), [S(f"miss_map72_{c}"), C("mo")])        # a MAP hour only in 24-72 h
        g.add(C("mo"), [fl(out, ""), C("gml"), C("nkml")])
        g.add(S(n_col), [S(f"with_map24_{c}"), S(f"miss_map24_{c}")])       # a MAP hour in 0-24 h, every patient
        g.add(S(f"with_map24_{c}"), [S(_kkey("map", out, L1)), S(f"map_not_kept_{L1}_{c}")])
    for k in ("gml", "gnone", "nkml", "nknone", "mnk_rest", "mo"):
        g.add(S(f"{k}_{p}_Overall"), [S(f"{k}_{p}_Died"), S(f"{k}_{p}_Survived")])
    for L in (L1, L2):
        g.add(S(f"map_not_kept_{L}"), [S(f"map_not_kept_{L}_Died"), S(f"map_not_kept_{L}_Survived")])
    g.add(S(f"map_not_kept_{L2}"), [S(f"map_not_kept_{L1}"), S(f"mnk_rest_{p}_Overall")])
    g.add(S("miss_map24_Overall"), [S("miss_map72_Overall"), S(f"mo_{p}_Overall")])
    g.add(S("N"), [S("with_map24_Overall"), S("miss_map24_Overall")])
    g.add(S("with_map24_Overall"), [S(f"map_patients_{L1}"), S(f"map_not_kept_{L1}")])
    g.add(S("with_map24_Overall"), [S("with_map24_Died"), S("with_map24_Survived")])
    g.add(S("with_map"), [S("with_map24_Overall"), S(f"mo_{p}_Overall")])


def _missing_links(g, pub, landmarks):
    """08b's patients missing a severity value or a MAP window (every patient; Overall = Died + Survived) among the
    kept at each landmark and the rest (review 2026-12-14). Not kept at L: an invalid survival time or died /
    discharged alive before L, by in-hospital death (nk_deaths_L, nk_surv_L).
    Severity: the kept without both values (the 'inc' layer of the lattice) are at least those missing lactate, at
    least those missing the SOFA, at most both together, in each column (Overall: all kept; Died: their in-hospital
    deaths; Survived: discharged alive); kept at a later landmark are kept at an earlier one.
    MAP: a kept patient without a MAP hour in 0-L h (07b's MAP-model exclusions, nomap_L) is missing in 08b's 0-L h
    MAP row (L = 24 and 72), in its column."""
    S = lambda k: _shared(g, pub, k)   # noqa: E731
    cols = D8_OUTCOME_COLS
    for L in landmarks:
        g.add(S(f"nk_deaths_{L}"), [S("excl_deaths"), S(f"died_before_{L}")])
        g.add(S(f"nk_surv_{L}"), [S("excl_surv"), S(f"disch_before_{L}")])
        g.add(S(f"notkept_{L}"), [S(f"nk_deaths_{L}"), S(f"nk_surv_{L}")])
        nk = {"Overall": S(f"notkept_{L}"), "Died": S(f"nk_deaths_{L}"), "Survived": S(f"nk_surv_{L}")}
        for key in ("miss_lac", "miss_sofa1"):
            for c in cols:
                kept_part, rest = S(f"{key}_kept_{L}_{c}"), S(f"{key}_notkept_{L}_{c}")
                g.add(S(f"{key}_{c}"), [kept_part, rest])
                g.add(nk[c], [rest, g.hidden()])
            for part in ("kept", "notkept"):
                g.add(S(f"{key}_{part}_{L}_Overall"), [S(f"{key}_{part}_{L}_Died"), S(f"{key}_{part}_{L}_Survived")])
        for c, out in cols.items():
            inc, lac, sofa = S(_kkey("kept", out, L, "inc")), S(f"miss_lac_kept_{L}_{c}"), S(f"miss_sofa1_kept_{L}_{c}")
            g.leq({lac: 1.0, inc: -1.0}, 0.0)
            g.leq({sofa: 1.0, inc: -1.0}, 0.0)
            g.leq({inc: 1.0, lac: -1.0, sofa: -1.0}, 0.0)
        window = {24: "miss_map24", 72: "miss_map72"}.get(L)
        if window:
            for c, out in cols.items():
                sub = "" if c == "Overall" else f"_{c}"
                rest = S(f"nomap_not_kept_{L}{sub}")
                g.add(S(f"{window}_{c}"), [S(_kkey("nomap", out, L)), rest])
                g.add(nk[c], [rest, S(f"map_not_kept_{L}{sub}")])
            g.add(S(f"nomap_not_kept_{L}"), [S(f"nomap_not_kept_{L}_Died"), S(f"nomap_not_kept_{L}_Survived")])
            g.add(S(f"notkept_{L}"), [S(f"map_not_kept_{L}"), S(f"nomap_not_kept_{L}")])
    for L1, L2 in zip(landmarks, landmarks[1:]):
        for key in ("miss_lac", "miss_sofa1"):
            for c in cols:
                g.add(S(f"{key}_kept_{L1}_{c}"), [S(f"{key}_kept_{L2}_{c}"), g.hidden()])
                g.add(S(f"{key}_notkept_{L2}_{c}"), [S(f"{key}_notkept_{L1}_{c}"), g.hidden()])


def _cif_links(g, pub, landmarks):
    """05b's time points (2026-12-12). At each, died + discharged alive + still in hospital = the valid survival
    times. At a landmark hour they are 07a's three groups (died / discharged before the hour, kept). At the last
    time point (the horizon, day 30, counted up to and including hour 720 like 07b) died = died before L + 07b's
    deaths by day 30, and the kept at L = their deaths + discharged alive by day 30 + still in hospital (who later
    die - the late deaths - or are discharged). In between (days 7 and 14, also counted up to the end of the
    hour), deaths and discharges since the last landmark are among its kept, its deaths by day 30 among 07b's,
    and the deaths of the 72 h kept with MAP in both windows by that hour are 09g's day (all patterns)."""
    S = lambda k: _shared(g, pub, k)   # noqa: E731
    times = sorted({int(k.rsplit("_", 1)[1]) for k in g.shared if k.startswith("cif_died_")})
    if not times or not landmarks:
        return
    last, horizon = landmarks[-1], times[-1]
    for t in times:
        died, disch, still = S(f"cif_died_{t}"), S(f"cif_disch_{t}"), S(f"cif_still_{t}")
        g.add(S("N_valid"), [died, disch, still])
        if t in landmarks:
            g.same(died, S(f"died_before_{t}"))
            g.same(disch, S(f"disch_before_{t}"))
            g.same(still, S(f"kept_{t}"))
        elif t == horizon and t > last:
            for L in landmarks:
                g.add(died, [S(f"died_before_{L}"), S(f"deaths_{L}")])
                g.add(disch, [S(f"disch_before_{L}"), S(f"kdisch30_{L}")])
                g.add(S(f"kept_{L}"), [S(f"deaths_{L}"), S(f"kdisch30_{L}"), still])
            g.add(still, [S(f"late_{last}"), S("after30_disch")])
            g.add(S("valid_surv"), [disch, S("after30_disch")])
            # every in-hospital death / discharge alive (04a, 08's columns) = by day 30 + the rest (an invalid
            # survival time, or after day 30): its own count, as a reader subtracts them directly (generic reader)
            g.add(S("N_died"), [died, S("deaths_rest_30")])
            g.add(S("deaths_rest_30"), [S("excl_deaths"), S(f"late_{last}")])
            g.add(S("N_surv"), [disch, S("disch_rest_30")])
            g.add(S("disch_rest_30"), [S("excl_surv"), S("after30_disch")])
        elif last < t < horizon:
            kd, kdis = S(f"cifk_died_{t}"), S(f"cifk_disch_{t}")          # among the kept at the last landmark
            g.add(died, [S(f"died_before_{last}"), kd])
            g.add(disch, [S(f"disch_before_{last}"), kdis])
            g.add(S(f"kept_{last}"), [kd, kdis, still])
            g.add(S(f"deaths_{last}"), [kd, S(f"cifk_died_later_{t}")])
            g.add(S(f"kdisch30_{last}"), [kdis, S(f"cifk_disch_later_{t}")])
            if last == 72:
                g.add(kd, [S(f"both_deaths_72_h{t}"), S(f"nonboth_deaths_72_h{t}")])
                g.add(S("both_deaths_72"), [S(f"both_deaths_72_h{t}"), S(f"both_deaths_72_after_h{t}")])
                # the kept without MAP values in both windows (knb_72): their deaths by day 30 by that hour and after
                g.add(S("knb_deaths_72"), [S(f"nonboth_deaths_72_h{t}"), S(f"nonboth_deaths_72_after_h{t}")])
                g.add(S(f"cifk_died_later_{t}"), [S(f"both_deaths_72_after_h{t}"), S(f"nonboth_deaths_72_after_h{t}")])
    for t1, t2 in zip(times, times[1:]):       # counts by a time point are among those by the next one
        g.add(S(f"cif_died_{t2}"), [S(f"cif_died_{t1}"), g.hidden()])
        g.add(S(f"cif_disch_{t2}"), [S(f"cif_disch_{t1}"), g.hidden()])
    mid = [t for t in times if last < t < horizon]
    for t1, t2 in zip(mid, mid[1:]):           # among the kept at the last landmark, too (review 2026-12-14, B6)
        for k in ("cifk_died", "cifk_disch") + (("both_deaths_72_h", "nonboth_deaths_72_h") if last == 72 else ()):
            sep = "" if k.endswith("_h") else "_"
            g.add(S(f"{k}{sep}{t2}"), [S(f"{k}{sep}{t1}"), g.hidden()])


# ----------------------------------------------------------------------------------------------
# D1 data-quality checks. Patients tables (D1b, D1f) and, since 2026-12-12 (user decision), the record tables:
# D1a splits 03a's MAP records by vital_name, D1c / D1d split 03a's vasopressor records by drug and unit / by MAR
# action, D1e counts records at the same time (03a's merged records come from them).
# ----------------------------------------------------------------------------------------------

D1C_USE = {"yes, as rate 0": "zero", "no: unit not supported": "unsup", "yes, converted with": "weight", "yes": "yes"}

def spec_d1(g, pub):
    S = lambda k: _shared(g, pub, k)   # noqa: E731
    _spec_d1_records(g, pub, S)
    N = _shared(g, pub, "N")
    b_name, b = g.table("D1b")
    if b is not None:
        lab = b.columns[0]
        cells = []
        for i in b.index:
            c = g.count(b_name, i, "Patients", nan="none")
            cells.append(c)
            if str(b.at[i, lab]).startswith("No MAP"):
                g.same(c, _shared(g, pub, "no_map"))
        g.add(N, cells)
    f_name, f = g.table("D1f")
    if f is not None and "Measure" in f.columns:
        pts = [i for i in f.index if str(f.at[i, "Measure"]).startswith("Patients")]
        prev = None
        for i in pts:            # nested rows: each is a subset of the cohort and of the row above
            c = g.count(f_name, i, "Count", nan="none")
            g.complement(N, c)
            if prev is not None:
                g.complement(prev, c)
            prev = c


def _spec_d1_records(g, pub, S):
    a_name, a = g.table("D1a")
    if a is not None and "Records" in a.columns:
        pct_col = next((c for c in a.columns if str(c).startswith("% of records")), None)
        med_col = next((c for c in a.columns if str(c).startswith("Value, median")), None)
        ex = _text(a, "Excluded by map_exclude_name_regex")
        recs, outs_kept = {}, []
        for i in a.index:
            c = g.count(a_name, i, "Records", nan="none")
            recs[i] = c
            _link(g, c, a_name, i, [x for x in (pct_col, med_col) if x])
            if c is None:
                continue
            if med_col:                                   # from the records with a value (>= 11 when shown)
                with_value = g.hidden()
                g.add(c, [with_value, g.hidden()])
                g.median(a_name, i, med_col, with_value, dash_min=1)
            if pct_col:                                   # % of the records within 20-180 mmHg
                inside = g.pct_count(a_name, i, pct_col, denom=c)
                out = g.complement(c, inside)
                if ex[i] == "no":
                    outs_kept.append(out)
        g.add(S("rec_map"), list(recs.values()))
        g.add(S("rec_map_excl"), [c for i, c in recs.items() if ex[i] == "yes"])
        _, a03 = g.table("03a")
        rng = str(pct_col or "").removeprefix("% of records ").strip()
        out_row = _first(a03, "Measure", "MAP readings outside") if a03 is not None else None
        if pct_col and out_row is not None and rng and rng in str(a03.at[out_row, "Measure"]):
            # 03a's out-of-range readings: the measured ones of the names kept, plus derived ones (from SBP / DBP)
            g.add(S("rec_out_range"), outs_kept + [S("derived_out_range")])
            g.add(S("rec_pairs"), [S("derived_out_range"), g.hidden()])
    drug_total = lambda d: S(f"rec_drug_{d}")   # noqa: E731
    c_name, c = g.table("D1c")
    if c is not None and "Records" in c.columns:
        use, c_drug = _text(c, "Used by notebook 03"), _text(c, "Drug")
        groups = {}
        for i in c.index:
            cell = g.count(c_name, i, "Records", nan="none")
            key = next((v for k, v in D1C_USE.items() if use[i].startswith(k)), "other")
            groups.setdefault(("use", key), []).append(cell)
            groups.setdefault(("drug", c_drug[i]), []).append(cell)
            if key == "zero":
                groups.setdefault(("drug_zero", c_drug[i]), []).append(cell)
        g.add(S("rec_pressor"), [x for k, v in groups.items() if k[0] == "use" for x in v])
        for (kind, k), cells in groups.items():
            if kind == "drug":
                g.add(drug_total(k), cells)
                # D1c and D1d count the same records, and both take 'rate 0' from rate_zero_mask: per drug, the rate-0
                # rows of D1c add up to D1d's rows with 'Rate 0 in notebook 03' = yes (and so the other rows to the
                # 'no' rows). PHI audit 2026-12-13: without this split, hidden records were given back exactly.
                g.same(S(f"rec_rate0_drug_{k}"), _sum_of(g, groups.get(("drug_zero", k), [])))
        # Notebook 03 drops records with no admin_dttm first; D1c counts every record, so each use = 03a's count
        # (of the timed records) + the untimed records of that use.
        nt = {k: S(f"rec_no_time_{k}") for k in ("zero", "unsup", "weight", "yes", "other")}
        g.add(S("rec_no_time"), list(nt.values()))
        g.same(S("rec_rate0_all"), _sum_of(g, groups.get(("use", "zero"), [])))
        g.add(S("rec_rate0_all"), [S("rec_rate0"), nt["zero"]])
        g.add(_sum_of(g, groups.get(("use", "unsup"), [])), [S("rec_unsupported"), nt["unsup"]])
        g.add(_sum_of(g, groups.get(("use", "weight"), [])), [S("rec_no_weight"), S("rec_converted"), nt["weight"]])
    d_name, d = g.table("D1d")
    if d is not None and "Records" in d.columns:
        rate0 = _text(d, "Rate 0 in notebook 03")
        cells = {i: g.count(d_name, i, "Records", nan="none") for i in d.index}
        g.add(S("rec_pressor"), list(cells.values()))
        g.same(S("rec_rate0_all"), _sum_of(g, [x for i, x in cells.items() if rate0[i] == "yes"]))
        d_drug = _text(d, "Drug")
        for drug in dict.fromkeys(d_drug):
            g.add(drug_total(drug), [x for i, x in cells.items() if d_drug[i] == drug])
            g.same(S(f"rec_rate0_drug_{drug}"),           # = D1c's rate-0 rows of the drug (above)
                   _sum_of(g, [x for i, x in cells.items() if d_drug[i] == drug and rate0[i] == "yes"]))
    e_name, e = g.table("D1e")
    if e is not None and "Measure" in e.columns:
        r = _rows_by_prefix(e, "Measure", ["Patient-drug-times with two", "… records in them", "… of which mix"])
        get = lambda k: g.count(e_name, r[k], "Count", nan="none") if k in r else None   # noqa: E731
        pdt, rec, mix = get("Patient-drug-times with two"), get("… records in them"), get("… of which mix")
        if pdt is not None and rec is not None:
            extra = g.hidden()                    # records beyond the first of each time: >= 1 per time
            g.add(rec, [pdt, extra])
            g.add(extra, [pdt, g.hidden()])
            # Notebook 03 merges the same times after its drops: merged = extra - (records lost from these times),
            # and those are among the records dropped for their unit, a missing weight or the cap.
            lost = g.hidden()
            g.add(extra, [S("rec_merged"), lost])
            g.add(S("rec_dropped_late"), [lost, g.hidden()])
        g.complement(pdt, mix)


SPECS = [
    (("00a", "00b", "00c", "00d"), spec_00),
    (("01b", "01d", "01e", "01f", "01g"), spec_01),
    (("03a",), spec_03),
    (("04a",), spec_04),
    (("05a", "05b", "05f"), spec_05),
    (("06c",), spec_06),
    (("07a", "07b", "07d"), spec_07),
    (("08a", "08b"), spec_08),
    (("08d",), spec_08d),
    (("09a", "09c", "09e", "09g", "09j", "09l", "09n"), spec_09),
    (("D1a", "D1b", "D1c", "D1d", "D1e", "D1f"), spec_d1),
]


def build_grid(tables: dict[str, pd.DataFrame], public: dict | None = None,
               context: dict[str, pd.DataFrame] | None = None, published: bool = False) -> Grid:
    """One grid over `tables` and the already-published `context` tables. Context cells are fixed
    (a reader has them; they cannot be hidden any more), so only `tables` cells are hidden.
    A '—' median of a published table (context, or all tables with published=True, as in the D2 audit) can be
    the n < 11 rule or protection, so it gives no range; this run's own '—' medians are the n < 11 rule."""
    context = {k: v for k, v in (context or {}).items() if k not in tables}
    g = Grid({**context, **tables})
    pub = dict(public or {})
    # Landmarks: from the 07a table when present (D2 audit), else as passed by the notebook.
    _, lm = g.table("07a")
    if lm is not None:
        pub["landmark_hours"] = sorted({int(L) for L in pd.to_numeric(lm["Landmark (h)"], errors="coerce").dropna()})
    for codes, spec in SPECS:
        if any(g.table(c)[0] for c in codes):
            spec(g, pub)
    spec_links(g, pub)
    for cell in g.cells.values():
        if cell.where is None:
            continue
        if cell.where[0] in context and cell.state == SHOWN:
            cell.state = CONST
        if cell.kind == "median" and cell.state == PRIMARY and (published or cell.where[0] in context):
            cell.state = MASKED
    return g


# Tables that count as one when each table is protected by itself, because the numbers of one are parts or percentages
# of a total that another shows: 00b's % filled, 00c's categories and 00d's years are of the rows in 00a (two columns of
# one CLIF table in 00c even give each other's hidden category without 00a); 08b's % are of the N row of 08a.
ONE_TABLE = (("00a", "00b", "00c", "00d"), ("08a", "08b"))


def table_units(tables: dict[str, pd.DataFrame]) -> list[dict[str, pd.DataFrame]]:
    """The tables as the units that are protected and audited by themselves (setting protect_across_tables = false):
    one table each, except the groups of ONE_TABLE."""
    def unit(name):
        return next((group for group in ONE_TABLE if any(re.search(rf"(^|_){c}_", name) for c in group)), name)

    out: dict = {}
    for name, df in tables.items():
        out.setdefault(unit(name), {})[name] = df
    return list(out.values())


def protect_tables(tables: dict[str, pd.DataFrame], public: dict | None = None,
                   context: dict[str, pd.DataFrame] | None = None) -> dict[str, pd.DataFrame]:
    """The same tables with every cell hidden that would let a reader work out a count of 1-10,
    also when combined with the context tables (earlier notebooks' shared files)."""
    g = build_grid(tables, public, context)
    try:
        masked = g.protect()
    except ValueError as e:
        raise ValueError(f"{e} If only earlier notebooks' shared tables are involved, they were written by "
                         "another run: re-run the notebooks in order (uv run python run_all.py).") from None
    out = g.apply(masked)
    return {name: out[name] for name in tables}


def audit_tables(tables: dict[str, pd.DataFrame], public: dict | None = None) -> list[str]:
    """Readable list of the counts of 1-10 a reader can work out from these tables. Locations only:
    the values are never printed (a site may paste this list into an e-mail)."""
    g = build_grid(tables, public, published=True)
    out = list(g.pct_leaks()) + g.link_leaks()
    for p in g.all_problems():
        if p["kind"] in ("cell", "bound", "range"):
            c = g.cells[p["cell"]]
            near = [plain_loc(w) for w in g.near(p["cell"])]
            where = plain_loc(c.where) if c.where else f"an unseen count (from the shown cells around it, e.g. {near})"
            how = {"bound": " with the medians (shown from >= 11 patients)",
                   "range": " by combining several sums and bounds"}.get(p["kind"], "")
            out.append(f"{where}: a count of 1-10 can be worked out{how}")
        else:
            cells = [plain_loc(g.cells[k].where) if g.cells[k].where else "unseen" for k in p["cells"]]
            out.append(f"sum of {len(cells)} hidden cells is a count of 1-10: {cells[:4]}")
    if g.ranges_inconsistent:   # fail closed (buddy test 2026-12-13): the range and median checks could not run
        out.append("the shown numbers of these tables do not fit the audit's sums (a file edited by hand, files of "
                   "different runs, or a rule of the audit that does not hold at this site), so the range check could "
                   "not run: re-run the kit and audit again; if it stays, tell the coordinating center")
    return out
