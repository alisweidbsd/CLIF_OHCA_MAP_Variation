"""A '—' that may stand for 0 (buddy test round 2, 2026-12-13). Every number in these tests is invented.

The audit reads a hidden count as 1 or more: zeros are shown, and protection only hides counts above 0. Two kinds of
'—' can still be 0, and a reader knows it from the kit's rules:
- Table 1 (04a) hides its counts under 11 with zeros included, then whole rows, and both outcome columns when there
  are fewer than 11 survivors or deaths: a survivor / non-survivor cell, and any cell of a yes/no row;
- a % that goes with its hidden denominator (07d, 09g, D1a) goes whatever its count.
Read as 1 or more, they made the sums of a correct small site contradict each other (e.g. four hidden patterns of
09g with "1 or more deaths" each, where another table allows at most 3), so the range check could not run:
protection ran without it, and the audit (which now fails closed on it) stopped the run.
Not 0 in Table 1, as a reader of utils/tables.py knows (PHI audit, 2026-12-13): the Overall of a race / ethnicity
level (listed only when a patient has it), and the N and Mortality rows (Table 1 is built only with a survivor and a
death). Read as possibly 0, the audit would miss a count a reader can work out."""

import pandas as pd

from utils.disclosure import Grid
from utils.disclosure_specs import audit_tables, build_grid, protect_tables
from utils.tables import hide_whole_rows, suppress_small_cells

T1 = "04a_table1_by_survival"
COLS = ["Variable", "Level", "Overall", "Survivors", "NonSurvivors", "PValue"]
DEATH_PCT = "Cumulative incidence of death (%)"


def _published_table1(rows, public=None, few_deaths=False):
    """As notebook 04: the under-11 rule, both outcome columns hidden when there are fewer than 11 deaths,
    protection, then whole rows."""
    t, _ = suppress_small_cells(pd.DataFrame(rows, columns=COLS))
    if few_deaths:
        t[["Survivors", "NonSurvivors", "PValue"]] = "—"
        t.loc[t["Variable"] == "Mortality, n (%)", "Overall"] = "—"
    return hide_whole_rows(protect_tables({T1: t}, public=public)[T1])


def _hidden_table1_cells(g, t):
    return [k for k, c in g.cells.items()
            if c.where is not None and c.where[0] == T1 and str(t.at[c.where[1], c.where[2]]).strip() == "—"]


def _np(n, of):
    """A Table 1 count cell, 'n (p%)'."""
    return f"{n} ({100 * n / of:.1f}%)"


def test_hidden_table1_outcome_counts_may_be_0_a_listed_level_has_1_or_more():
    # All 50 deaths are White. Asian (9) is hidden with its row, and Black with it (else 200 - 120 - 71 = 9); their
    # non-survivor cells are 0, so White's 50 goes too (else 50 - 50 = 0 of the hidden ones), and with it its row.
    t = _published_table1([["N", "", "200", "150", "50", ""], ["Mortality, n (%)", "", "50 (25.0%)", "", "", ""],
                           ["Race, n (%)", "", "", "", "", ""],
                           ["", "White (reference)", "120 (60.0%)", "70 (46.7%)", "50 (100.0%)", ""],
                           ["", "Asian", "9 (4.5%)", "9 (6.0%)", "0 (0.0%)", "0.300"],
                           ["", "Black or African American", "71 (35.5%)", "71 (47.3%)", "0 (0.0%)", "0.001"]])
    assert (t.loc[t["Level"].isin(["Asian", "Black or African American"]), "NonSurvivors"] == "—").all()
    assert not audit_tables({T1: t})
    g = build_grid({T1: t}, None, published=True)
    hidden = _hidden_table1_cells(g, t)
    never_0 = [k for k in hidden if g._never_zero(k)]
    assert len(hidden) == 9 and len(never_0) == 3                       # the 3 levels' Overall: 1 or more
    assert all(g.cells[k].where[2] == "Overall" for k in never_0)      # their 6 outcome cells: maybe 0


def test_a_listed_level_has_1_or_more_patients_so_levels_of_1_each_are_found():
    # 22 levels of 1 patient (names beyond the CLIF lists), 11 survivors and 11 deaths: every column's hidden total is
    # 11 or more, so the under-11 rule hides nothing else, but 200 - 178 = 22 patients in 22 listed levels gives each.
    levels = [["", f"Level {i:02d}", _np(1, 200), _np(i % 2, 150), _np(1 - i % 2, 50), "0.500"] for i in range(22)]
    rows = [["N", "", "200", "150", "50", ""], ["Mortality, n (%)", "", _np(50, 200), "", "", ""],
            ["Race, n (%)", "", "", "", "", ""],
            ["", "White (reference)", _np(178, 200), _np(139, 150), _np(39, 50), ""]] + levels
    t, _ = suppress_small_cells(pd.DataFrame(rows, columns=COLS))
    assert (t.loc[4:, "Overall"] == "—").all() and t.at[3, "Overall"] != "—"      # the under-11 rule alone
    assert sum("can be worked out" in p for p in audit_tables({T1: t})) == 22
    published = _published_table1(rows)                                              # protection hides more
    assert (published == "—").sum().sum() > (t == "—").sum().sum() and not audit_tables({T1: published})


def test_table1_n_and_mortality_are_never_0_so_a_bound_of_1_death_elsewhere_gives_the_count():
    # 14 patients, 1 death: notebook 04 hides both outcome columns and the Mortality count. Table 1 is built only with
    # a survivor and a death, so when another table allows at most 1 death, the hidden number of deaths is exactly 1.
    pub = {"N": 14}
    t = _published_table1([["N", "", "14", "13", "1", ""], ["Mortality, n (%)", "", _np(1, 14), "", "", ""],
                           ["Race, n (%)", "", "", "", "", ""],
                           ["", "White (reference)", _np(8, 14), _np(7, 13), _np(1, 1), ""],
                           ["", "Asian", _np(2, 14), _np(2, 13), _np(0, 1), "0.900"],
                           ["", "Black or African American", _np(4, 14), _np(4, 13), _np(0, 1), "0.600"]],
                          public=pub, few_deaths=True)
    g = build_grid({T1: t}, pub, published=True)
    g.leq({g.shared["N_died"]: 1.0}, 1)
    found = {g.cells[p["cell"]].where for p in g.all_problems() if p.get("cell") is not None}
    assert found & {(T1, 0, "NonSurvivors"), (T1, 1, "Overall")}
    assert not g.ranges_inconsistent


def test_table1_columns_hidden_for_few_deaths_fit_a_small_number_of_deaths():
    # 14 patients, 2 deaths, three race levels: notebook 04 hides every race row (all under 11) and both outcome
    # columns, zeros included. Another table allows at most 2 deaths (e.g. a survivor median shown from 12 or more):
    # three hidden non-survivor cells of "1 or more" could not fit.
    pub = {"N": 14}
    t = _published_table1([["N", "", "14", "12", "2", ""], ["Mortality, n (%)", "", "2 (14.3%)", "", "", ""],
                           ["Race, n (%)", "", "", "", "", ""],
                           ["", "White (reference)", "8 (57.1%)", "6 (50.0%)", "2 (100.0%)", ""],
                           ["", "Asian", "2 (14.3%)", "2 (16.7%)", "0 (0.0%)", "0.900"],
                           ["", "Black or African American", "4 (28.6%)", "4 (33.3%)", "0 (0.0%)", "0.600"]],
                          public=pub, few_deaths=True)
    assert (t[["Survivors", "NonSurvivors"]] == "—").all().all()
    g = build_grid({T1: t}, pub, published=True)
    g.leq({g.shared["N_died"]: 1.0}, 2)
    g.problems()
    assert not g.ranges_inconsistent


def test_table1_a_count_of_1_to_10_the_shown_cells_give_is_still_found():
    # Zeros may hide under '—', but a hidden cell the shown ones give exactly is still found: 200 - 120 - 71 = 9.
    t = pd.DataFrame([["N", "", "200", "150", "50", ""], ["Race, n (%)", "", "", "", "", ""],
                      ["", "White (reference)", "120 (60.0%)", "90 (60.0%)", "30 (60.0%)", ""],
                      ["", "Asian", "—", "—", "—", "—"],
                      ["", "Black or African American", "71 (35.5%)", "54 (36.0%)", "17 (34.0%)", "0.700"]],
                     columns=COLS)
    problems = audit_tables({T1: t})
    assert sum("can be worked out" in p for p in problems) == 3          # 9 overall, 6 survivors, 3 deaths
    assert not any("do not fit" in p for p in problems)


def test_a_percent_hidden_with_its_denominator_may_be_0_one_hidden_for_itself_may_not():
    g = Grid({"x": pd.DataFrame({"Patients": ["—", "100"], "Deaths (%)": ["—", "—"]})})
    hidden_n, shown_n = g.count("x", 0, "Patients"), g.count("x", 1, "Patients")
    with_its_denominator = g.pct_count("x", 0, "Deaths (%)", denom=hidden_n)
    for_itself = g.pct_count("x", 1, "Deaths (%)", denom=shown_n)
    assert not g._never_zero(with_its_denominator)      # it goes with the hidden patients, whatever its count
    assert g._never_zero(for_itself)                     # 1-10, or hidden for protection (above 0)
    assert g._never_zero(hidden_n)


def test_deaths_of_patterns_hidden_with_their_size_may_be_0():
    # A small site's 09g: every pattern size is hidden, so every % goes with it. Another table allows at most 3
    # deaths in the four patterns by this day (e.g. 11 or more of 14 alive): four hidden % read as "1 or more
    # deaths" each could not fit.
    curve = pd.DataFrame({"Patients": ["—"] * 4, DEATH_PCT: ["—"] * 4})
    g = Grid({"09g": curve})
    deaths = [g.pct_count("09g", i, DEATH_PCT, denom=g.count("09g", i, "Patients")) for i in curve.index]
    total = g.hidden()
    g.add(total, deaths)
    g.leq({total: 1.0}, 3)
    g.problems()
    assert not g.ranges_inconsistent
