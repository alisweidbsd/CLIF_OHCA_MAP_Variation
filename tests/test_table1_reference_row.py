"""Table 1's reference level (PHI audit, 2026-12-13). Every number in these tests is invented.

The reference level of a race / ethnicity block is its largest level, never Unknown, Other or Missing
(utils.tables.pick_reference), and each P of the block compares a level with it (cat_level_vs_reference). A reader
of the code knows both. When the reference row is hidden:
- a shown P of another level would help work out the reference's hidden counts, so every P of the block goes;
- 'the reference is the largest' bounds the hidden levels: the audit counts it, and protection hides more."""

import pandas as pd

from utils.disclosure_specs import audit_tables, protect_tables
from utils.tables import hide_whole_rows, suppress_small_cells

T1 = "04a_table1_by_survival"
COLS = ["Variable", "Level", "Overall", "Survivors", "NonSurvivors", "PValue"]


def _np(n, of):
    """A Table 1 count cell, 'n (p%)'."""
    return f"{n} ({100 * n / of:.1f}%)"


def _published(rows):
    """As notebook 04: the under-11 rule, protection, then whole rows."""
    t, _ = suppress_small_cells(pd.DataFrame(rows, columns=COLS))
    return hide_whole_rows(protect_tables({T1: t})[T1])


HEAD = [["N", "", "100", "70", "30", ""], ["Mortality, n (%)", "", _np(30, 100), "", "", ""],
        ["Race, n (%)", "", "", "", "", ""]]
# White, the reference, is hidden for its 8 deaths; Black is shown.
HIDDEN_REFERENCE = HEAD + [["", "White (reference)", _np(40, 100), _np(32, 70), _np(8, 30), ""],
                           ["", "Asian", _np(2, 100), _np(1, 70), _np(1, 30), "0.900"],
                           ["", "Black or African American", _np(30, 100), _np(15, 70), _np(15, 30), "0.040"],
                           ["", "Other", _np(28, 100), _np(22, 70), _np(6, 30), "0.800"]]


def _row(t, level):
    return t.index[t["Level"] == level][0]


def test_with_the_reference_row_hidden_every_p_of_its_block_goes():
    t = _published(HIDDEN_REFERENCE)
    black = _row(t, "Black or African American")
    assert t.at[_row(t, "White (reference)"), "Overall"] == "—"
    assert t.at[black, "Overall"] != "—" and t.at[black, "PValue"] == "—"     # its counts stay, its P goes
    assert not audit_tables({T1: t})


def test_the_audit_finds_a_p_shown_next_to_a_hidden_reference_row():
    t = _published(HIDDEN_REFERENCE)
    black = _row(t, "Black or African American")
    for p in ("0.040", "<0.001"):                  # a table written by an older kit, or edited by hand
        t.at[black, "PValue"] = p
        assert any("gives back" in m for m in audit_tables({T1: t})), p


def test_a_shown_reference_row_keeps_the_p_values():
    t = _published([["N", "", "200", "140", "60", ""], ["Mortality, n (%)", "", _np(60, 200), "", "", ""],
                    ["Race, n (%)", "", "", "", "", ""],
                    ["", "White (reference)", _np(100, 200), _np(70, 140), _np(30, 60), ""],
                    ["", "Asian", _np(12, 200), _np(6, 140), _np(6, 60), "0.500"],
                    ["", "Black or African American", _np(74, 200), _np(57, 140), _np(17, 60), "0.700"],
                    ["", "Other", _np(14, 200), _np(7, 140), _np(7, 60), "0.600"]])
    assert t.at[_row(t, "Black or African American"), "PValue"] == "0.700"
    assert t.at[_row(t, "Asian"), "PValue"] == "—" and not audit_tables({T1: t})


def test_a_hidden_reference_is_the_largest_level_so_a_tie_and_two_levels_of_1_are_found():
    # White (the reference, hidden for its 9 deaths) has as many patients as Black (shown), 30. Being the largest
    # level, it has 30 or more, which leaves exactly 1 each of the 32 hidden patients to Asian and AIAN.
    rows = [["N", "", "62", "36", "26", ""], ["Mortality, n (%)", "", _np(26, 62), "", "", ""],
            ["Race, n (%)", "", "", "", "", ""],
            ["", "White (reference)", _np(30, 62), _np(21, 36), _np(9, 26), ""],
            ["", "American Indian or Alaska Native", _np(1, 62), _np(0, 36), _np(1, 26), "0.300"],
            ["", "Asian", _np(1, 62), _np(0, 36), _np(1, 26), "0.300"],
            ["", "Black or African American", _np(30, 62), _np(15, 36), _np(15, 26), "0.200"]]
    t, _ = suppress_small_cells(pd.DataFrame(rows, columns=COLS))
    assert t.at[6, "Overall"] != "—"                                             # the under-11 rule leaves Black
    assert sum("can be worked out" in p for p in audit_tables({T1: hide_whole_rows(t)})) == 2
    published = _published(rows)                                                  # protection hides more
    assert published.at[6, "Overall"] == "—" and not audit_tables({T1: published})


def test_unknown_may_be_larger_than_the_reference():
    # Unknown (40, shown) is larger than White (the reference, 30): read as at most the reference, the sums of a
    # correct site would not fit.
    t = _published([["N", "", "100", "59", "41", ""], ["Mortality, n (%)", "", _np(41, 100), "", "", ""],
                    ["Race, n (%)", "", "", "", "", ""],
                    ["", "White (reference)", _np(30, 100), _np(19, 59), _np(11, 41), ""],
                    ["", "Asian", _np(6, 100), _np(3, 59), _np(3, 41), "0.500"],
                    ["", "Black or African American", _np(24, 100), _np(12, 59), _np(12, 41), "0.400"],
                    ["", "Unknown", _np(40, 100), _np(25, 59), _np(15, 41), "0.300"]])
    assert t.at[_row(t, "Unknown"), "Overall"] != "—"
    assert not audit_tables({T1: t})
