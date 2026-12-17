"""A p value withheld next to a hidden cell reads "—", like every hidden cell (one mark rule).

Review of the real run (2026-12-13): 08a / 08d left a p EMPTY when a count of its row was 1-10, but showed "—" when
protection hid a cell later. A reader could then tell which hidden cells are the small ones. Now both read "—";
an empty p means only that the test does not apply (e.g. no patient in a group). The audit (Grid.link_leaks) flags
an empty cell that goes with a hidden one, naming only the empty cell. Invented numbers throughout.
"""
import numpy as np
import pandas as pd

from utils.characteristics import DISPOSITION_GROUPS, characteristics_table, poa_table
from utils.disclosure_specs import audit_tables, protect_tables

A = "08a_characteristics_by_outcome_and_disposition"
D = "08d_characteristics_by_arrest_poa"
P_SURV, P_DISP = "P, died vs survived", "P, across the four groups"
P_POA = "P, present vs not present on admission"
SPEC = [("female", "Female sex, n (%)", "bin", 0),
        ("smoker", "Smoker, n (%)", "bin", 0),
        ("age", "Age (years)", "cont", 0),
        ("lactate", "Lactate, first (mmol/L)", "cont", 1),
        ("limit_72", "Limitation of care by 72 h, n (%)", "bin", 0)]


def _patients():
    """200 patients: Died 60, Home 100, Facility or other 25, Hospice 15. 4 women among the hospice patients;
    smokers 30 / 50 / 7 / 4 (two small cells whose sum, 11, is shown: no cell is hidden for protection, so the p
    is blanked only for the small counts); an age for only 5 hospice patients; no lactate for any hospice patient;
    no code status table (all empty)."""
    group = np.array(["Died"] * 60 + ["Home"] * 100 + ["Facility or other"] * 25 + ["Hospice"] * 15, dtype=object)
    female = np.array([1.0] * 30 + [0.0] * 30 + [1.0] * 50 + [0.0] * 50 + [1.0] * 20 + [0.0] * 5
                      + [1.0] * 4 + [0.0] * 11)
    smoker = np.array([1.0] * 30 + [0.0] * 30 + [1.0] * 50 + [0.0] * 50 + [1.0] * 7 + [0.0] * 18
                      + [1.0] * 4 + [0.0] * 11)
    age = np.arange(200, dtype=float) % 50 + 30
    age[185:195] = np.nan                       # hospice: 5 of 15 with an age
    lactate = np.arange(200, dtype=float) % 9 + 1.5
    lactate[185:] = np.nan                      # hospice: none
    return pd.DataFrame({"died": group == "Died", "group": group, "female": female, "smoker": smoker, "age": age,
                         "lactate": lactate, "limit_72": np.nan},
                        index=pd.Index([f"E{i}" for i in range(200)], name="encounter_id"))


def _rows(t):
    return t.set_index("Variable")


def test_a_p_next_to_a_count_of_1_to_10_reads_like_every_hidden_cell():
    t = _rows(characteristics_table(_patients(), SPEC))
    assert t.loc["Female sex, n (%)", "Hospice"] == "—"
    assert t.loc["Female sex, n (%)", P_DISP] == "—"                 # was "" (empty) before 2026-12-13
    assert t.loc["Female sex, n (%)", P_SURV] not in ("", "—")      # Died and Survived are shown
    # continuous: 5 hospice patients with an age -> no median, no rank test, and the p reads "—" too
    assert t.loc["Age (years)", "Hospice"] == "—" and t.loc["Age (years)", P_DISP] == "—"
    assert t.loc["Age (years)", P_SURV] not in ("", "—")
    # no hospice patient with a lactate: nothing hidden, the test does not apply -> empty
    assert t.loc["Lactate, first (mmol/L)", "Hospice"] == "" and t.loc["Lactate, first (mmol/L)", P_DISP] == ""
    # a row with no source at the site stays empty, p included
    assert (t.loc["Limitation of care by 72 h, n (%)"] == "").all()


def test_after_protection_every_p_next_to_a_hidden_cell_reads_the_hidden_mark():
    out = protect_tables({A: characteristics_table(_patients(), SPEC)})[A]
    smoker = out[out["Variable"] == "Smoker, n (%)"].iloc[0]
    assert smoker["Home"] not in ("", "—") and smoker["Facility or other"] == smoker["Hospice"] == "—"
    assert smoker[P_DISP] == "—"          # no cell hidden for protection in this row: was left empty before
    n = out.iloc[0]
    for _, r in out[out["Variable"].str.endswith("n (%)")].iterrows():
        if (r[["Overall", *DISPOSITION_GROUPS]] == "").all():
            continue                                                  # empty row (no source)
        if "—" in [r[g] for g in DISPOSITION_GROUPS] + [n[g] for g in DISPOSITION_GROUPS]:
            assert r[P_DISP] == "—"
        if "—" in [r[g] for g in ("Died", "Survived")] + [n[g] for g in ("Died", "Survived")]:
            assert r[P_SURV] == "—"
    assert not audit_tables({A: out})


def test_the_audit_flags_an_empty_p_next_to_a_hidden_count_without_naming_the_hidden_cell():
    out = protect_tables({A: characteristics_table(_patients(), SPEC)})[A]
    i = out.index[out["Variable"] == "Female sex, n (%)"][0]
    assert out.at[i, P_DISP] == "—"
    old = out.copy()
    old.at[i, P_DISP] = ""                                           # as an older kit wrote it
    problems = audit_tables({A: old})
    hits = [p for p in problems if "empty, but it goes with a hidden cell" in p]
    assert len(hits) == 1 and P_DISP in hits[0]
    assert "Hospice" not in hits[0] and "Facility or other" not in hits[0]   # never says which hidden cell


def test_08d_p_reads_the_hidden_mark_and_ignores_the_flag_missing_column():
    # 150 present, 50 not present, 20 with no usable flag; a vasopressor before ICU admission for 90 / 30 / 4:
    # the 4 are hidden, but the p compares present vs not present only, so it stays shown and the audit is clean.
    n = 220
    poa = np.array(["yes"] * 150 + ["no"] * 50 + [None] * 20, dtype=object)
    vaso = np.zeros(n)
    vaso[:90] = 1
    vaso[150:180] = 1
    vaso[200:204] = 1
    died = np.zeros(n, bool)
    died[:40] = True
    died[150:170] = True
    died[200:204] = True                                             # 4 deaths without a usable flag: hidden
    d = pd.DataFrame({"arrest_poa": poa, "died": died, "vaso_before_icu": vaso,
                      "hours_arrival_to_icu": np.arange(n, dtype=float) % 12},
                     index=pd.Index([f"E{i}" for i in range(n)], name="encounter_id"))
    spec = [(None, "Time zero and ICU admission", "section", 0),
            ("hours_arrival_to_icu", "Hours from ED arrival to ICU admission", "cont", 1),
            ("vaso_before_icu", "Vasopressor running before ICU admission, n (%)", "bin", 0)]
    t = poa_table(d, spec)
    missing_col = t.columns[3]
    r = _rows(t)
    assert r.loc["Vasopressor running before ICU admission, n (%)", missing_col] == "—"
    assert r.loc["Vasopressor running before ICU admission, n (%)", P_POA] not in ("", "—")
    out = protect_tables({D: t})[D]
    assert not audit_tables({D: out})
    # a small count in a compared column: the p reads "—"
    d2 = d.copy()
    d2.loc[d2.index[150:180], "vaso_before_icu"] = 0
    d2.loc[d2.index[150:156], "vaso_before_icu"] = 1                 # 6 of 50 not present
    r2 = _rows(poa_table(d2, spec))
    assert r2.loc["Vasopressor running before ICU admission, n (%)", P_POA] == "—"


# ---- a median hidden for protection (buddy test 2026-12-13) --------------------------------------------------------

B = "08b_missingness"
PUB = {"N": 132, "N_died": 40, "disp_home": 40, "disp_other": 40, "disp_hospice": 12}   # e.g. the hospice N of 06c


def _hospice_lactate():
    """132 patients: Died 40, Home 40, Facility or other 40, Hospice 12. One hospice patient has no lactate, so 08b's
    missing count is 1, and a shown hospice median (11 or more with a value) would give it back: protection hides
    the median. 11 values: the under-11 rule does not hide it, so the rank test runs."""
    rng = np.random.default_rng(7)
    groups = ["Died"] * 40 + ["Home"] * 40 + ["Facility or other"] * 40 + ["Hospice"] * 12
    d = pd.DataFrame({"group": groups}, index=pd.Index([f"E{i}" for i in range(len(groups))], name="encounter_id"))
    d["died"] = d["group"].eq("Died")
    d["age_at_admission"] = rng.normal(60, 10, len(d)).round()
    d["lab_lactate_first"] = rng.lognormal(1, 0.5, len(d)).round(1)
    d.loc[d.index[-1], "lab_lactate_first"] = np.nan
    d["lab_lactate_max"] = d["lab_lactate_first"] * 1.2      # missing exactly when the first lactate is
    return d


def _protected_hospice_lactate():
    """08a / 08b protected, with the day-1 lab section of 08a's spec (the first and the highest lactate)."""
    from utils.characteristics import missingness_table, row_spec
    full = row_spec(65, 1)
    k = next(n for n, s in enumerate(full) if s[2] == "section" and s[1].startswith("Laboratory values, first"))
    spec = [full[k]] + [s for s in full[k + 1:] if s[0] in ("lab_lactate_first", "lab_lactate_max")][:2]
    d = _hospice_lactate()
    return protect_tables({A: characteristics_table(d, spec), B: missingness_table(d, spec)}, public=PUB)


def test_a_median_hidden_for_protection_takes_its_p_value_with_it():
    out = _protected_hospice_lactate()
    a = out[A]
    i = a.index[a["Variable"] == "Lactate (mmol/L)"][0]
    assert a.at[i, "Hospice"] == "—"
    assert a.at[i, P_DISP] == "—"                  # was a number: "every group >= 11 with a value" -> 08b's hidden 1
    for _, r in a.iterrows():                       # every row: a hidden compared median goes with a hidden p
        if r["Variable"] == "N" or r["Variable"].endswith("n (%)"):
            continue
        if "—" in [r[g] for g in DISPOSITION_GROUPS]:
            assert r[P_DISP] == "—", r["Variable"]
        if "—" in (r["Died"], r["Survived"]):
            assert r[P_SURV] == "—", r["Variable"]
    assert not audit_tables(out, public=PUB)


def test_the_audit_flags_a_p_shown_or_empty_next_to_a_hidden_median():
    out = _protected_hospice_lactate()
    i = out[A].index[out[A]["Variable"] == "Lactate (mmol/L)"][0]
    for old, what in (("0.032", "shown next to the hidden"), ("", "empty, but it goes with a hidden cell")):
        t = {k: v.copy() for k, v in out.items()}
        t[A].at[i, P_DISP] = old                    # as the kit wrote it before 2026-12-13
        assert any(what in p for p in audit_tables(t, public=PUB)), old


def test_the_audit_fails_when_the_shown_numbers_do_not_fit_together():   # buddy test 2026-12-13
    # A hand-edited 08b: 11 of the 12 hospice patients "without a lactate", next to a shown hospice median (which
    # needs 11 or more with a value). The engine's ranges cannot run on numbers that contradict each other: the
    # audit used to pass in silence; now it says so.
    from utils.characteristics import missingness_table, row_spec
    full = row_spec(65, 1)
    k = next(n for n, s in enumerate(full) if s[2] == "section" and s[1].startswith("Laboratory values, first"))
    spec = [full[k]] + [s for s in full[k + 1:] if s[0] in ("lab_lactate_first", "lab_lactate_max")][:2]
    d = _hospice_lactate()
    d.loc[d.index[-1], ["lab_lactate_first", "lab_lactate_max"]] = 2.0     # all 12 with a value: median shown
    a, b = characteristics_table(d, spec), missingness_table(d, spec)
    assert not audit_tables({A: a, B: b}, public=PUB)
    b = b.copy()
    b.loc[b["Value"].str.startswith("Lactate"), "Hospice"] = "11 (91.7%)"
    assert any("do not fit the audit's sums" in p for p in audit_tables({A: a, B: b}, public=PUB))
