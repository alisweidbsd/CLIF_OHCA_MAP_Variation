"""Arrest-code present-on-admission rule (config arrest_poa_rule) and the 08d comparison by the flag (user request
2026-12-12; default "present_on_admission" since the study decision of 2026-12-12). Invented data only."""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import T0, hours

from utils import pooling
from utils.characteristics import POA_GROUPS, characteristics_table, missingness_table, poa_table
from utils.cohort import arrest_ids_by_rule, build_cohort, poa_note
from utils.config import PROJECT_ROOT, load_config
from utils.disclosure_specs import audit_tables, protect_tables

YES, NO, MISSING = POA_GROUPS["yes"], POA_GROUPS["no"], POA_GROUPS["missing"]


# ---- the setting -------------------------------------------------------------------------------

def test_the_default_needs_the_code_present_on_admission_and_bad_values_stop(make_cfg):
    # make_cfg writes a config file without the key: a site config from before 2026-12-12 gets the new default too
    assert make_cfg().arrest_poa_rule == "present_on_admission"    # study decision 2026-12-12
    assert make_cfg().public_settings()["arrest_poa_rule"] == "present_on_admission"   # written to the manifest
    assert make_cfg(arrest_poa_rule="any").public_settings()["arrest_poa_rule"] == "any"   # sensitivity analysis
    with pytest.raises(ValueError, match="arrest_poa_rule"):
        make_cfg(arrest_poa_rule="poa")


def test_the_template_holds_the_default_rule(tmp_path):
    raw = json.loads((PROJECT_ROOT / "config" / "config_template.json").read_text(encoding="utf-8"))
    assert raw["arrest_poa_rule"] == "present_on_admission" and "present on admission" in raw["_arrest_poa_rule"]
    raw = {k: v for k, v in raw.items() if not k.startswith("_")} | {"data_directory": str(tmp_path), "site_name": "TPL"}
    (tmp_path / "c.json").write_text(json.dumps(raw))
    assert load_config(tmp_path / "c.json").arrest_poa_rule == "present_on_admission"


def test_the_rule_picks_the_step_2_encounters():
    poa = pd.Series({"E1": "yes", "E2": "no", "E3": "missing"})
    assert arrest_ids_by_rule({"E1", "E2", "E3"}, poa, "any") == {"E1", "E2", "E3"}
    assert arrest_ids_by_rule({"E1", "E2", "E3"}, poa, "present_on_admission") == {"E1"}   # missing does not count
    with pytest.raises(ValueError):
        arrest_ids_by_rule({"E1"}, poa, "other")


def test_the_funnel_names_the_rule():
    enc = pd.DataFrame({"encounter_id": ["E1"], "patient_id": ["P1"], "admission_dttm": [T0],
                        "discharge_dttm": [hours(100)], "age_at_admission": [60], "discharge_category": ["Home"]})
    pat = pd.DataFrame({"patient_id": ["P1"], "sex_category": ["Female"]})
    adt = pd.DataFrame({"encounter_id": ["E1", "E1"], "hospitalization_id": ["H1", "H1"],
                        "location_category": ["ed", "icu"], "in_dttm": [T0, hours(3)]})
    _, any_f = build_cohort(enc, pat, adt, {"E1"}, max_ed_to_icu_h=24)
    _, poa_f = build_cohort(enc, pat, adt, {"E1"}, max_ed_to_icu_h=24, arrest_poa_rule="present_on_admission")
    assert "Likely OHCA (cardiac-arrest code + ED visit)" in set(any_f["Step"])
    assert "Likely OHCA (cardiac-arrest code present on admission + ED visit)" in set(poa_f["Step"])
    assert poa_f["Encounters"].tolist() == any_f["Encounters"].tolist()


def _six_encounters():
    """E1-E6, adults with an ICU stay 3 h after ED arrival; E4 has no ED row (invented)."""
    ids = [f"E{i}" for i in range(1, 7)]
    enc = pd.DataFrame({"encounter_id": ids, "patient_id": [f"P{i}" for i in range(1, 7)], "admission_dttm": [T0] * 6,
                        "discharge_dttm": [hours(100)] * 6, "age_at_admission": [60] * 6,
                        "discharge_category": ["Home"] * 6})
    pat = pd.DataFrame({"patient_id": [f"P{i}" for i in range(1, 7)], "sex_category": ["Female"] * 6})
    ed = [i for i in ids if i != "E4"]
    adt = pd.DataFrame({"encounter_id": ed + ids, "hospitalization_id": [f"H{i[1:]}" for i in ed + ids],
                        "location_category": ["ed"] * len(ed) + ["icu"] * 6,
                        "in_dttm": [T0] * len(ed) + [hours(3)] * 6})
    return enc, pat, adt, set(ed)


def test_01b_splits_step_2_by_reason():   # 2026-12-12
    enc, pat, adt, ed = _six_encounters()
    arrest = {"E1", "E2", "E3", "E4", "E5"}                                   # E6: no arrest code
    poa = pd.Series({"E1": "yes", "E2": "no", "E3": "missing", "E4": "yes", "E5": "yes"})
    for rule, kept in (("present_on_admission", {"E1", "E5"}), ("any", {"E1", "E2", "E3", "E5"})):
        ohca = arrest_ids_by_rule(arrest, poa, rule) & ed
        cohort, f = build_cohort(enc, pat, adt, ohca, max_ed_to_icu_h=24, arrest_poa_rule=rule, arrest_ids=arrest, poa=poa)
        rows = dict(zip(f["Step"].str.strip(), f["Encounters"]))
        assert rows["excluded: no cardiac-arrest code"] == 1 and rows["excluded: no ED visit"] == 1   # E6; E4
        assert set(cohort["encounter_id"]) == kept
        if rule == "present_on_admission":
            assert rows["excluded: arrest code flagged not present on admission"] == 1             # E2
            assert rows["excluded: arrest code with no usable present-on-admission flag (empty or unknown)"] == 1
            assert rows["Likely OHCA (cardiac-arrest code present on admission + ED visit)"] == 2
        else:
            assert not any("present on admission" in k for k in rows) and rows["Likely OHCA (cardiac-arrest code + ED visit)"] == 4


def test_an_unusable_present_on_admission_flag_gets_a_note():   # 2026-12-12; shares only
    ids = [f"E{i}" for i in range(20)]
    assert "none of the encounters" in poa_note(ids, pd.Series("missing", index=ids), ids, "present_on_admission")
    some = pd.Series(["missing"] * 3 + ["yes"] * 17, index=ids)                # 15% without a usable flag
    assert "more than 10%" in poa_note(ids, some, ids, "present_on_admission")
    few = pd.Series(["missing"] * 2 + ["yes"] * 18, index=ids)                 # 10%
    assert poa_note(ids, few, ids, "present_on_admission") is None
    assert poa_note(ids, pd.Series("missing", index=ids), ids, "any") is None    # the flag does not select then
    assert poa_note(ids, some, [], "present_on_admission") is None              # no arrest code with an ED visit
    assert "3" not in poa_note(ids, some, ids, "present_on_admission").replace("2026", "")   # no counts


def test_step_2_no_ed_visit_and_01f_are_protected_together():   # invented numbers
    funnel = pd.DataFrame({"Step": ["All encounters (linked hospitalizations count once)", "  excluded: no cardiac-arrest code",
                                    "  excluded: arrest code flagged not present on admission",
                                    "  excluded: arrest code with no usable present-on-admission flag (empty or unknown)",
                                    "  excluded: no ED visit",
                                    "Likely OHCA (cardiac-arrest code present on admission + ED visit)",
                                    "  excluded: age under 18 or missing", "Adults (age 18 or older)", "  excluded: no ICU stay",
                                    "At least one ICU stay", "  excluded: sex missing", "FINAL analytic cohort"],
                           "Encounters": ["10,000", "9,000", "200", "100", "45", "655", "0", "655", "155", "500", "0", "500"]})
    f01 = pd.DataFrame({"Admission type": ["ed", "osh", "direct", "Total"],
                        "Arrest code + ICU stay, no ED row (adults; left out at 01b step 2)": ["12", "15", "11", "38"]})
    t = {"01b_cohort_funnel": funnel, "01f_admission_type": f01}
    assert audit_tables(t)          # 45 with no ED visit - 38 adults with an ICU stay = 7 children or no ICU stay
    out = protect_tables(t)
    assert not audit_tables(out)
    assert out["01b_cohort_funnel"].iloc[-1]["Encounters"] == "500"


# ---- 08d ---------------------------------------------------------------------------------------

SPEC = [(None, "Time zero and ICU admission", "section", 0),
        ("hours_arrival_to_icu", "Hours from ED arrival to ICU admission", "cont", 1),
        ("vaso_before_icu", "Vasopressor running before ICU admission, n (%)", "bin", 0),
        (None, "Severity on arrival (day 1: 1 h before to 24 h after ED arrival)", "section", 0),
        ("gcs_total_first", "GCS total, first", "cont", 0),
        ("sofa_total_d1", "SOFA, day 1", "cont", 0)]          # not an arrival row of 08d


def _patients():
    """200 patients: 150 flagged present on admission, 50 not. 60 died (57 + 3); 120 had a vasopressor before ICU
    admission (115 + 5); only 8 of the 50 have a first GCS."""
    n = 200
    poa = np.array(["yes"] * 150 + ["no"] * 50, dtype=object)
    died = np.zeros(n, bool)
    died[:57] = True
    died[150:153] = True
    vaso = np.zeros(n)
    vaso[:115] = 1
    vaso[150:155] = 1
    gcs = np.where(poa == "yes", 3.0, np.nan)
    gcs[150:158] = 9.0
    group = np.where(died, "Died", np.where(np.arange(n) % 3 == 0, "Facility or other", "Home"))
    return pd.DataFrame({"arrest_poa": poa, "died": died, "group": group, "vaso_before_icu": vaso,
                         "hours_arrival_to_icu": np.where(poa == "yes", 4.0, 14.0), "gcs_total_first": gcs,
                         # the CNS component comes from the same GCS readings: missing exactly when the GCS is (as
                         # in a real run; the audit uses it and fails when the tables do not fit together)
                         "sofa_cns_d1": np.where(np.isnan(gcs), np.nan, 4.0),
                         "sofa_total_d1": 8.0}, index=pd.Index([f"E{i}" for i in range(n)], name="encounter_id"))


def test_08d_compares_the_arrival_rows_by_the_flag():
    t = poa_table(_patients(), SPEC).set_index("Variable")
    assert list(t.columns) == [YES, NO, "P, present vs not present on admission"]   # no patient without a flag
    assert t.loc["N", YES] == "150" and t.loc["N", NO] == "50"
    assert t.loc["Hours from ED arrival to ICU admission", YES].startswith("4.0") and t.loc["GCS total, first", NO] == "—"
    assert t.loc["In-hospital death, n (%)", YES].startswith("57")
    assert t.loc["In-hospital death, n (%)", NO] == "—" and t.loc["In-hospital death, n (%)", "P, present vs not present on admission"] == "—"
    assert t.loc["Hours from ED arrival to ICU admission", "P, present vs not present on admission"] == "<0.001"
    # 8 patients not present on admission have a GCS: no median and no rank test from fewer than 11 (2026-12-12);
    # the withheld p reads "—" like every hidden cell (2026-12-13)
    assert t.loc["GCS total, first", "P, present vs not present on admission"] == "—"
    assert "SOFA, day 1" not in t.index and "Outcome" in t.index    # arrival rows only, then the outcome
    d = _patients()
    d.loc[d.index[:20], "arrest_poa"] = None                    # e.g. the synthetic stand-in: no arrest code
    assert MISSING in poa_table(d, SPEC).columns


def test_08d_cannot_give_back_a_small_count_with_08a():
    # 5 'not present' patients with a vasopressor before ICU admission, and 3 deaths: hidden in 08d, but 08a's Overall
    # (120) and Died (60) minus the 'present' column would give them back until protection hides more.
    d = _patients()
    t = {"08a_characteristics_by_outcome_and_disposition": characteristics_table(d, SPEC),
         "08b_missingness": missingness_table(d, SPEC),
         "08d_characteristics_by_arrest_poa": poa_table(d, SPEC)}
    assert audit_tables(t)
    out = protect_tables(t)
    assert not audit_tables(out)
    a = out["08a_characteristics_by_outcome_and_disposition"].set_index("Variable")
    p = out["08d_characteristics_by_arrest_poa"].set_index("Variable")
    vaso = "Vasopressor running before ICU admission, n (%)"
    assert "—" in (a.loc[vaso, "Overall"], p.loc[vaso, YES])
    assert "—" in (a.loc["N", "Died"], p.loc["In-hospital death, n (%)", YES])


def test_08d_under_the_default_rule_has_an_empty_not_present_column():
    # with "present_on_admission" every kept patient's arrest code is flagged present: the table still runs,
    # "not present" is 0, no P value, and the audit with 08a / 08b stays clean once protected
    d = _patients()
    d["arrest_poa"] = "yes"
    t = poa_table(d, SPEC).set_index("Variable")
    assert list(t.columns) == [YES, NO, "P, present vs not present on admission"]
    assert t.loc["N", YES] == "200" and t.loc["N", NO] == "0"
    assert (t["P, present vs not present on admission"] == "").all()
    assert t.loc["Hours from ED arrival to ICU admission", NO] == ""    # no patient: blank (not "—" = hidden)
    tables = {"08a_characteristics_by_outcome_and_disposition": characteristics_table(d, SPEC),
              "08b_missingness": missingness_table(d, SPEC),
              "08d_characteristics_by_arrest_poa": poa_table(d, SPEC)}
    assert not audit_tables(protect_tables(tables))


# ---- pooling -------------------------------------------------------------------------------------

def test_sites_with_different_arrest_rules_are_not_pooled():
    def t01a(definition):
        return pd.DataFrame({"Item": ["Arrest code present on admission"], "Definition": [definition]})

    sites = {"SITEA": {"01a": t01a("not required (any cardiac-arrest code; arrest_poa_rule 'any')")},
             "SITEB": {"01a": t01a("required: an arrest code flagged present on admission ...")},
             "SITEC": {}}                                       # a kit before 2026-12-12: any arrest code
    inv = pooling.inventory(sites, ["01a"])
    assert inv.set_index("Site")["Arrest codes (01a)"].to_dict() == {
        "SITEA": "any arrest code", "SITEB": "present on admission", "SITEC": "any arrest code"}
    with pytest.raises(ValueError, match="arrest-code|arrest code"):
        pooling.check_same_arrest_rule(inv)
    pooling.check_same_arrest_rule(inv[inv["Site"] != "SITEB"])   # one rule: fine
