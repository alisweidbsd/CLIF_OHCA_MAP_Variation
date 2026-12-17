"""01e / 01f audit of cohort step 4b (user request 2026-12-12): why encounters with an ICU stay leave at step 4b,
and admission types (transfers); 01g follow-up (present-on-admission flag, path through the hospital, an unlinked
ED visit). Invented data only."""

import pandas as pd
from conftest import T0, hours

from utils.cohort import (
    admission_type_table,
    admission_types,
    arrest_poa,
    build_cohort,
    followup_groups,
    followup_table,
    icu_path,
    icu_timing,
    icu_timing_table,
    icu_within,
)
from utils.disclosure_specs import audit_tables, protect_tables
from utils.outputs import fmt_count


def _adt(rows, with_extra=True):
    out = []
    for enc, hosp, loc, t_in, t_out, site in rows:
        r = {"encounter_id": enc, "hospitalization_id": hosp, "location_category": loc,
             "in_dttm": hours(t_in) if t_in is not None else pd.NaT}
        if with_extra:
            r.update({"out_dttm": hours(t_out) if t_out is not None else pd.NaT, "hospital_id": site})
        out.append(r)
    return pd.DataFrame(out)


ROWS = [("E1", "H1", "ed", 0, 2, "A"), ("E1", "H1", "icu", 3, 50, "A"),                 # kept
        ("E2", "H2", "ed", 0, 1, "A"), ("E2", "H2", "icu", -0.5, 5, "B"),               # 30 min before, overlapping
        ("E3", "H3b", "ed", 0, 1, "A"), ("E3", "H3a", "icu", -30, -20, "A"),            # an earlier ICU stay ...
        ("E3", "H3b", "icu", 2, 40, "A"),                                               # ... and ICU again after ED
        ("E4", "H4", "ed", 0, 3, "A"), ("E4", "H4", "icu", 30, 60, "A"),                # 30 h after
        ("E5", "H5", "ed", 0, 3, "A"), ("E5", "H5", "icu", 200, 260, "A"),              # more than 7 days after
        ("E6", "H6", "ed", None, None, "A"), ("E6", "H6", "icu", 1, 9, "A")]            # no ED time
IDS = ["E1", "E2", "E3", "E4", "E5", "E6"]


def _arrival(adt):
    ed = adt[(adt["location_category"] == "ed") & adt["in_dttm"].notna()]
    return ed.groupby("encounter_id")["in_dttm"].min().reindex(IDS)


def test_icu_timing_groups_match_step_4b_and_say_why():
    adt = _adt(ROWS)
    t = icu_timing(adt, IDS, _arrival(adt), 24).set_index("encounter_id")
    assert t["group"].tolist() == ["kept", "before", "before", "after", "after", "missing"]
    kept = icu_within(adt, pd.Series(IDS), 24, _arrival(adt))
    assert kept.tolist() == (t["group"] == "kept").tolist()          # the same test as cohort step 4b
    assert t.loc["E2", "open_at_arrival"] is True and t.loc["E3", "open_at_arrival"] is False
    assert t.loc["E3", "icu_again"] and not t.loc["E2", "icu_again"]
    assert t.loc["E2", "other_hospital"] is True and t.loc["E3", "other_hospital"] is False
    assert t.loc["E3", "other_hospitalization"] and not t.loc["E2", "other_hospitalization"]
    tab = dict(zip(icu_timing_table(t.reset_index(), 24)["Group"].str.strip(),
                   icu_timing_table(t.reset_index(), 24)["Encounters"]))
    assert tab["At least one ICU stay (01b step 4)"] == 6
    assert tab["First ICU admission before ED arrival"] == 2
    assert tab["… by less than 1 h"] == 1 and tab["… by 24 h or more"] == 1
    assert tab["of these: an ICU stay still open at ED arrival (ADT rows overlap)"] == 1
    assert tab["of these: another ICU admission 0 to 24 h after ED arrival"] == 1
    assert tab["… more than 24 to 48 h after"] == 1 and tab["… more than 168 h after"] == 1
    assert tab["ED arrival or ICU admission time missing"] == 1


def test_icu_timing_without_out_dttm_or_hospital_id_leaves_those_rows_out():
    adt = _adt(ROWS, with_extra=False)
    t = icu_timing(adt, IDS, _arrival(adt), 24)
    tab = icu_timing_table(t, 24)
    assert not tab["Group"].str.contains("still open|different hospitals \\(").any()
    assert "adt out_dttm" in tab.attrs["note"] and "adt hospital_id" in tab.attrs["note"]


def test_build_cohort_records_the_encounters_at_the_icu_step():
    enc = pd.DataFrame({"encounter_id": IDS, "patient_id": [f"P{i}" for i in range(6)], "admission_dttm": [T0] * 6,
                        "discharge_dttm": [hours(300)] * 6, "age_at_admission": [60] * 6,
                        "discharge_category": ["Home"] * 6})
    pat = pd.DataFrame({"patient_id": [f"P{i}" for i in range(6)], "sex_category": "Female"})
    adt = _adt(ROWS)
    _, funnel = build_cohort(enc, pat, adt, set(IDS), max_ed_to_icu_h=24, arrival=_arrival(adt))
    assert sorted(funnel.attrs["icu_step_ids"]) == IDS


def test_admission_type_of_the_first_hospitalization_by_column():
    hosp = pd.DataFrame({"hospitalization_id": ["H1", "H2", "H3a", "H3b", "H4"],
                         "admission_dttm": [T0, T0, hours(-40), hours(0), T0],
                         "admission_type_category": [" ED", "osh", "Direct", "ed", "transfer"]})
    emap = pd.DataFrame({"hospitalization_id": ["H1", "H2", "H3a", "H3b", "H4"],
                         "encounter_id": ["E1", "E2", "E3", "E3", "E4"]})
    types = admission_types(hosp, emap)
    assert types.to_dict() == {"E1": "ed", "E2": "osh", "E3": "direct", "E4": "transfer"}
    t = admission_type_table(types, {"No ED row": ["E2"], "Kept": ["E1", "E3"], "Left out": ["E4", "E9"]})
    t = t.set_index("Admission type")
    assert t.loc["osh", "No ED row"] == 1 and t.loc["ed", "Kept"] == 1 and t.loc["direct", "Kept"] == 1
    assert t.loc["another value", "Left out"] == 1 and t.loc["missing", "Left out"] == 1   # E9: no hospitalization
    assert t.loc["Total"].tolist() == [1, 2, 2]
    assert admission_types(hosp.drop(columns="admission_type_category"), emap).isna().all()


def _funnel_01b(icu_any, kept, first_excl=20):
    rows = [("All encounters (linked hospitalizations count once)", 1000),
            ("  excluded: no cardiac-arrest code or no ED visit", 1000 - 500), ("Likely OHCA (cardiac-arrest code + ED visit)", 500),
            ("  excluded: age under 18 or missing", 0), ("Adults (age 18 or older)", 500),
            ("  excluded: no ICU stay", 500 - icu_any), ("At least one ICU stay", icu_any),
            ("  excluded: first ICU admission before the ED arrival time, more than 24 h after it, or a time missing",
             icu_any - kept), ("ICU admission within 24 h of ED arrival", kept),
            ("  excluded: not the patient's first qualifying encounter", first_excl),
            ("First qualifying encounter per patient", kept - first_excl),
            ("  excluded: sex missing", 0), ("  excluded: outcome unknown (discharge category missing, 'Missing' or "
                                              "'Still Admitted')", 0),
            ("FINAL analytic cohort", kept - first_excl)]
    return pd.DataFrame({"Step": [r[0] for r in rows], "Encounters": [fmt_count(r[1]) for r in rows]})


def _timing(before_hours, after_hours, kept, missing, open_n=0, again_n=0):
    rows = ([{"group": "kept", "hours": 3.0}] * kept + [{"group": "before", "hours": -h} for h in before_hours]
            + [{"group": "after", "hours": h} for h in after_hours] + [{"group": "missing", "hours": float("nan")}] * missing)
    t = pd.DataFrame(rows)
    t["encounter_id"] = [f"E{i}" for i in range(len(t))]
    b = t["group"] == "before"
    t["open_at_arrival"] = False
    t.loc[t.index[b][:open_n], "open_at_arrival"] = True
    t["icu_again"] = False
    t.loc[t.index[b][:again_n], "icu_again"] = True
    t["other_hospital"] = pd.NA                          # the site has no hospital_id
    t["other_hospitalization"] = False
    return t


def _fmt(raw):                                   # as notebook 01: the count columns only
    out = raw.copy()
    for c in out.columns:
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].map(fmt_count)
    return out


def test_01e_and_01f_cannot_give_back_a_small_group_with_01b():
    # 5 ICU admissions under 1 h before ED arrival, 10 with a time missing, 4 overlapping: all hidden, and the
    # rest of 01e, 01f and 01b would give them back by subtraction until protection hides more.
    t = _timing(before_hours=[0.5] * 5 + [3] * 30 + [10] * 15 + [30] * 10, after_hours=[30] * 20 + [60] * 10,
                kept=300, missing=10, open_n=4, again_n=12)
    types = pd.Series({e: ("osh" if i % 25 == 0 else "ed") for i, e in enumerate(t["encounter_id"])})
    tables = {"01b_cohort_funnel": _funnel_01b(400, 300),
              "01e_icu_timing": _fmt(icu_timing_table(t, 24)),
              "01f_admission_type": _fmt(admission_type_table(types, {
                  "Arrest code + ICU stay, no ED row (adults; left out at 01b step 2)": [f"N{i}" for i in range(40)],
                  "Kept at 01b step 4b (first ICU admission 0 to 24 h after ED arrival)": t.loc[t["group"] == "kept", "encounter_id"],
                  "Left out at 01b step 4b": t.loc[t["group"] != "kept", "encounter_id"]}))}
    assert audit_tables(tables)
    out = protect_tables(tables)
    assert not audit_tables(out)
    e = out["01e_icu_timing"].set_index(out["01e_icu_timing"]["Group"].str.strip())["Encounters"]
    assert e["… by less than 1 h"] == "—" and e["ED arrival or ICU admission time missing"] == "—"
    assert e["At least one ICU stay (01b step 4)"] == "400"       # the funnel's own counts stay shown


# ---------------------------------------------------------------------------------------------- 01g follow-up

def test_arrest_poa_takes_the_best_flag_of_the_arrest_codes_only():
    dx = pd.DataFrame({"encounter_id": ["E1", "E1", "E2", "E2", "E3", "E4"],
                       "diagnosis_code": ["I46.9", "I49.01", "I469", "I10", "i46.2", "4275"],
                       "diagnosis_code_format": ["ICD10CM", "ICD10CM", "ICD10CM", "ICD10CM", "ICD10CM", "ICD9CM"],
                       "poa_present": [0, 1, 0, 1, None, 1]})
    assert arrest_poa(dx).to_dict() == {"E1": "yes", "E2": "no", "E3": "missing", "E4": "yes"}   # I10 is not an arrest
    dx["poa_present"] = ["N", "y", "N", "Y", "U", "1.0"]                                          # Y / N text too
    assert arrest_poa(dx).to_dict() == {"E1": "yes", "E2": "no", "E3": "missing", "E4": "yes"}


PATH_ROWS = [("E1", "ed", 0), ("E1", "procedural", 2), ("E1", "icu", 4),        # kept: via the cath lab
             ("E4", "ed", 0), ("E4", "ward", 3), ("E4", "icu", 30),             # 30 h: ward first
             ("E5", "ed", 0), ("E5", "ed", 20), ("E5", "icu", 30),              # 30 h: still in the ED (bed change)
             ("N1", "icu", 10), ("N0", "ed", 2),                                # no ED row; the patient's other
             ("N2", " Ward", 0), ("N2", "icu", 5),                              #   encounter N0 has one 8 h before
             ("N3", None, 0), ("N3", "icu", 3),                                 # a row without a location
             ("N4", "icu", 50), ("N5", "ed", 0)]                                # N5's ED row: 50 h before N4


def _path_adt():
    return pd.DataFrame([{"encounter_id": e, "location_category": loc, "in_dttm": hours(h)} for e, loc, h in PATH_ROWS])


def test_icu_path_first_place_after_the_ed_place_before_the_icu_and_an_unlinked_ed_visit():
    patient = pd.Series({"E1": "P1", "E4": "P4", "E5": "P5", "N0": "P9", "N1": "P9", "N2": "P2", "N3": "P3",
                         "N4": "P8", "N5": "P8"})
    p = icu_path(_path_adt(), ["E1", "E4", "E5", "N1", "N2", "N3", "N4"], patient).set_index("encounter_id")
    assert p["first_after_ed"].to_dict() == {"E1": "procedural", "E4": "ward", "E5": "icu", "N1": "icu",
                                             "N2": "ward", "N3": "another", "N4": "icu"}
    assert p.loc[["E1", "E4", "E5", "N2", "N3"], "before_icu"].tolist() == ["procedural", "ward", "ed", "ward", "another"]
    assert p.loc[["N1", "N4"], "before_icu"].isna().all()                  # the ICU row is the first ADT row
    assert p["other_ed"].to_dict() == {"E1": False, "E4": False, "E5": False, "N1": True, "N2": False, "N3": False,
                                       "N4": False}                       # N5's ED visit is more than 24 h before


def test_followup_columns_match_01e_and_01f_and_sections_add_up():
    adt = _adt(ROWS)
    t = icu_timing(adt, IDS, _arrival(adt), 24)
    types = pd.Series({"N1": "osh", "N2": "ed", "N3": None, "N4": "direct"})
    groups = followup_groups(t, {"N1", "N2", "N3", "N4"}, types, 24)
    assert [len(v) for v in groups.values()] == [1, 2, 1, 0, 0, 1, 1, 1, 2]
    e = icu_timing_table(t, 24)
    bins = [r.strip().removeprefix("… ") for r in e["Group"] if r.strip().startswith("… more than")]
    assert [k for k in groups if k.startswith("First ICU admission more")] == [
        f"First ICU admission {b} ED arrival" for b in bins]                # the 01g columns are the 01e rows
    path = pd.DataFrame({"encounter_id": [*IDS, "N1", "N2", "N3", "N4"], "first_after_ed": "icu", "before_icu": None,
                         "other_ed": False})
    tab = followup_table(path, pd.Series({"E1": "yes", "E2": "no"}), groups)
    assert list(tab.columns[:2]) == ["Section", "Value"] and list(tab.columns[2:]) == list(groups)
    top = tab.iloc[0, 2:]
    for s, part in tab.iloc[1:].groupby("Section", sort=False):
        assert (part.iloc[:, 2:].sum() == top).all(), s                   # each section adds up to its column
    assert "no arrest code (synthetic stand-in only)" in set(tab["Value"])  # E3-E6 and N1-N4 have no flag here
    assert "Arrest code present on admission (hospital_diagnosis poa_present)" not in set(
        followup_table(path, None, groups)["Section"])                    # no flags: the section is left out


def test_01g_cannot_give_back_a_small_count_with_01e_and_01f():
    # 01e: 5 ICU admissions 24-48 h after ED arrival (hidden), so protection hides another bin; that bin's 01g column
    # must go with it. 01g: 4 encounters 'no' in a column of 40, and 5 with another admission type (hidden in 01f).
    t = _timing(before_hours=[], after_hours=[30] * 5 + [60] * 20 + [100] * 40 + [200] * 30, kept=300, missing=0)
    no_ed = [f"N{i}" for i in range(60)]
    types = pd.Series({n: ("osh" if i < 40 else "ed" if i < 55 else "direct") for i, n in enumerate(no_ed)})
    ids = [*t["encounter_id"], *no_ed]
    path = pd.DataFrame({"encounter_id": ids,
                         "first_after_ed": ["ward" if i % 3 == 0 else "icu" for i in range(len(ids))],
                         "before_icu": ["ed" if i % 2 else "ward" for i in range(len(ids))],
                         "other_ed": [i % 4 == 0 for i in range(len(ids))]})
    poa = pd.Series({e: ("no" if 300 + 25 <= i < 300 + 29 else "yes") for i, e in enumerate(ids)})
    groups = followup_groups(t, no_ed, types, 24)
    tables = {"01b_cohort_funnel": _funnel_01b(395, 300),
              "01e_icu_timing": _fmt(icu_timing_table(t, 24)),
              "01f_admission_type": _fmt(admission_type_table(types, {
                  "Arrest code + ICU stay, no ED row (adults; left out at 01b step 2)": no_ed,
                  "Kept at 01b step 4b (first ICU admission 0 to 24 h after ED arrival)": t.loc[t["group"] == "kept", "encounter_id"],
                  "Left out at 01b step 4b": t.loc[t["group"] != "kept", "encounter_id"]})),
              "01g_audit_followup": _fmt(followup_table(path, poa, groups))}
    assert audit_tables(tables)
    out = protect_tables(tables)
    assert not audit_tables(out)
    e = out["01e_icu_timing"].set_index(out["01e_icu_timing"]["Group"].str.strip())["Encounters"]
    g = out["01g_audit_followup"]
    top = g.iloc[0]
    assert e["… more than 24 to 48 h after"] == "—"
    for b in ("more than 24 to 48 h after", "more than 48 to 72 h after", "more than 72 to 168 h after",
              "more than 168 h after"):
        assert (top[f"First ICU admission {b} ED arrival"] == "—") == (e[f"… {b}"] == "—"), b
    assert top["Kept at 01b step 4b (first ICU admission 0 to 24 h after ED arrival)"] == "300"
    assert top["Arrest code + ICU stay, no ED row (left out at 01b step 2): another admission type or missing"] == "—"
