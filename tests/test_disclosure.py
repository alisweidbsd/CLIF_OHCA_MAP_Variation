"""Small-cell protection: the one-mark engine, the table specs, cross-notebook links (invented numbers)."""

from functools import partial

import pandas as pd
import pytest

from utils import outputs
from utils.disclosure import Grid
from utils.disclosure_specs import audit_tables, protect_tables, table_units
from utils.outputs import small_cell_violations
from utils.tables import disposition_shared, hide_whole_rows, hourly_table, suppress_small_cells


def _funnel(age_excl="—", adults="393"):
    return pd.DataFrame({"Step": ["All hospitalizations", "  excluded: no cardiac-arrest code or no ED visit",
                                  "Likely OHCA (cardiac-arrest code + ED visit)", "  excluded: age under 18 or missing",
                                  "Adults (age 18 or older)", "  excluded: no ICU stay", "At least one ICU stay",
                                  "  excluded: age, sex or discharge category missing", "FINAL analytic cohort"],
                         "Encounters": ["1,000", "600", "400", age_excl, adults, "93", "300", "0", "300"]})


def test_a_hidden_funnel_step_cannot_be_worked_out():
    t = {"01b_cohort_funnel": _funnel()}
    assert audit_tables(t)                                     # 400 - 393 = 7
    out = protect_tables(t)
    assert not audit_tables(out)
    assert out["01b_cohort_funnel"].iloc[-1]["Encounters"] == "300"   # the cohort size is never hidden


def test_one_mark_for_every_hidden_cell():
    out = protect_tables({"01b_cohort_funnel": _funnel()})["01b_cohort_funnel"]
    assert set(out["Encounters"]) - set(_funnel()["Encounters"]) <= {"—"}


def _exclusions(total="—", valid="295"):
    return pd.DataFrame({"Reason": ["Final analytic cohort", "Missing time zero or discharge/death time",
                                    "Discharge/death before time zero", "Recorded stay over 365 days",
                                    "Total excluded", "Valid survival time (used in 05b, 05f and 07)"],
                         "Patients": ["300", "—", "0", "0", total, valid]})


def test_05a_is_protected_against_the_cohort_size_published_in_01b():   # open item B
    context = protect_tables({"01b_cohort_funnel": _funnel()})
    out = protect_tables({"05a_survival_exclusions": _exclusions()}, context=context)
    assert out["05a_survival_exclusions"].iloc[-1]["Patients"] == "—"       # 300 - 295 = 5 otherwise
    assert not audit_tables({**context, **out})
    assert context["01b_cohort_funnel"].equals(protect_tables({"01b_cohort_funnel": _funnel()})["01b_cohort_funnel"])


def _05b(n_valid, rows):
    """05b outcome status (invented): rows = {hour: (died, discharged alive, still in hospital)}; '—' = hidden."""
    from utils.survival import STATUS_ALL, STATUS_COLUMNS, STATUSES
    out = [[0, "Time zero", STATUS_ALL, f"{n_valid:,}" if n_valid != "—" else "—", "", "", ""]]
    for t, vals in rows.items():
        label = f"{t} h (landmark)" if t in (24, 72) else f"Day {t // 24}"
        for status, k in zip(STATUSES, vals):
            if k == "—" or n_valid == "—":
                out.append([t, label, status, "—" if k == "—" else f"{k:,}", "—", "—", "—"])
            else:
                pct = 100 * k / n_valid
                out.append([t, label, status, f"{k:,}", round(pct, 1), round(max(pct - 3, 0), 1), round(min(pct + 3, 100), 1)])
    return pd.DataFrame(out, columns=STATUS_COLUMNS)


def test_a_small_group_at_a_landmark_cannot_be_worked_out_from_05b_and_07a():
    st = {"05a_survival_exclusions": _05a(300),
          "05b_outcome_status": _05b(300, {24: ("—", 44, 250), 72: (60, 70, 170), 168: (70, 100, 130),
                                           336: (80, 130, 90), 720: (90, 150, 60)})}
    assert audit_tables(st)                                    # 300 - 44 - 250 = 6 died before 24 h
    out05 = protect_tables(st)
    assert not audit_tables(out05)
    lm = {"07a_landmark_exclusions": pd.concat([_07a(24, 250, "—", 44), _07a(72, 170, 60, 70)], ignore_index=True)}
    out07 = protect_tables(lm, context=out05)                  # 07a shows the same groups as 05b at 24 h / 72 h
    assert not audit_tables({**out05, **out07})


def _table1():
    rows = [["N", "", "200", "150", "50", ""], ["Mortality, n (%)", "", "50 (25.0%)", "", "", ""],
            ["Age, mean (SD)", "", "60.0 (10.0)", "59.0 (10.0)", "63.0 (10.0)", "0.100"],
            ["Sex, n (%)", "", "", "", "", ""], ["", "Female", "95 (47.5%)", "88 (58.7%)", "7 (14.0%)", "0.001"],
            ["Race, n (%)", "", "", "", "", ""], ["", "White (reference)", "120 (60.0%)", "90 (60.0%)", "30 (60.0%)", ""],
            ["", "Asian", "9 (4.5%)", "6 (4.0%)", "3 (6.0%)", "0.500"],
            ["", "Black or African American", "71 (35.5%)", "54 (36.0%)", "17 (34.0%)", "0.700"],
            ["Comorbidities, n (%)", "", "", "", "", ""], ["", "Hypertension", "140 (70.0%)", "100 (66.7%)", "40 (80.0%)", "0.070"],
            ["Vasopressor exposure, mean (SD)", "", "", "", "", ""],
            ["", "Mean NEE, first 72h (mcg/kg/min)", "1.00 (0.50)", "1.00 (0.40)", "1.00 (0.60)", "0.900"]]
    return pd.DataFrame(rows, columns=["Variable", "Level", "Overall", "Survivors", "NonSurvivors", "PValue"])


def test_table1_rows_hidden_whole_and_race_levels_protected():
    t, _ = suppress_small_cells(_table1())
    t = hide_whole_rows(protect_tables({"04a_table1_by_survival": t})["04a_table1_by_survival"])
    assert not audit_tables({"04a_table1_by_survival": t})
    assert not small_cell_violations(t)
    female = t[t["Level"] == "Female"].iloc[0]
    assert (female[["Overall", "Survivors", "NonSurvivors", "PValue"]] == "—").all()
    black = t[t["Level"] == "Black or African American"].iloc[0]
    assert (black[["Overall", "Survivors", "NonSurvivors"]] == "—").all()   # else 200 - 120 - 71 = 9 Asian
    assert t[t["Level"].str.startswith("Mean NEE")].iloc[0]["Overall"] == "1.00 (0.50)"   # a mean, not a count


def test_disposition_hides_the_smallest_shown_category_and_links_n_with_percent():
    cats = pd.Series(["Home"] * 131 + ["Expired"] * 50 + ["Hospice"] * 15 + ["Other"] * 4)   # N = 200, as 04a
    d = disposition_shared(cats)
    # 'Other' (4) is hidden; alone it could be worked out from the total, so Hospice is hidden too.
    assert d.loc[d["Discharge category"] == "Hospice", "Patients"].iloc[0] == "—"
    t1, _ = suppress_small_cells(_table1())
    t1 = hide_whole_rows(protect_tables({"04a_table1_by_survival": t1})["04a_table1_by_survival"])
    out = protect_tables({"06c_discharge_disposition": d}, context={"04a_table1_by_survival": t1})
    assert not audit_tables({"04a_table1_by_survival": t1, **out})


def test_an_unprotected_context_table_is_reported_not_silently_used():
    with pytest.raises(ValueError, match="earlier notebooks"):
        protect_tables({"06c_discharge_disposition": disposition_shared(pd.Series(["Home"] * 200))},
                       context={"04a_table1_by_survival": _table1()})   # hypertension 'no' = 10 non-survivors


def test_shown_small_counts_are_refused_at_write_time():
    assert small_cell_violations(pd.DataFrame({"Patients": ["5"]}))
    assert small_cell_violations(pd.DataFrame({"Level": ["x"], "Overall": ["5 (2.0%)"]}))
    assert not small_cell_violations(pd.DataFrame({"Hours since time zero": [0, 12], "Patients": ["—", "11"]}))


# ---- Cross-table paths found in the 2026-12-10 reviews (invented numbers) ----------------------

T1_COLS = ["Variable", "Level", "Overall", "Survivors", "NonSurvivors", "PValue"]


def _t1(n, surv, died):
    return pd.DataFrame([["N", "", str(n), str(surv), str(died), ""],
                         ["Mortality, n (%)", "", f"{died} ({100 * died / n:.1f}%)", "", "", ""]], columns=T1_COLS)


def _05a(n):
    return pd.DataFrame({"Reason": ["Final analytic cohort", "Missing time zero or discharge/death time",
                                    "Discharge/death before time zero", "Recorded stay over 365 days",
                                    "Total excluded", "Valid survival time (used in 05b, 05f and 07)"],
                         "Patients": [str(n), "0", "0", "0", "0", str(n)]})


def _07a(L, kept, died, disch):
    return pd.DataFrame({"Landmark (h)": [L] * 3,
                         "Group": ["Kept: alive and in hospital at the landmark", "Died before the landmark",
                                   "Discharged alive before the landmark"],
                         "Patients": [str(kept), str(died), str(disch)]})


def _07b(L, kept, deaths, exposed):
    return pd.DataFrame({"Landmark (h)": [L] * 4,
                         "Exposure": [f"Hypotension burden (0–{L} h)", f"Mean MAP (0–{L} h)", f"Mean NEE (0–{L} h)",
                                      f"Any vasopressor (0–{L} h)"],
                         "Patients": [str(kept)] * 4, "Deaths": [str(deaths)] * 4,
                         "Exposure in these patients": ["10.0 [5.0–20.0]", "70.0 [65.0–75.0]", "0.10 [0.05–0.20]",
                                                        f"{exposed} ({100 * exposed / kept:.1f}%)"]})


def test_counts_are_never_negative_so_a_zero_total_makes_every_part_zero():
    g = Grid({})
    zero, a, b = g.const(0), g.hidden(), g.hidden()
    g.add(zero, [a, b])
    total, rest = g.const(20), g.hidden()
    g.add(total, [a, rest])
    known, _, _ = g._reader_knowledge()
    assert known[a] == 0 and known[b] == 0 and known[rest] == 20


def test_late_deaths_after_day_30_cannot_be_worked_out():   # PHI audit W3, code review CR-B3
    context = {"04a_table1_by_survival": _t1(300, 200, 100), "05a_survival_exclusions": _05a(300)}
    # valid deaths 100 - died before 24 h 30 = 70 in-hospital deaths of the kept; 07b shows 63 by day 30
    lm = {"07a_landmark_exclusions": _07a(24, 250, 30, 20), "07b_cox_hazard_ratios": _07b(24, 250, 63, 150)}
    assert audit_tables({**context, **lm})                      # 70 - 63 = 7 late deaths
    out = protect_tables(lm, context=context)
    assert not audit_tables({**context, **out})
    assert out["07b_cox_hazard_ratios"]["Deaths"].tolist() == ["63"] * 4   # the Cox table's counts stay


def _07d(rows):
    return pd.DataFrame(rows, columns=["% of hours with MAP < 65 mmHg (0–72 h)", "Patients", "Survival to discharge (%)",
                                       "95% CI low (%)", "95% CI high (%)"])


def test_a_hidden_burden_bin_cannot_be_worked_out_from_the_death_count():   # PHI audit B1
    context = {"04a_table1_by_survival": _t1(400, 280, 120), "05a_survival_exclusions": _05a(400)}
    # deaths of the 230 kept at 72 h = 120 - 44 = 76; the shown bins have 30 + 40, so the third bin has 6
    burden = _07d([["0-10%", "120", 75.0, 66.6, 81.9], ["10-25%", "80", 50.0, 39.3, 60.7],
                   ["25-50%", "30", "—", "—", "—"], [">50%", "0", "", "", ""]])
    lm = {"07a_landmark_exclusions": _07a(72, 230, 44, 126), "07b_cox_hazard_ratios": _07b(72, 230, 76, 150),
          "07d_survival_by_hypotension_burden": burden}
    assert audit_tables({**context, **lm})
    out = protect_tables(lm, context=context)
    assert not audit_tables({**context, **out})
    d = out["07d_survival_by_hypotension_burden"]
    hidden = d["Survival to discharge (%)"].astype(str) == "—"
    assert hidden.sum() >= 2 and (d.loc[hidden, ["95% CI low (%)", "95% CI high (%)"]] == "—").all().all()  # CI goes too


def test_03a_vasopressor_patients_and_07b_exposed_patients_are_linked():   # PHI audit W4
    a03 = pd.DataFrame({"Measure": ["Patients with at least one MAP hour (0–72 h)",
                                    "Patients with any vasopressor, NEE > 0 (0–72 h)"],
                        "Count": ["390", "160"], "Unit": ["patients", "patients"]})
    context = {"03a_extraction_counts": a03}
    lm = {"07a_landmark_exclusions": _07a(72, 230, 44, 126), "07b_cox_hazard_ratios": _07b(72, 230, 76, 153)}
    assert audit_tables({**context, **lm})                      # 160 - 153 = 7 exposed patients not kept
    out = protect_tables(lm, context=context)
    assert not audit_tables({**context, **out})


# ---- Paths found in the first real-run review, 2026-12-10 (invented numbers) --------------------

def _funnel_small_last_exclusion(final="296"):
    """A funnel whose last exclusion is 1-10 (300 - 296 = 4). final="—": the cohort size is hidden instead of the
    step before it, as in the flow table of an earlier kit."""
    return pd.DataFrame({"Step": ["All encounters (linked hospitalizations count once)",
                                  "  excluded: no cardiac-arrest code or no ED visit",
                                  "Likely OHCA (cardiac-arrest code + ED visit)", "  excluded: age under 18 or missing",
                                  "Adults (age 18 or older)", "  excluded: no ICU stay", "At least one ICU stay",
                                  "  excluded: not the patient's first qualifying encounter",
                                  "First qualifying encounter per patient", "  excluded: sex missing",
                                  "  excluded: outcome unknown", "FINAL analytic cohort"],
                         "Encounters": ["1,000", "600", "400", "0", "400", "60", "340", "40", "300", "0", "—", final]})


@pytest.mark.parametrize("across", [False, True])
def test_the_flow_chart_keeps_the_final_cohort_size(across):
    """Later tables show the cohort size anyway, so hiding it in 01b (and its figure 01c) would protect nothing."""
    out = outputs.protect_tables({"01b_cohort_funnel": _funnel_small_last_exclusion()}, across_tables=across)
    steps = out["01b_cohort_funnel"].set_index("Step")["Encounters"]
    assert steps["FINAL analytic cohort"] == "296"
    assert steps["First qualifying encounter per patient"] == "—"                      # 300 - 296 = 4
    assert steps["  excluded: not the patient's first qualifying encounter"] == "—"    # 340 - 40 = 300
    assert (steps == "—").sum() == 3 and not audit_tables(out)                         # and the 4 itself


def test_disposition_percentages_go_when_the_cohort_size_is_hidden():
    funnel = {"01b_cohort_funnel": _funnel_small_last_exclusion(final="—")}
    assert not audit_tables(funnel)
    cats = pd.Series(["Expired"] * 150 + ["Home"] * 100 + ["Hospice"] * 30 + ["Skilled Nursing Facility (SNF)"] * 12
                     + ["Other"] * 4)                                          # 296 patients
    d = disposition_shared(cats)
    # Before the fix: the total was hidden but 150 (50.7%), 100 (33.8%) ... pinned it to 296.
    leaky = d.copy()
    leaky.loc[leaky["Discharge category"] == "Total", "Patients"] = "—"
    assert any("percentage" in line for line in audit_tables({**funnel, "06c_discharge_disposition": leaky}))
    out = protect_tables({"06c_discharge_disposition": d}, context=funnel)["06c_discharge_disposition"]
    assert not audit_tables({**funnel, "06c_discharge_disposition": out})
    body = out[out["Discharge category"] != "Total"]
    assert (body["%"].astype(str) == "—").all()
    assert out.loc[out["Discharge category"] == "Expired", "Patients"].iloc[0] == "150"   # counts stay


def test_two_sums_linked_through_the_hidden_cohort_size_do_not_give_back_a_small_group():
    funnel = {"01b_cohort_funnel": _funnel_small_last_exclusion(final="—")}          # cohort size 296 hidden
    exclusions = pd.DataFrame({"Reason": ["Final analytic cohort", "Missing time zero or discharge/death time",
                                          "Discharge/death before time zero", "Recorded stay over 365 days",
                                          "Total excluded", "Valid survival time (used in 05b, 05f and 07)"],
                               "Patients": ["296", "—", "0", "0", "—", "294"]})
    status = _05b(294, {24: (40, 30, 224), 72: (80, 60, 154), 720: (120, 150, 24)})
    # Each sum alone is safe; together (cohort hidden in both): 300 first-encounter patients - 294 valid
    # = 6 = outcome unknown (01b) + invalid survival time (05a).
    leaky = exclusions.assign(Patients=["—", "—", "0", "0", "—", "294"])
    lines = audit_tables({**funnel, "05a_survival_exclusions": leaky, "05b_outcome_status": status})
    assert any("sum of 2 hidden cells" in line for line in lines)
    out = protect_tables({"05a_survival_exclusions": exclusions, "05b_outcome_status": status}, context=funnel)
    assert not audit_tables({**funnel, **out})
    assert out["05a_survival_exclusions"].iloc[-1]["Patients"] == "—"
    b = out["05b_outcome_status"]
    assert b.iloc[0]["Patients"] == "—"                                   # the same count, shown twice
    # The three statuses of a time point add up to it, so each time point loses a count; and n with its % would
    # give the hidden total back, so every % and CI goes.
    for _, grp in b.iloc[1:].groupby("Hours since time zero"):
        assert (grp["Patients"] == "—").any()
    assert (b.iloc[1:][["%", "95% CI low (%)", "95% CI high (%)"]] == "—").all().all()


def test_linked_sums_only_where_they_give_a_new_hidden_sum():   # invented numbers
    g = Grid({})
    a, b, c, d = g.const(300), g.hidden(), g.hidden(), g.hidden()
    mid = g.const(150)
    g.add(a, [mid, b])
    g.add(mid, [c, d])
    assert g._linked_sums({a: 300, mid: 150}) == []          # shown middle: each sum is checked on its own
    hid = g.hidden()
    g.add(a, [hid, b])
    g.add(hid, [c, d])
    assert g._linked_sums({a: 300, mid: 150}) == []          # all parts hidden: only splits b + hid
    known = {a: 300, mid: 150, c: 290}                       # c known: a - c = 10 = b + d
    assert [p for _, _, p in g._linked_sums(known)] == [(b, c, d)]


def _two_landmarks(a24, a72, b24=None, b72=None):
    tables = {"07a_landmark_exclusions": pd.concat([_07a(24, *a24), _07a(72, *a72)], ignore_index=True)}
    if b24 and b72:
        tables["07b_cox_hazard_ratios"] = pd.concat([_07b(24, *b24), _07b(72, *b72)], ignore_index=True)
    return tables


def test_nested_landmarks_do_not_give_back_the_small_group_before_the_first_one():
    context = {"05a_survival_exclusions": _05a(500)}
    # 07b: 250 - 160 = 90 deaths between 24 and 72 h; 07a: 180 died before 72 h, so 90 before 24 h
    # and 500 - 400 - 90 = 10 discharged alive before 24 h (400 - 290 - 90 = 20 discharged between).
    lm = _two_landmarks((400, "—", "—"), (290, 180, 30), (400, 250, 200), (290, 160, 150))
    assert audit_tables({**context, **lm})
    out = protect_tables(lm, context=context)
    assert not audit_tables({**context, **out})
    assert out["07b_cox_hazard_ratios"]["Deaths"].tolist() == ["250"] * 4 + ["160"] * 4   # pooled counts stay


def test_a_small_drop_between_landmarks_is_protected_too():   # 2026-12-12: no number-at-risk exception any more
    status = _05b(500, {24: (70, 30, 400), 72: (73, 32, 395), 720: (150, 300, 50)})   # 3 died, 2 left 24-72 h
    st = {"05a_survival_exclusions": _05a(500), "05b_outcome_status": status}
    assert audit_tables(st)
    out05 = protect_tables(st)
    assert not audit_tables(out05)
    lm = _two_landmarks((400, 70, 30), (395, 73, 32))
    out07 = protect_tables(lm, context=out05)
    assert not audit_tables({**out05, **out07})


def test_a_small_drop_before_the_first_landmark_does_not_stop_the_run():
    status = _05b(120, {24: ("—", "—", 112), 72: (20, 15, 85), 720: (40, 60, 20)})   # 8 leave before 24 h
    st = {"05a_survival_exclusions": _05a(120), "05b_outcome_status": status}
    out05 = protect_tables(st)
    assert not audit_tables(out05)
    out07 = protect_tables({"07a_landmark_exclusions": _07a(24, 112, "—", "—")}, context=out05)
    assert not audit_tables({**out05, **out07})


def test_hourly_tables_show_no_patient_counts():   # PHI audit W1 / W2
    cohort = pd.DataFrame({"encounter_id": [str(i) for i in range(30)], "survived_to_discharge": [True] * 30})
    hourly = pd.DataFrame({"encounter_id": [str(i) for i in range(30)], "hour_bin": 0, "nee": 0.1})
    t = hourly_table(hourly, "nee", cohort, digits=4)
    assert list(t.columns) == ["Hour since time zero", "Group", "Mean", "SEM"]


def test_audit_lines_say_where_never_the_value():   # PHI audit W5
    lines = audit_tables({"01b_cohort_funnel": _funnel()})
    assert lines and all("worked out as" not in line and "can be worked out" in line for line in lines)


# ----- medians (code review 2026-12-12): a shown median says >= 11 patients with a value, a '—' 1-10 -----------

def _lab_tables(sizes, missing):
    """08a / 08b for one lab value; sizes / missing per disposition group (invented numbers)."""
    import numpy as np
    from utils.characteristics import characteristics_table, missingness_table
    grp = [g for g, n in sizes.items() for _ in range(n)]
    d = pd.DataFrame({"group": grp})
    d["died"] = d["group"].eq("Died")
    d["lab"] = np.random.default_rng(1).uniform(1, 6, len(d)).round(1)
    for g, k in missing.items():
        d.loc[d.index[d["group"] == g][:k], "lab"] = np.nan
    spec = [(None, "Laboratory values", "section", 0), ("lab", "Lactate (mmol/L)", "cont", 1)]
    return {"08a_characteristics_by_outcome_and_disposition": characteristics_table(d, spec),
            "08b_missingness": missingness_table(d, spec)}


def test_a_shown_median_next_to_a_hidden_missing_count_can_pin_it_and_is_protected():
    # Hospice: 12 patients, 1 with no lactate ('—' in 08b); the shown 08a median says >= 11 have a value, so
    # the missing count is 1. Facility (10 missing, '—') keeps the sum of the two hidden cells at 11.
    t = _lab_tables({"Died": 120, "Home": 140, "Facility or other": 30, "Hospice": 12},
                    {"Died": 20, "Home": 20, "Facility or other": 10, "Hospice": 1})
    assert t["08b_missingness"].at[0, "Hospice"] == "—" and t["08a_characteristics_by_outcome_and_disposition"].at[2, "Hospice"] != "—"
    issues = audit_tables(t)
    assert any("with the medians" in i for i in issues)
    out = protect_tables(t)
    assert audit_tables(out) == []
    changed = [(n, c) for n in t for c in t[n].columns if not t[n][c].equals(out[n][c])]
    assert changed                                     # something was hidden to break it


def test_a_median_hidden_for_fewer_than_11_patients_is_used_while_protecting():
    # The reviewer's case: Survived 38 missing = Home 20 + Facility '—' + Hospice '—' (11, hidden for protection).
    # Facility's shown median: >= 11 of 18 with a value, so <= 7 missing; Hospice's '—' median: 1-10 of 12 with a
    # value, so >= 2 missing. 18 = Facility + Hospice then gives Hospice 11 and Facility 7.
    from utils.disclosure_specs import build_grid
    t = _lab_tables({"Died": 120, "Home": 140, "Facility or other": 18, "Hospice": 12},
                    {"Died": 20, "Home": 20, "Facility or other": 7, "Hospice": 11})
    b = t["08b_missingness"].copy()
    b.at[0, "Hospice"] = "—"                           # as if hidden for protection
    g = build_grid({**t, "08b_missingness": b})
    bound = [p for p in g.problems() if p["kind"] == "bound"]
    assert any(g.cells[p["cell"]].where == ("08b_missingness", 0, "Facility or other") for p in bound)
    assert not g.ranges_inconsistent
    out = protect_tables(t)
    g = build_grid(out)
    assert not [p for p in g.problems() if p["kind"] == "bound"] and audit_tables(out) == []


def _09j(rows):
    return pd.DataFrame([{"Measure": "Mean NEE (mcg/kg/min)", "Hours after time zero": h, "Group": grp,
                          "Median": m, "Q1": m, "Q3": m} for h, grp, m in rows])


def test_09j_medians_bound_07a_deaths_before_72_h():
    # 07a: 12 died before 72 h; before 24 h '—' (1). 07a / 07b together leave 1 to 12 for it, but the shown 09j
    # median of 'Died before 72 h' in 24-48 h says >= 11 were still in hospital at 24 h, so 12 - 11 = 1.
    from utils.course import GROUP_EARLY_DEATH
    from utils.disclosure_specs import build_grid
    lm = {"07a_landmark_exclusions": pd.concat([_07a(24, 250, "—", "—"), _07a(72, 200, 12, 76)], ignore_index=True)}
    assert not build_grid(lm).problems()
    shown = _09j([("0–24 h", GROUP_EARLY_DEATH, "0.12"), ("24–48 h", GROUP_EARLY_DEATH, "0.10")])
    g = build_grid({**lm, "09j_hemodynamic_course_all_patients": shown})
    hit = [g.cells[p["cell"]].where for p in g.problems() if p["kind"] == "bound"]
    assert ("07a_landmark_exclusions", 1, "Patients") in hit
    # notebook 09 protects its tables with 07a as published context: only the 09j median can go (with its IQR)
    out = protect_tables({"09j_hemodynamic_course_all_patients": shown}, context=lm)
    assert not build_grid({**lm, **out}).problems()
    j = out["09j_hemodynamic_course_all_patients"]
    assert list(j.loc[1, ["Median", "Q1", "Q3"]]) == ["—"] * 3 and j.at[0, "Median"] == "0.12"
    # a '—' median there (fewer than 11) pins nothing
    dash = _09j([("0–24 h", GROUP_EARLY_DEATH, "0.12"), ("24–48 h", GROUP_EARLY_DEATH, "—")])
    assert not build_grid({**lm, "09j_hemodynamic_course_all_patients": dash}).problems()


def test_contradictory_medians_flag_nothing_and_do_not_crash():
    g = Grid({"t": pd.DataFrame({"Median": ["1.0"]})})
    size = g.const(5)                                  # a shown median from 5 patients cannot be
    g.add(g.const(30), [size, g.hidden()])
    g.median("t", 0, "Median", size)
    assert g.problems() == [] and g.ranges_inconsistent


def test_published_dash_medians_give_no_range():
    from utils.disclosure import MASKED, PRIMARY
    from utils.disclosure_specs import build_grid
    t = _lab_tables({"Died": 120, "Home": 140, "Facility or other": 30, "Hospice": 8},
                    {"Died": 20, "Home": 20, "Facility or other": 10, "Hospice": 1})
    a = "08a_characteristics_by_outcome_and_disposition"
    assert t[a].at[2, "Hospice"] == "—"
    assert build_grid(t).cells[(a, 2, "Hospice")].state == PRIMARY
    assert build_grid(t, published=True).cells[(a, 2, "Hospice")].state == MASKED
    assert build_grid({}, context=t).cells[(a, 2, "Hospice")].state == MASKED


# ---- PHI audit of the first real run, 2026-12-12: the range check and the new links (invented numbers) -----

def test_a_count_pinned_only_by_three_sums_together_is_found_by_the_range_check():
    g = Grid({"t": pd.DataFrame({"n": ["30", "25", "41", "—", "—", "—"]})})
    s1, s2, s3, x, y, z = (g.count("t", i, "n") for i in range(6))
    g.add(s1, [x, y])
    g.add(s2, [y, z])
    g.add(s3, [x, z])
    assert g.problems(deep=False) == []              # every sum alone has two unseen counts
    hit = g.problems()                                # x + y + z = 48, so y = 48 - 41 = 7
    assert [(p["kind"], p["cell"]) for p in hit] == [("range", y)]
    g.protect()
    assert g.problems() == [] and g.all_problems() == []


def test_knowing_only_that_a_hidden_count_is_1_to_10_is_not_flagged():
    # 11 = two hidden cells: each is 1-10, which a '—' says anyway; neither can be calculated (decision 2026-12-12).
    g = Grid({"t": pd.DataFrame({"n": ["11", "—", "—"]})})
    total, a, b = (g.count("t", i, "n") for i in range(3))
    g.add(total, [a, b])
    assert g.all_problems() == []


def test_a_rounded_percentage_pins_its_count_only_when_the_denominator_is_small_enough():
    from utils.disclosure import MASKED, SHOWN
    g = Grid({"t": pd.DataFrame({"N": ["2,000", "400"], "%": ["12.3", "12.3"]})})
    big = g.pct_count("t", 0, "%", denom=g.count("t", 0, "N"))
    small = g.pct_count("t", 1, "%", denom=g.count("t", 1, "N"))
    assert g.cells[small].state == SHOWN and g.cells[small].value == 49     # 12.25-12.35% of 400: 49 only
    assert g.cells[big].state == MASKED                                     # of 2,000: 245 to 247, a range
    assert len(g.inequalities) == 2


def _08a_any_vaso_24(n, any_vaso):
    """A minimal 08a (invented): the N row and 'Any vasopressor' in hours 0-24, six group columns each."""
    from utils.characteristics import GROUP_COLS, P_DISP, P_SURV
    blank = [""] * len(GROUP_COLS)
    cells = [f"{k} ({100 * k / m:.1f}%)" for k, m in zip(any_vaso, n)]
    return pd.DataFrame([["N", *map(str, n), "", ""],
                         ["Hemodynamics, hours 0–24 after ED arrival", *blank, "", ""],
                         ["Any vasopressor, n (%)", *cells, "", ""]],
                        columns=["Variable", *GROUP_COLS, P_SURV, P_DISP])


def test_patients_not_kept_and_not_exposed_cannot_be_worked_out_from_08a_and_07b():   # PHI audit B1
    context = {**protect_tables({"01b_cohort_funnel": _funnel()}), "05a_survival_exclusions": _05a(300)}
    lm = protect_tables({"07a_landmark_exclusions": _07a(24, 240, 35, 25),
                         "07b_cox_hazard_ratios": _07b(24, 240, 50, 150)}, context=context)
    assert not audit_tables({**context, **lm})
    a08 = _08a_any_vaso_24((300, 100, 200, 110, 50, 40), (205, 80, 125, 70, 35, 20))
    # Not kept at 24 h: 300 - 240 = 60; exposed and not kept: 205 - 150 = 55; so 5 not kept and never exposed.
    name = "08a_characteristics_by_outcome_and_disposition"
    assert audit_tables({**context, **lm, name: a08})
    out = protect_tables({name: a08}, context={**context, **lm})
    assert not audit_tables({**context, **lm, **out})
    assert out[name].at[0, "Overall"] == "300"                              # the cohort size stays


def _09e(rows):
    """09e (invented): rows = [(model, analysis, patients, deaths)], two term rows each."""
    from utils.course import COX_COLUMNS
    out = [{"Model": m, "Analysis": a, "Term": term, "Patients": p, "Deaths": d, "HR": 1.1}
           for m, a, p, d in rows for term in ("early (0–24 h)", "later (24–72 h)")]
    return pd.DataFrame(out).reindex(columns=COX_COLUMNS)


def test_09e_cannot_show_the_deaths_07b_hides():   # PHI audit of the first real run, item 1
    from utils.course import PRIMARY, VASO_MODEL
    context = {"05a_survival_exclusions": _05a(500),
               "07a_landmark_exclusions": pd.concat([_07a(24, 400, 60, 40), _07a(72, 322, "—", "—")], ignore_index=True),
               "07b_cox_hazard_ratios": pd.concat([_07b(24, 400, 150, 200), _07b(72, 322, "—", 150)], ignore_index=True)}
    assert not audit_tables(context)
    # The main model has every kept patient (322), so its deaths are 07b's hidden deaths at 72 h, and
    # 150 - 143 = 7 died between 24 and 72 h.
    cox = _09e([(VASO_MODEL, "Base adjustment (age, sex, Charlson)", "322", "—"), (VASO_MODEL, PRIMARY, "322", "143")])
    assert audit_tables({**context, "09e_two_window_cox": cox})
    out = protect_tables({"09e_two_window_cox": cox}, context=context)["09e_two_window_cox"]
    assert not audit_tables({**context, "09e_two_window_cox": out})
    assert (out.loc[out["Analysis"] == PRIMARY, "Deaths"] == "—").all()


def _03a_records(unsupported="—", no_weight="20"):
    labels = ["Vasopressor records for the cohort", "… dropped: no admin_dttm",
              "… rate set to 0 ('stop' or not administered; kept whatever the unit)", "… dropped: dose unit not supported",
              "… converted with the patient's weight (dose charted without /kg)", "… dropped: needs a weight, none recorded",
              "… dropped: above the plausibility cap, negative or no dose",
              "… merged: same patient, drug and time (highest rate kept)", "… used"]
    counts = ["1,000", "0", "100", unsupported, "200", no_weight, "30", "50", "896"]
    return pd.DataFrame({"Measure": labels, "Count": counts, "Unit": ["records"] * len(labels)})


def test_vasopressor_records_hidden_in_03a_cannot_be_worked_out_from_d1c():   # user decision 2026-12-12
    a03 = protect_tables({"03a_extraction_counts": _03a_records()})
    assert not audit_tables(a03)                     # 1,000 - 0 - 20 - 30 - 50 - 896 = 4 unit not supported
    # D1c splits the same 1,000 records by drug, unit and use; with 03a's total the hidden row is 1,000 - 996.
    d1c = pd.DataFrame({"Drug": ["norepinephrine", "norepinephrine", "norepinephrine", "epinephrine"],
                        "Dose unit (as charted)": ["mcg/kg/min", "mcg/min", "mg/hr", "mcg/kg/min"],
                        "Used by notebook 03": ["yes", "yes, converted with the patient's weight (if recorded)",
                                                "no: unit not supported", "yes, as rate 0 ('stop' / not administered)"],
                        "Records": ["676", "220", "—", "100"]})
    name = "D1c_pressor_records_by_unit"
    assert audit_tables({**a03, name: d1c})
    out = protect_tables({name: d1c}, context=a03)
    assert not audit_tables({**a03, **out})
    assert out[name].at[2, "Records"] == "—"


def test_d1c_and_d1d_rate_0_records_of_one_drug_are_the_same_records():   # PHI audit 2026-12-13
    # Both tables count the same records, and both take 'rate 0' from rate_zero_mask. Per drug, D1c's rate-0 rows
    # add up to D1d's 'Rate 0' = yes rows: dopamine 40 + hidden = 30 + 14 gives back 4. Without that split, the drug
    # totals and the all-drug rate-0 total leave only ranges: the hidden dopamine and norepinephrine rate-0 cells
    # together = 110 - 40 - 16 = 54 (11 or more, so not flagged as a group either).
    rate0, weight = "yes, as rate 0 ('stop' / not administered)", "yes, converted with the patient's weight (if recorded)"
    d1c = pd.DataFrame({"Drug": ["dopamine"] * 4 + ["norepinephrine"] * 4,
                        "Dose unit (as charted)": ["mcg/kg/min", "mcg/min", "mcg/kg/min", "mcg/min"] * 2,
                        "Used by notebook 03": [rate0, rate0, weight, "yes"] * 2,
                        "Records": ["40", "—", "—", "120", "—", "16", "—", "30"]})      # hidden: 4, 300, 50, 500
    d1d = pd.DataFrame({"Drug": ["dopamine"] * 4 + ["norepinephrine"] * 3,
                        "mar_action_category": ["stop", "other", "start", "going", "stop", "start", "going"],
                        "mar_action_group": ["not_administered", "not_administered", "administered", "administered",
                                             "not_administered", "administered", "administered"],
                        "Rate 0 in notebook 03": ["yes", "yes", "no", "no", "yes", "no", "no"],
                        "Records": ["30", "14", "200", "220", "66", "300", "230"]})
    t = {"D1c_pressor_records_by_unit": d1c, "D1d_pressor_mar_actions": d1d}
    problems = audit_tables(t)
    assert any("D1c_pressor_records_by_unit', 1," in p for p in problems)          # the 4
    out = protect_tables(t)
    assert not audit_tables(out)
    for name, df in t.items():                                  # protection only hides cells, it changes none
        assert (out[name]["Records"].eq(df["Records"]) | out[name]["Records"].eq("—")).all()


def test_00c_category_rows_add_up_to_the_table_rows_of_00a():   # every table, records included (2026-12-12)
    a00 = pd.DataFrame({"Table": ["hospitalization", "labs"], "Rows": ["1,200", "5,000"]})
    c00 = pd.DataFrame({"Table": ["labs"] * 4, "Column": ["lab_category"] * 4,
                        "Value": ["lactate", "creatinine", "platelet_count", "troponin_t"],
                        "Rows": ["2,000", "2,994", "—", "0"],
                        "Used by this study": ["yes", "yes", "", "NOT FOUND"]})
    t = {"00a_file_check": a00, "00c_mcide_category_check": c00}
    assert audit_tables(t)                            # 5,000 - 2,000 - 2,994 = 6
    out = protect_tables(t)
    assert not audit_tables(out)
    assert out["00a_file_check"].equals(a00)          # table sizes stay
    assert out["00c_mcide_category_check"].at[3, "Rows"] == "0"


def _total_of_three(pin=None):
    """Invented: a published total of 100 = a (60) + b (35) + c ('—'); a and b shown give c = 5."""
    g = Grid({"x": pd.DataFrame({"n": ["60", "35", "—"]})})
    a, b, c = (g.count("x", i, "n") for i in range(3))
    g.add(g.const(100), [a, b, c])
    if pin is not None:
        g.cells[{"a": a, "b": b}[pin]].pinned = True
    return g, a, b


def test_a_pinned_cell_is_hidden_only_when_no_other_cell_can_be():   # figure 09m first
    g, a, b = _total_of_three()
    assert g.protect() == [b]           # the smaller of the two cells that break 100 - 60 - 35
    g, a, b = _total_of_three(pin="b")
    assert g.protect() == [a]           # b pinned: a instead


def test_a_pinned_cell_is_still_hidden_when_it_is_the_only_way():
    g = Grid({"x": pd.DataFrame({"n": ["35", "—"]})})
    b, c = g.count("x", 0, "n"), g.count("x", 1, "n")
    g.add(g.const(40), [b, c])           # 40 - 35 = 5: only b can break it
    g.cells[b].pinned = True
    assert g.protect() == [b]


def _late_deaths_site(later: dict):
    """Invented large site with 6 in-hospital deaths after day 30: 700 deaths in all (04a) = 450 before 72 h (05b,
    07a) + 244 from 72 h to day 30 (07b; = figure 09m's group size) + 6. Notebook 05 protected with `later` (the 72 h
    counts notebook 05 passes on), then notebook 07."""
    n, kept = 1500, 932
    ctx = {"04a_table1_by_survival": _t1(n, 800, 700), "05a_survival_exclusions": _05a(n)}
    b05 = _05b(n, {24: (200, 30, 1270), 72: (450, 118, kept), 720: (694, 760, 46)})
    ctx["05b_outcome_status"] = protect_tables({"05b_outcome_status": b05}, public=later, context=ctx)["05b_outcome_status"]
    out = protect_tables({"07a_landmark_exclusions": _07a(72, kept, 450, 118),
                          "07b_cox_hazard_ratios": _07b(72, kept, 244, 600)}, context=ctx)
    assert audit_tables({**ctx, **out}) == []
    return ctx["05b_outcome_status"], out["07a_landmark_exclusions"], out["07b_cox_hazard_ratios"]


def test_notebook_05_hides_its_72_h_counts_so_that_07b_and_figure_09m_keep_theirs():
    _, _, b = _late_deaths_site({})                 # without the 72 h counts: only 07b's deaths can break the chain
    assert b["Deaths"].tolist() == ["—"] * 4
    s05, a, b = _late_deaths_site({"kept_72": 932, "deaths_72": 244})
    assert b["Deaths"].tolist() == ["244"] * 4 and b["Patients"].tolist() == ["932"] * 4
    at72 = s05[s05["Hours since time zero"].astype(str) == "72"].set_index("Status")["Patients"]
    assert at72["Died in hospital"] == "—" and at72["Still in hospital"] == "932"
    assert a["Patients"].tolist() == ["932", "—", "—"]


def _no_death_without_a_map_value(zeros: dict, protect=protect_tables) -> dict:
    """Notebooks 05, 07 and 08 in order at an invented site: 400 patients, 150 deaths; before 24 h 60 died and 6 were
    discharged alive (hidden). 14 patients have no MAP value in hours 0-24, 12 of them kept at 24 h, and none of the
    14 died, so the MAP and NEE models of 07b have the same 90 deaths. zeros: what notebook 07 is told about 08b.
    protect: how each notebook protects its tables (all tables together, unless given)."""
    lm = (24, 72)
    t = {"04a_table1_by_survival": _t1(400, 250, 150), "05a_survival_exclusions": _05a(400)}
    t |= protect({"05b_outcome_status": _05b(400, {24: (60, "—", 334), 72: (100, 40, 260), 168: (120, 110, 170),
                                                   336: (135, 170, 95), 720: (150, 230, 20)})},
                 public={"landmark_hours": lm, "kept_72": 260, "deaths_72": 50}, context=t)
    b = pd.concat([_07b(24, 334, 90, 200), _07b(72, 260, 50, 190)], ignore_index=True)
    b.loc[[0, 1], "Patients"] = "322"                                    # the two MAP models at 24 h
    a = pd.concat([_07a(24, 334, 60, "—"), _07a(72, 260, 100, 40)], ignore_index=True)
    t |= protect({"07a_landmark_exclusions": a, "07b_cox_hazard_ratios": b},
                 public={"landmark_hours": lm, **zeros}, context=t)
    cols = ["Overall", "Died", "Survived", "Home", "Facility or other", "Hospice"]
    n = [400, 150, 250, 180, 55, 15]
    missing = [f"{m} ({100 * m / k:.1f}%)" for m, k in zip([14, 0, 14, 14, 0, 0], n)]
    t |= protect({
        "08a_characteristics_by_outcome_and_disposition": pd.DataFrame(
            [["N", *map(str, n), "", ""]], columns=["Variable", *cols, "P, died vs survived", "P, across the four groups"]),
        "08b_missingness": pd.DataFrame([["Hemodynamics, hours 0–24 after ED arrival", "Mean MAP (mmHg)", *missing]],
                                        columns=["Section", "Value", *cols])}, context=t)
    return t


def test_notebook_07_is_told_the_zeros_08b_will_show():   # site report 2026-12-28: notebook 08 stopped
    # 08b always shows a zero. Not told of it, 07 hides the 24 h deaths of the NEE models only; with the zero, the MAP
    # models' 90 are the same deaths and give back 05b's 6 (150 deaths - 90 = 60 before 24 h; 400 - 334 - 60 = 6).
    with pytest.raises(ValueError, match="Cannot protect .*05b_outcome_status"):
        _no_death_without_a_map_value({})
    t = _no_death_without_a_map_value({"miss_map24_Died": 0})
    assert not audit_tables(t)
    b = t["07b_cox_hazard_ratios"]
    assert b["Deaths"].tolist() == ["—"] * 4 + ["50"] * 4
    assert b["Patients"].tolist() == ["322"] * 2 + ["334"] * 2 + ["260"] * 4          # still shown
    assert t["08b_missingness"].loc[0, "Died"] == "0 (0.0%)"


def test_by_default_each_table_is_protected_by_itself():   # the same site; user decision 2026-12-28
    by_itself = partial(outputs.protect_tables, across_tables=False)
    t = _no_death_without_a_map_value({}, protect=by_itself)                          # no stop in notebook 08
    b = t["07b_cox_hazard_ratios"]
    assert b["Deaths"].tolist() == ["90"] * 4 + ["50"] * 4                            # nothing of 07b is hidden
    assert b["Patients"].tolist() == ["322"] * 2 + ["334"] * 2 + ["260"] * 4
    s24 = t["05b_outcome_status"].set_index(["Hours since time zero", "Status"])["Patients"][24]
    assert s24["Discharged alive"] == "—" and (s24 == "—").sum() == 2                 # 05b hides one count next to its 6
    assert not [line for unit in table_units(t) for line in audit_tables(unit)]
    assert audit_tables(t)                       # side by side they do give small counts back: the README says so
    strict = _no_death_without_a_map_value({"miss_map24_Died": 0}, protect=partial(outputs.protect_tables, across_tables=True))
    assert not audit_tables(strict) and strict["07b_cox_hazard_ratios"]["Deaths"].tolist() == ["—"] * 4 + ["50"] * 4


def test_the_data_check_tables_count_as_one_table():   # two columns of one CLIF table have the same number of rows
    c00 = pd.DataFrame({"Table": ["medication_admin_continuous"] * 4, "Column": ["med_category"] * 3 + ["mar_action_group"],
                        "Value": ["dobutamine", "epinephrine", "norepinephrine", "administered"],
                        "Rows": ["—", "98", "732", "833"], "Used by this study": "yes"})
    t = {"00a_file_check": pd.DataFrame({"Table": ["medication_admin_continuous"], "Rows": ["833"]}),
         "00c_mcide_category_check": c00, "01b_cohort_funnel": _funnel()}
    assert [list(u) for u in table_units(t)] == [["00a_file_check", "00c_mcide_category_check"], ["01b_cohort_funnel"]]
    out = outputs.protect_tables(t, across_tables=False)                 # 833 - 98 - 732 = 3 dobutamine rows
    assert (out["00c_mcide_category_check"]["Rows"].tolist()[:3]).count("—") == 2


def test_08a_and_08b_count_as_one_table():
    t = _no_death_without_a_map_value({}, protect=partial(outputs.protect_tables, across_tables=False))
    a, b = "08a_characteristics_by_outcome_and_disposition", "08b_missingness"
    assert [list(u) for u in table_units(t)] == [[n] for n in t if n[:3] not in ("08a", "08b")] + [[a, b]]
    assert [list(u) for u in table_units({f"SITE_{n}": t[n] for n in (b, "05b_outcome_status", a)})] == [
        [f"SITE_{b}", f"SITE_{a}"], ["SITE_05b_outcome_status"]]                      # as D2 reads them
    # 08b's % are of 08a's N row: 3 of 150 deaths without a MAP value is hidden, and 14 - 11 = 3 needs a second cell
    row = t[b].copy()
    row.loc[0, ["Overall", "Died", "Survived"]] = ["14 (3.5%)", "—", "11 (4.4%)"]
    assert audit_tables({a: t[a], b: row})
    out = outputs.protect_tables({a: t[a], b: row}, across_tables=False)
    assert not audit_tables(out) and (out[b].loc[0, ["Overall", "Died", "Survived"]] == "—").sum() == 2


def test_the_zeros_told_to_notebook_07_are_those_of_08b():
    from utils.characteristics import MAP_ROWS_08B, missingness_table, patient_frame, row_spec, zero_map_missing
    from utils.config import PROJECT_ROOT
    from utils.disclosure_specs import D8_SHARED_MISSING
    ids = [f"P{i:02d}" for i in range(40)]                               # the first 15 died
    cohort = pd.DataFrame({"encounter_id": ids, "survived_to_discharge": [i >= 15 for i in range(40)],
                           "discharge_category": ["Expired"] * 15 + ["Home"] * 25, "age_at_admission": 60.0,
                           "sex_category": "Female"})
    charlson = pd.DataFrame({"encounter_id": ids, "comorbidity_score_manual": 1})
    nee = pd.DataFrame({"encounter_id": ids, "hour_bin": 0, "nee": 0.1})

    def zeros(first_map_hour: dict) -> tuple[dict, dict]:
        """(told to 07, shown as 0 in 08b); first_map_hour: patient number -> hour, None = no MAP value (others: 0)."""
        h = {p: first_map_hour.get(i, 0) for i, p in enumerate(ids)}
        hmap = pd.DataFrame([{"encounter_id": p, "hour_bin": x, "map_mean": 70.0} for p, x in h.items() if x is not None])
        told = zero_map_missing(hmap, nee, cohort.set_index("encounter_id")["survived_to_discharge"], 65)
        b = missingness_table(patient_frame(cohort, charlson, pd.DataFrame(index=ids), hmap, nee, 65), row_spec(65, 1))
        shown = {}
        for key in MAP_ROWS_08B:
            sec, val = D8_SHARED_MISSING[key]
            row = b[b["Section"].str.startswith(sec) & b["Value"].str.startswith(val)]
            assert len(row) == 1
            shown |= {f"{key}_{c}": 0 for c in ("Overall", "Died", "Survived") if row.iloc[0][c].startswith("0 ")}
        return told, shown

    every = {f"miss_map{h}_{c}": 0 for h in (24, 72) for c in ("Overall", "Died", "Survived")}
    for first, expected in [
        ({}, every),                                                     # everyone has an early MAP value
        ({i: 30 for i in range(20, 32)}, {k: 0 for k in every if k not in ("miss_map24_Overall", "miss_map24_Survived")}),
        ({i: None for i in range(20, 32)}, {"miss_map24_Died": 0, "miss_map72_Died": 0}),
        ({3: None, 20: 30}, {"miss_map72_Survived": 0}),                 # 1 death without any: a count of 1-10, not a zero
        ({i: 80 for i in range(40)}, {}),
    ]:
        told, shown = zeros(first)
        assert told == shown == expected
    nb = (PROJECT_ROOT / "code" / "07_cox_landmark.py").read_text(encoding="utf-8")
    assert "_zeros = zero_map_missing(" in nb and "**_zeros}" in nb      # and notebook 07 passes them on
