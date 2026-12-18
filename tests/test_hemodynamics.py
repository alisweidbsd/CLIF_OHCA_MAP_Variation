"""Hourly MAP and NEE rules (utils/hemodynamics.py), each with the known issue it guards against."""

import numpy as np
import pandas as pd
import pytest
from conftest import T0, hours

from utils.hemodynamics import (
    carry_forward_ages,
    clean_weights,
    hourly_map,
    hourly_nee,
    icu_admission,
    map_readings,
    pressor_events,
)

ICU = pd.DataFrame({"encounter_id": ["A", "B"], "time_zero_dttm": [T0, hours(5)]})   # time zero (notebook 01)


def _vital(h, cat, value, name="ART", site="arterial", hid="A"):
    return {"encounter_id": hid, "recorded_dttm": hours(h), "vital_category": cat, "vital_value": value,
            "vital_name": name, "meas_site_name": site}


def _map(rows):
    out, counts = hourly_map(pd.DataFrame(rows), ICU, r"\bVENT", (20, 180), 72)
    return out.set_index("hour_bin"), counts


def test_icu_admission_is_the_first_icu_in_time():
    adt = pd.DataFrame({"encounter_id": ["A", "A", "A"], "location_category": ["ed", "icu", "icu"],
                        "in_dttm": [hours(-3), hours(4), hours(0)]})
    assert icu_admission(adt).iloc[0]["icu_admission_dttm"] == T0


def test_map_readings_give_sofa_the_same_map_as_the_hourly_map():   # review of the first real run, 2026-12-12
    rows = [_vital(-0.5, "sbp", 90, name="NIBP SYS", site="cuff"), _vital(-0.5, "dbp", 45, name="NIBP DIA", site="cuff"),
            _vital(2.2, "map", 72),
            _vital(2.4, "sbp", 80, site="cuff"), _vital(2.4, "dbp", 30, site="cuff"),   # measured MAP wins in hour 2
            _vital(3.1, "map", 25, name="VENT MEAN AIRWAY")]                            # not blood pressure (#9)
    r = map_readings(pd.DataFrame(rows), ICU, r"\bVENT", (20, 180))
    a = r[r["encounter_id"] == "A"].sort_values("recorded_dttm")
    # before time zero too (the SOFA day-1 window opens 1 h earlier): derived (90 + 2 x 45) / 3 = 60
    assert a["hour_bin"].tolist() == [-1, 2] and a["vital_value"].tolist() == [60.0, 72.0]
    assert a["map_source"].tolist() == ["derived", "measured"]
    out, _ = _map(rows)
    assert out.index.tolist() == [2] and out.loc[2, "map_mean"] == 72        # the hourly MAP keeps hours 0-71


def test_ventilator_pressure_charted_as_map_is_dropped():   # known issue #9
    out, counts = _map([_vital(0.5, "map", 25, name="VENT MEAN AIRWAY"), _vital(0.6, "map", 70)])
    assert out.loc[0, "map_mean"] == 70 and counts["map_records_excluded_by_name"] == 1


def test_measured_map_wins_and_derived_fills_hours_without_it():   # #10
    out, _ = _map([_vital(0.2, "map", 70), _vital(0.3, "sbp", 150), _vital(0.3, "dbp", 90),
                   _vital(1.2, "sbp", 120), _vital(1.2, "dbp", 60)])
    assert out.loc[0, "map_mean"] == 70 and out.loc[0, "map_source"] == "measured"
    assert out.loc[1, "map_mean"] == pytest.approx(80) and out.loc[1, "map_source"] == "derived"


def test_sbp_and_dbp_pair_only_at_the_same_site():
    out, _ = _map([_vital(1.2, "sbp", 120, site="arterial"), _vital(1.2, "dbp", 60, site="cuff")])
    assert out.empty


def test_window_is_hours_0_to_71_and_implausible_values_go():
    out, counts = _map([_vital(-0.1, "map", 70), _vital(71.9, "map", 66), _vital(72.0, "map", 64),
                        _vital(5, "map", 200)])
    assert list(out.index) == [71] and counts["readings_out_of_range"] == 1


def _med(h, drug, dose, unit="mcg/kg/min", action="going", group="administered", hid="A"):
    return {"encounter_id": hid, "admin_dttm": hours(h), "med_category": drug, "med_dose": dose,
            "med_dose_unit": unit, "mar_action_category": action, "mar_action_group": group}


def test_pressor_records_units_caps_stops_and_ties():
    med = pd.DataFrame([
        _med(0.1, "vasopressin", 2.4, unit="units/hour"),        # -> 0.04 units/min (#8)
        _med(0.1, "vasopressin", 0.03, unit="mcg/kg/min"),       # unsupported unit: dropped
        _med(0.1, "phenylephrine", 50, unit="mcg/min"),          # needs a weight; none given: dropped (F)
        _med(0.2, "norepinephrine", 6.0),                        # above the cap: dropped (#2)
        _med(0.3, "norepinephrine", 0.1), _med(0.3, "norepinephrine", 0.2),   # same minute: highest (#12)
        _med(2.0, "norepinephrine", 0.2, action="stop"),         # stop: rate 0 (#11)
        _med(2.5, "epinephrine", 0.05, group="not_administered"),
    ])
    ev, counts, dropped = pressor_events(med)
    vaso = ev[ev["med_category"] == "vasopressin"]
    assert len(vaso) == 1 and vaso["rate_value"].iloc[0] == pytest.approx(0.04)
    assert counts["records_unsupported_unit"] == 1 and counts["records_no_weight"] == 1
    assert counts["records_above_cap_or_missing"] == 1
    ne = ev[ev["med_category"] == "norepinephrine"].set_index("admin_dttm")["rate_value"]
    assert ne[hours(0.3)] == 0.2 and ne[hours(2.0)] == 0 and counts["records_same_time_collapsed"] == 1
    assert ev.loc[ev["med_category"] == "epinephrine", "rate_value"].iloc[0] == 0
    assert set(dropped["med_dose_unit"]) == {"mcg/kg/min"}       # the unsupported unit only


def test_a_stop_without_a_unit_or_dose_still_stops_the_drip():   # code review CR-B1
    med = pd.DataFrame([_med(0.2, "norepinephrine", 0.1),
                        _med(1.5, "norepinephrine", np.nan, unit=None, action="Stop ")])   # case and spaces too
    ev, counts, _ = pressor_events(med)
    assert ev["rate_value"].tolist() == [0.1, 0.0] and counts["records_unsupported_unit"] == 0
    nee, _ = hourly_nee(COHORT, ICU, ev, 72)
    a = nee[nee["encounter_id"] == "A"].set_index("hour_bin")["nee"]
    assert a[1] == pytest.approx(0.1) and a[2] == 0                # stopped, not carried on


def test_not_administered_means_zero_and_administered_in_any_case_does_not():
    med = pd.DataFrame([_med(0.5, "epinephrine", 0.05, group="Administered"),
                        _med(1.0, "epinephrine", 0.05, group="other"),             # rule #11: not 'administered'
                        _med(1.5, "epinephrine", 0.05, group=None)])                # missing group: given
    ev, counts, _ = pressor_events(med)
    assert ev["rate_value"].tolist() == [0.05, 0.0, 0.05]
    assert counts["group_other_share_by_drug"]["epinephrine"] == pytest.approx(1 / 3)   # 03 warns above 10%


def test_unit_spellings_are_cleaned_as_clifpy_does():   # #8
    med = pd.DataFrame([_med(0.1, "norepinephrine", 0.1, unit="ug/kg/min"),
                        _med(0.2, "norepinephrine", 0.1, unit="MCG/KG/MINUTE"),
                        _med(0.3, "vasopressin", 2.4, unit="Units/Hr"),
                        _med(0.4, "vasopressin", 0.04, unit="u/min"),
                        _med(0.5, "phenylephrine", 50, unit="mcg/min")])            # needs a weight (none here)
    ev, counts, _ = pressor_events(med)
    assert counts["records_unsupported_unit"] == 0 and counts["records_no_weight"] == 1
    assert counts["unit_drop_share_by_drug"]["phenylephrine"] == 1
    assert ev.loc[ev["med_category"] == "vasopressin", "rate_value"].tolist() == pytest.approx([0.04, 0.04])


def _weights(rows):
    vitals = pd.DataFrame([{"encounter_id": hid, "recorded_dttm": hours(h), "vital_category": "weight_kg",
                            "vital_value": kg} for hid, h, kg in rows])
    return clean_weights(vitals)


def test_doses_without_kg_are_converted_with_the_latest_weight():   # study decision 2026-12-10 (F)
    weights, wcounts = _weights([("A", -5, 70), ("A", 0.25, 500), ("A", 1.0, 100), ("B", 3.0, 50)])
    assert wcounts == {"weight_records": 4, "weight_out_of_range": 1}          # 500 kg is not used
    med = pd.DataFrame([
        _med(0.5, "norepinephrine", 7, unit="mcg/min"),                       # 7 / 70 kg = 0.1
        _med(2.0, "norepinephrine", 10, unit="mcg/min"),                      # latest weight 100 kg -> 0.1
        _med(0.5, "phenylephrine", 0.5, unit="mg/hr", hid="B"),               # 500/60 mcg/min, first weight 50 kg
        _med(0.6, "vasopressin", 0.0005, unit="units/kg/min", hid="B"),       # x 50 kg = 0.025 units/min
        _med(0.7, "vasopressin", 40, unit="milliunits/min", hid="B"),         # 0.04 units/min, no weight needed
        _med(0.8, "norepinephrine", 0.1, unit="mcg/kg/hr", hid="B"),          # 0.1 / 60
        _med(0.9, "norepinephrine", 5, unit="mL/hr", hid="B"),                # volume: unsupported
        _med(1.0, "norepinephrine", 7, unit="mcg/min", hid="C"),              # no weight at all: dropped
    ])
    ev, counts, _ = pressor_events(med, weights)
    r = ev.set_index(["encounter_id", "med_category", "admin_dttm"])["rate_value"]
    assert r[("A", "norepinephrine", hours(0.5))] == pytest.approx(0.1)
    assert r[("A", "norepinephrine", hours(2.0))] == pytest.approx(0.1)
    assert r[("B", "phenylephrine", hours(0.5))] == pytest.approx(500 / 60 / 50)
    assert r[("B", "vasopressin", hours(0.6))] == pytest.approx(0.025)
    assert r[("B", "vasopressin", hours(0.7))] == pytest.approx(0.04)
    assert r[("B", "norepinephrine", hours(0.8))] == pytest.approx(0.1 / 60)
    assert counts["records_converted_with_weight"] == 4 and counts["records_no_weight"] == 1
    assert counts["records_unsupported_unit"] == 1 and "C" not in set(ev["encounter_id"])


def test_negative_doses_and_records_without_a_time_are_dropped():
    med = pd.DataFrame([_med(0.1, "norepinephrine", -0.1), _med(0.2, "norepinephrine", 0.1)])
    med.loc[1, "admin_dttm"] = pd.NaT
    ev, counts, _ = pressor_events(med)
    assert ev.empty and counts["records_no_time"] == 1 and counts["records_above_cap_or_missing"] == 1


def test_icu_rows_without_a_time_are_ignored():
    adt = pd.DataFrame({"encounter_id": ["A", "A", "B"], "location_category": ["icu"] * 3,
                        "in_dttm": [pd.NaT, hours(2), pd.NaT]})
    out = icu_admission(adt)
    assert out["encounter_id"].tolist() == ["A"] and out.iloc[0]["icu_admission_dttm"] == hours(2)


def _events(rows):
    return pd.DataFrame(rows, columns=["encounter_id", "med_category", "admin_dttm", "rate_value"])


COHORT = pd.DataFrame({"encounter_id": ["A", "B"], "discharge_dttm": [hours(3.5), hours(80)]})


def test_nee_formula_carry_forward_and_discharge():
    ev = _events([("A", "norepinephrine", hours(0.2), 0.1), ("A", "vasopressin", hours(0.2), 0.04),
                  ("A", "phenylephrine", hours(0.2), 1.0), ("A", "dopamine", hours(0.2), 5.0)])
    nee, counts = hourly_nee(COHORT, ICU, ev, 72)
    a = nee[nee["encounter_id"] == "A"].set_index("hour_bin")["nee"]
    assert a[0] == 0                                           # rates start after hour 0 began
    assert a[1] == pytest.approx(0.1 + 0.04 * 2.5 + 1.0 / 10 + 5.0 / 100)
    assert a[3] == a[1] and np.isnan(a[4])                     # carried forward; missing after discharge


def test_each_patient_gets_their_own_rates_whatever_the_row_order():   # known issue #1
    ev = _events([("B", "norepinephrine", hours(5.5), 0.3), ("A", "norepinephrine", hours(0.5), 0.1)])
    nee, _ = hourly_nee(COHORT, ICU, ev.iloc[::-1], 72)
    n = nee.set_index(["encounter_id", "hour_bin"])["nee"]
    assert n[("A", 2)] == pytest.approx(0.1) and n[("B", 2)] == pytest.approx(0.3) and n[("B", 0)] == 0


def test_optional_carry_forward_cap():   # open question C
    ev = _events([("B", "norepinephrine", hours(5.2), 0.1)])
    capped, _ = hourly_nee(COHORT, ICU, ev, 72, max_carry_forward_h=2)
    b = capped[capped["encounter_id"] == "B"].set_index("hour_bin")["nee"]
    assert b[2] == pytest.approx(0.1) and b[3] == 0             # 1.8 h old: kept; 2.8 h old: 0
    ages = carry_forward_ages(COHORT, ICU, ev, 72)
    assert ages["age_h"].min() == pytest.approx(0.8)


def test_weights_charted_at_the_same_time_are_averaged_whatever_the_row_order():
    from utils.hemodynamics import lookup_weight
    ev = pd.DataFrame({"encounter_id": ["A", "A"], "admin_dttm": [hours(3), hours(0)]})
    w = pd.DataFrame({"encounter_id": ["A"] * 3, "recorded_dttm": [hours(1), hours(1), hours(2)],
                      "weight_kg": [70.0, 90.0, 85.0]})                    # invented: two weights at 1 h
    for order in ([0, 1, 2], [1, 0, 2], [2, 1, 0]):
        got = lookup_weight(ev, w.iloc[order].reset_index(drop=True))
        assert got.tolist() == [85.0, 80.0]   # 3 h: latest before = 85; 0 h: none before, so the first = (70 + 90) / 2
