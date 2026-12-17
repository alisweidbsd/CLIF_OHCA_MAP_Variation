"""Coordinating-center pooling of the 07b hazard ratios (invented site tables; BCG = published data)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from utils import pooling

# BCG vaccine trials (Colditz et al. 1994; metafor's dat.bcg): tpos, tneg, cpos, cneg.
BCG = [(4, 119, 11, 128), (6, 300, 29, 274), (3, 228, 11, 209), (62, 13536, 248, 12619), (33, 5036, 47, 5761),
       (180, 1361, 372, 1079), (8, 2537, 10, 619), (505, 87886, 499, 87892), (29, 7470, 45, 7232),
       (17, 1699, 65, 1600), (186, 50448, 141, 27197), (5, 2493, 3, 2338), (27, 16886, 29, 17825)]
KEYS = ["Landmark (h)", "Exposure", "Unit"]


def test_reml_matches_the_published_bcg_meta_analysis():
    a, b, c, d = (np.array(x, float) for x in zip(*BCG))
    y = np.log((a / (a + b)) / (c / (c + d)))
    v = 1 / a - 1 / (a + b) + 1 / c - 1 / (c + d)
    m = pooling.meta_analysis(y, np.sqrt(v))
    assert m["tau2"] == pytest.approx(0.3132, abs=2e-3)       # metafor rma(method = "REML")
    assert m["est"] == pytest.approx(-0.7145, abs=2e-3)
    assert m["lo"] < m["est"] < m["hi"] and m["pi_lo"] < m["lo"]


def test_identical_sites_give_no_heterogeneity_and_the_floored_hk_interval():
    m = pooling.meta_analysis([0.3, 0.3, 0.3], [0.1, 0.1, 0.1])
    assert m["tau2"] == 0 and m["i2"] == 0
    assert (m["hi"] - m["lo"]) / 2 == pytest.approx(stats.t.ppf(0.975, 2) * 0.1 / np.sqrt(3))


def _07b(hr=0.8, se=0.15, patients="1,000", deaths="150", unit="per 10 mmHg higher"):
    lo, hi = round(hr * np.exp(-1.959964 * se), 3), round(hr * np.exp(1.959964 * se), 3)
    return pd.DataFrame({"Landmark (h)": [24, 72], "Exposure": ["Mean MAP (0–24 h)", "Mean NEE (0–72 h)"],
                         "Unit": [unit, "per 0.1 mcg/kg/min higher"], "Patients": [patients, "500"],
                         "Deaths": [deaths, "60"], "HR": [hr, np.nan], "95% CI low": [lo, np.nan],
                         "95% CI high": [hi, np.nan], "Adjusted for": ["age, sex", np.nan],
                         "Note": ["exploratory association", "not fitted: needs >= 50 deaths"]})


def test_site_rows_give_the_log_hr_and_se_back_and_drop_models_not_fitted():
    rows = pooling.meta_rows({"A": {"07b": _07b()}}, "07b", KEYS, "HR")
    assert len(rows) == 1 and rows.iloc[0]["log_hr"] == pytest.approx(np.log(0.8))
    assert rows.iloc[0]["se"] == pytest.approx(0.15, abs=2e-3)


def test_full_precision_log_hr_and_se_are_used_when_a_site_sent_them():
    t = _07b(hr=1.002, se=0.001).assign(**{"log HR": [0.0021, np.nan], "SE of log HR": [0.00104, np.nan]})
    rows = pooling.meta_rows({"A": {"07b": t}}, "07b", KEYS, "HR")
    assert rows.iloc[0]["log_hr"] == 0.0021 and rows.iloc[0]["se"] == 0.00104   # not the rounded CI's


def test_pooling_needs_two_sites_with_the_same_unit_and_never_sums_a_hidden_count():
    sites = {"A": {"07b": _07b()}, "B": {"07b": _07b(patients="—")}, "C": {"07b": _07b(unit="per 5 mmHg higher")}}
    pooled = pooling.pool_hrs(pooling.meta_rows(sites, "07b", KEYS, "HR"), KEYS, min_sites=2)
    assert len(pooled) == 1
    row = pooled.iloc[0]
    assert row["Sites"] == 2 and row["Pooled HR"] == pytest.approx(0.8, abs=1e-3)
    assert pd.isna(row["Patients"]) and row["Deaths"] == 300


def test_site_files_are_found_by_code_in_any_layout(tmp_path):
    (tmp_path / "00-07_main_study").mkdir()
    _07b().to_csv(tmp_path / "00-07_main_study" / "SITE_07b_cox_hazard_ratios.csv", index=False)
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "notes.csv", index=False)
    assert set(pooling.load_site(tmp_path)) == {"07b"}
    assert pooling.to_number("1,234") == 1234 and np.isnan(pooling.to_number("—"))


def test_a_site_folder_with_two_prefixes_is_not_pooled(tmp_path):   # buddy test 2026-12-12
    (tmp_path / "00-07_main_study").mkdir()
    _07b().to_csv(tmp_path / "00-07_main_study" / "UC_07b_cox_hazard_ratios.csv", index=False)
    _07b().to_csv(tmp_path / "00-07_main_study" / "SITE_07b_cox_hazard_ratios.csv", index=False)   # an older run
    with pytest.raises(ValueError, match="2 site prefixes"):
        pooling.load_site(tmp_path)


def test_the_inventory_shows_each_sites_time_zero():
    t01b = pd.DataFrame({"Step": ["All", "FINAL"], "Encounters": ["400", "120"]})

    def t01d(rule):
        return pd.DataFrame({"Measure": ["Time zero", "ICU admission rule"], "Patients": ["", ""],
                             "Value": [f"{rule}: the first ADT in_dttm ...", "none"]})

    sites = {"SITEA": {"01b": t01b, "01d": t01d("ED arrival")},
             "SITEB": {"01b": t01b, "01d": t01d("ICU admission")},
             "SITEC": {"01b": t01b}}                      # a kit older than 2026-12-11
    inv = pooling.inventory(sites, ["01b", "01d"])
    tz = inv.set_index("Site")["Time zero (01d)"].str.split(":").str[0].to_dict()
    assert tz == {"SITEA": "ED arrival", "SITEB": "ICU admission", "SITEC": "—"}
    assert inv.set_index("Site").loc["SITEC", "01d"] == "—" and inv.set_index("Site").loc["SITEA", "Cohort (01b)"] == 120
    with pytest.raises(ValueError, match="different time zeros"):        # never pooled together
        pooling.check_same_time_zero(inv)
    pooling.check_same_time_zero(inv[inv["Site"] == "SITEA"])          # one rule: fine
    lookback = {"SITEA": {"01d": t01d("ED arrival")}, "SITED": {"01d": t01d("ED arrival").replace(
        {"ED arrival: the first ADT in_dttm ...": "ED arrival: the first ADT in_dttm ..., or a vital sign"})}}
    with pytest.raises(ValueError):                                     # with and without the vital-sign rule
        pooling.check_same_time_zero(pooling.inventory(lookback, ["01d"]))
