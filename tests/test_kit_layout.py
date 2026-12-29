"""The kit's files: every notebook is there and valid, the audit reads bundles and figures, and nothing
patient-level or site-specific can enter the share bundle."""

import importlib.util
import re

import pytest

from utils.config import PROJECT_ROOT

NOTEBOOKS = ["00_data_checks", "01_cohort", "02_comorbidities", "03_map_nee", "04_table1", "05_survival",
             "06_hourly_summaries", "07_cox_landmark", "08_severity_characteristics", "09_hemodynamic_course",
             "D1_data_quality_checks"]


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("nb", NOTEBOOKS)
def test_notebooks_exist_and_say_what_they_write(nb):
    text = (PROJECT_ROOT / "code" / f"{nb}.py").read_text(encoding="utf-8")
    assert "app = marimo.App(" in text and "**Purpose.**" in text and "**Inputs.**" in text


def test_audit_expands_a_site_bundle_and_reads_figure_text(tmp_path):
    d2 = _module(PROJECT_ROOT / "code" / "D2_disclosure_audit.py", "d2")
    bundle = tmp_path / "SITE"
    for f in ("00-07_main_study", "D1_data_quality"):
        (bundle / f).mkdir(parents=True)
        (bundle / f / "X_00z_t.csv").write_text("Step,Patients\nA,20\n")
    assert d2.expand([bundle]) == [bundle / "00-07_main_study", bundle / "D1_data_quality"]
    svg = tmp_path / "X_07e_fig.svg"
    svg.write_text("<svg><text>n=7</text><text>n = 1,234</text><text>patients 12, deaths 3</text>"
                   "<text>7 (3.5%)</text><text>4</text></svg>")
    assert d2.figure_counts(svg) == ["n=7", "deaths 3", "7 (3.5%)"]          # a bare 4 may be an axis tick
    table_fig = tmp_path / "X_06f_fig.svg"                                    # a table figure: bare cells are counts
    table_fig.write_text("<svg><text>Home</text><text>1,096</text><text>7</text><text>49.0</text></svg>")
    assert d2.figure_counts(table_fig) == ["7"]


def test_audit_flags_files_the_latest_run_did_not_write(tmp_path):
    d2 = _module(PROJECT_ROOT / "code" / "D2_disclosure_audit.py", "d2")
    (tmp_path / "X_run_manifest.json").write_text('{"07_cox_landmark": {"files": ["X_07a_t.csv"]}}')
    for name in ("X_07a_t.csv", "X_05d_old.csv", "X_tables.html", "notes.txt"):
        (tmp_path / name).write_text("x")
    found = d2.unexpected_files(tmp_path)
    assert len(found) == 2 and found[0].startswith("notes.txt") and "X_05d_old.csv" in found[1]


def _manifest(folder, d2, files):
    """A complete run's manifest for one part folder: every notebook of the part, these files under the first."""
    import json
    nbs = d2.EXPECTED_NOTEBOOKS[folder.name]
    entries = {nb: {"files": list(files) if i == 0 else []} for i, nb in enumerate(nbs)}
    (folder / "X_run_manifest.json").write_text(json.dumps(entries))


def _site_bundle(root, nested, d2=None):   # invented numbers; the layout a site's zip unpacks to
    d2 = d2 or _module(PROJECT_ROOT / "code" / "D2_disclosure_audit.py", "d2")
    top = root / "SITE" / "final_no_phi" if nested else root / "SITE"
    for part in ("00-07_main_study", "D1_data_quality"):
        (top / part).mkdir(parents=True)
        csv = f"X_{'00z' if part[0] == '0' else 'D1z'}_t.csv"
        (top / part / csv).write_text("Step,Patients\nA,20\nB,30\n")
        _manifest(top / part, d2, [csv])
    (top / "README_outputs.md").write_text("guide")
    return root / "SITE", top


@pytest.mark.parametrize("nested", [False, True])
def test_audit_reads_every_part_and_fails_on_files_outside_them(tmp_path, nested, capsys):
    d2 = _module(PROJECT_ROOT / "code" / "D2_disclosure_audit.py", "d2")
    site, top = _site_bundle(tmp_path, nested, d2)
    (top / ".DS_Store").write_bytes(b"\0")                        # Finder's file: a note, not a failure
    (site / "__MACOSX").mkdir(exist_ok=True)
    (site / "__MACOSX" / "._X_00z_t.csv").write_bytes(b"\0")
    assert d2.main([site]) == 0 and "operating-system file" in capsys.readouterr().out
    assert d2.expand([site]) == [top / "00-07_main_study", top / "D1_data_quality"]
    (top / "X_05a_extra.csv").write_text("Step,Patients\nA,20\n")   # a CSV beside the parts, not in one
    (site / "cohort.parquet").write_bytes(b"PAR1")
    assert d2.expand([site]) == [top / "00-07_main_study", top / "D1_data_quality"]   # still both parts
    assert d2.stray_files([site], d2.expand([site]))[1] == sorted([site / "cohort.parquet", top / "X_05a_extra.csv"])
    assert d2.main([site]) == 1 and "2 file(s) outside the part folders" in capsys.readouterr().out


@pytest.mark.parametrize("nested", [False, True])
def test_audit_still_catches_a_small_count_in_any_layout(tmp_path, nested, capsys):   # invented numbers
    d2 = _module(PROJECT_ROOT / "code" / "D2_disclosure_audit.py", "d2")
    site, top = _site_bundle(tmp_path, nested, d2)
    (top / "D1_data_quality" / "X_D1z_t.csv").write_text("Step,Patients\nA,20\nB,7\n")
    assert d2.main([site]) == 1
    out = capsys.readouterr().out
    assert "1 shown count(s) of 1-10" in out and "B,7" not in out and "\n  [X_D1z_t] " in out


def test_audit_fails_on_an_incomplete_run_or_two_site_prefixes(tmp_path, capsys):   # PHI audit 2026-12-12
    d2 = _module(PROJECT_ROOT / "code" / "D2_disclosure_audit.py", "d2")
    site, top = _site_bundle(tmp_path, False, d2)
    main = top / "00-07_main_study"
    assert d2.main([site]) == 0
    capsys.readouterr()
    _manifest(main, d2, ["X_00z_t.csv", "X_05b_gone.csv"])          # a listed file deleted by hand
    assert d2.main([site]) == 1 and "missing (e.g. X_05b_gone.csv)" in capsys.readouterr().out
    import json
    entries = {"00_data_checks": {"files": ["X_00z_t.csv"]}}          # the run stopped after notebook 00
    (main / "X_run_manifest.json").write_text(json.dumps(entries))
    assert d2.main([site]) == 1 and "incomplete run" in capsys.readouterr().out
    _manifest(main, d2, ["X_00z_t.csv"])
    (main / "OLD_05b_km_table.csv").write_text("Step,Patients\nA,20\n")   # an older run under another site name
    assert d2.main([site]) == 1 and "2 site prefixes" in capsys.readouterr().out
    (main / "OLD_05b_km_table.csv").unlink()
    (main / "X_run_manifest.json").unlink()
    assert d2.main([site]) == 1 and "no run manifest" in capsys.readouterr().out
    _manifest(main, d2, ["X_00z_t.csv"])
    import shutil
    shutil.rmtree(top / "D1_data_quality")                             # the run stopped before D1
    assert d2.main([site]) == 1 and "has no D1_data_quality/ part folder" in capsys.readouterr().out
    assert d2.main([main]) == 0                                         # a part folder audited on its own


def test_audit_checks_the_tables_the_way_the_run_protected_them(tmp_path, capsys):   # user decision 2026-12-28
    import json

    import pandas as pd

    from utils.tables import disposition_shared
    d2 = _module(PROJECT_ROOT / "code" / "D2_disclosure_audit.py", "d2")
    main, d1 = tmp_path / "00-07_main_study", tmp_path / "D1_data_quality"
    for folder in (main, d1):
        folder.mkdir()
    # Invented: 400 patients, 5 of them without a MAP hour in 0-72 h. Neither table alone gives the 5; side by side they
    # do (06c's total 400 - 05f's 395).
    (main / "X_05f_analysis_subset_flow.csv").write_text(
        "Step,Patients\nFinal analytic cohort,—\n  excluded: no MAP value in 0–72 h after time zero,—\n"
        "  excluded: invalid survival time,0\nMAP/NEE/survival analysis subset,395\n", encoding="utf-8")
    disposition_shared(pd.Series(["Expired"] * 150 + ["Home"] * 250)).to_csv(main / "X_06c_discharge_disposition.csv", index=False)
    (d1 / "X_D1z_t.csv").write_text("Step,Patients\nA,20\nB,30\n")

    def audit(first, later, in_d1):
        """The audit after a run with this setting in notebook 00, in the later ones and in D1 (None: a kit from before
        the setting, whose manifest does not name it)."""
        for folder, values in ((main, [first] + [later] * 8), (d1, [in_d1])):
            nbs = d2.EXPECTED_NOTEBOOKS[folder.name]
            assert len(nbs) == len(values)
            (folder / "X_run_manifest.json").write_text(json.dumps({
                nb: {"files": [], "settings": {} if v is None else {"protect_across_tables": v, "landmark_hours": [24, 72]}}
                for nb, v in zip(nbs, values)} | {nbs[0]: {
                    "files": [f.name for f in folder.glob("*.csv")],
                    "settings": {} if first is None else {"protect_across_tables": values[0]}}}))
        return d2.main([tmp_path]), capsys.readouterr().out

    code, out = audit(False, False, False)
    assert code == 0 and out.count("no shown or derivable counts of 1-10 (each table by itself)") == 2
    for setting in (True, None):                                       # older kits always protected them all together
        code, out = audit(setting, setting, setting)
        assert code == 1 and "[grid]" in out and "audited with the 2 main-study tables" in out
    different = "different protect_across_tables settings"
    code, out = audit(False, True, True)                               # changed half-way through the run
    assert code == 1 and different in out and "[grid]" in out          # ... and read the strict way
    code, out = audit(False, False, True)                              # changed before D1 only
    assert code == 1 and different in out


def test_audit_fails_on_identifier_columns_and_dates_but_not_years(tmp_path):
    d2 = _module(PROJECT_ROOT / "code" / "D2_disclosure_audit.py", "d2")
    import pandas as pd
    years = pd.DataFrame({"Measure": ["First ICU admission (year, site time)", "Hospitalizations admitted in 2021"],
                          "Value": ["2019", "1,200"]})
    assert d2.identifier_problems("X_00d_t", years) == []
    months = years.assign(Value=["2019-03", "1,200"])
    assert len(d2.identifier_problems("X_00d_t", months)) == 1
    assert "2019-03" not in d2.identifier_problems("X_00d_t", months)[0]      # where, never the value
    dated = pd.DataFrame({"hospitalization_id": ["a"], "admission_dttm": ["x"], "Note": ["seen 03/14/2021"]})
    found = d2.identifier_problems("X_99z_t", dated)
    assert len(found) == 2 and "hospitalization_id" in found[0] and "admission_dttm" in found[0]


def test_audit_expects_every_notebook_that_writes_shared_files():
    d2 = _module(PROJECT_ROOT / "code" / "D2_disclosure_audit.py", "d2")
    writers = sorted(re.search(r'update_manifest\(cfg, "([^"]+)"', (PROJECT_ROOT / "code" / f"{nb}.py")
                               .read_text(encoding="utf-8")).group(1)
                     for nb in NOTEBOOKS if "update_manifest(cfg" in (PROJECT_ROOT / "code" / f"{nb}.py").read_text(encoding="utf-8"))
    assert sorted(nb for nbs in d2.EXPECTED_NOTEBOOKS.values() for nb in nbs) == writers


def test_a_full_run_moves_files_of_another_site_prefix_out_of_the_shared_folder(tmp_path):
    from utils.outputs import clear_previous_run
    final = tmp_path / "final_no_phi"
    for part in ("00-07_main_study", "D1_data_quality"):
        (final / part).mkdir(parents=True)
        (final / part / "UC_05b_outcome_status.csv").write_text("x")
    (final / "00-07_main_study" / "SITE_05b_km_table.csv").write_text("x")    # the placeholder name, earlier
    (final / "00-07_main_study" / ".DS_Store").write_bytes(b"\0")
    deleted, moved = clear_previous_run(final, "UC", ["00-07_main_study", "D1_data_quality"], stamp="T")
    assert deleted == 2 and [p.name for p in moved] == ["SITE_05b_km_table.csv"]
    assert moved[0] == tmp_path / "previous_runs" / "T" / "00-07_main_study" / "SITE_05b_km_table.csv"
    assert sorted(p.name for p in (final / "00-07_main_study").iterdir()) == [".DS_Store"]


def test_share_bundle_count_check_finds_pasted_counts_only(tmp_path):   # invented numbers
    bundle = _module(PROJECT_ROOT / "make_share_bundle.py", "bundle")
    shared = tmp_path / "final_no_phi" / "part"
    shared.mkdir(parents=True)
    (shared / "S_01b_funnel.csv").write_text('Step,Encounters\nA,"4,321"\nB,"8,765"\nC,"9,876"\n')
    real = bundle.real_counts([tmp_path / "final_no_phi"])
    assert real == {"4321", "8765", "9876"}
    pasted = 'x = 4321\ncell = "8,765"\n'
    assert len(bundle.count_hits("tests/test_x.py", pasted, real)) == 2      # bare and comma-written counts
    harmless = ("sha256:ab4321cd  pkg-8765.tar.gz  v9876.1  2026-04-21  file_4321  I4321\n"
                "Smith 9876 <!-- citation year, not a count -->\n")
    assert bundle.count_hits("README.md", harmless, real) == []
    assert bundle.count_hits("uv.lock", pasted, real) == []                   # generated lockfile: skipped
    assert "4321" not in bundle.count_hits("tests/test_x.py", pasted, real)[0]   # where, never the number


def test_share_bundle_allow_list_leaves_out_data_and_site_files():
    text = (PROJECT_ROOT / "make_share_bundle.py").read_text(encoding="utf-8")
    include = re.search(r"INCLUDE = \[(.*?)\]", text, re.S).group(1)
    for never in ("config/config.json", "output/", "__marimo__", ".parquet", "site_outputs/*"):
        assert never not in include.replace("site_outputs/README.md", "")
