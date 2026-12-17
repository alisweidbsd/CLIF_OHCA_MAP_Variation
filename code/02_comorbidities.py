import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="02 · Comorbidities")

with app.setup:
    import marimo as mo

    from utils.charlson import POA_WARN_SHARE, comorbidities, poa_recorded_share
    from utils.clif_io import REQUIRED_COLUMNS, connect, read_encounter_table, read_intermediate, write_intermediate
    from utils.config import load_config
    from utils.outputs import stop_note, synthetic_banner


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 02 · Comorbidities: Charlson score and six extra flags

    **Purpose.** Score every cohort encounter with the Charlson Comorbidity Index (Quan et al.
    2005 ICD-10-CM / ICD-9-CM maps, implemented by hand as in the original analysis; known issue #3) <!-- citation year, not a count -->
    and flag hypertension, diabetes, hyperlipidemia, coronary artery disease, atrial fibrillation
    and heart failure for Table 1. An encounter with no matching code scores 0.

    **Present on admission only** (study decision 2026-12-10): only codes with `poa_present = 1`
    count, from every hospitalization of the encounter. A condition that arose during the stay is
    therefore not a baseline comorbidity. This matters most for the landmark Cox models (07), where
    the Charlson score is a covariate. The original analysis used every discharge code.

    A warning is shown when fewer than half of the cohort's diagnosis codes have `poa_present`
    filled in: the scores would then be too low, so tell the coordinating center.

    **Inputs.** `intermediate/cohort.parquet`, `encounter_map.parquet` (01); CLIF `hospital_diagnosis`.

    **Outputs.** `intermediate/comorbidities.parquet` only (**local, never shared**); the shared
    summaries are in Table 1 (04a).
    """)
    return


@app.cell
def _():
    cfg = load_config()
    con = connect()
    synthetic_banner(cfg)
    return cfg, con


@app.cell
def _(cfg, con):
    _cohort = read_intermediate(cfg, "cohort")
    _dx = read_encounter_table(cfg, "hospital_diagnosis", REQUIRED_COLUMNS["hospital_diagnosis"],
                               read_intermediate(cfg, "encounter_map"), con=con)
    como = comorbidities(_dx, _cohort["encounter_id"])
    assert len(como) == _cohort["encounter_id"].nunique(), "one row per cohort encounter expected"
    _ = write_intermediate(cfg, como, "comorbidities")
    print(f"02: comorbidities scored for the cohort ({como.shape[1] - 1} columns)")
    # Shown here only (a share, never written): is poa_present filled in?
    _share = poa_recorded_share(_dx)
    poa_note = (stop_note(f"**Check before sharing:** only {_share:.0%} of the cohort's ICD diagnosis codes have "
                          "poa_present filled in. Comorbidities count only when present on admission, so the "
                          "Charlson scores will be too low. Tell the coordinating center.")
                if _share is not None and _share < POA_WARN_SHARE else mo.md(""))
    poa_note
    return


if __name__ == "__main__":
    app.run()
