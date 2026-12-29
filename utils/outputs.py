"""Writing shareable (aggregate-only) outputs.

CLIF small-cell rule: every count that leaves a site must be 0 or >= 11 (more than 10 patients per
cell; a stricter site or DUA rule wins).

One mark for every hidden cell (project rule since 2026-11-05, docs known_issues #14): a count of
1-10, a statistic computed from fewer than 11 patients, and a cell hidden only so that a small count
cannot be worked out from the others all show the same em dash "—". Two different marks would tell
a reader which hidden cells are 11 or more, and so narrow the range of the small ones.

write_table() re-checks every table before writing and refuses a table that still shows a count of
1-10. write_tables() first runs complementary suppression (utils/disclosure_specs.py) over each
table by itself or, with the setting protect_across_tables, over all shared tables together. Figures
are drawn from the protected tables, never from raw counts.
"""

from __future__ import annotations

import json
import platform
import re
from datetime import datetime
from html import escape
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from utils import theme
from utils.config import StudyConfig

MIN_CELL = 11
HIDDEN = "—"   # the one mark for every hidden cell
HIDDEN_NOTE = "— = hidden: fewer than 11 patients, or hidden so that a count under 11 cannot be worked out"


def is_small(n) -> bool:
    return n is not None and pd.notna(n) and 0 < n < MIN_CELL


# ---------------------------------------------------------------------------
# Number formatting
# ---------------------------------------------------------------------------

def fmt_count(n) -> str:
    """'1,234', '0', or the hidden mark for 1-10. Missing -> '' (not applicable)."""
    if n is None or pd.isna(n):
        return ""
    return HIDDEN if is_small(n) else f"{int(n):,}"


def fmt_n_pct(n, denom, digits: int = 1) -> str:
    """'n (p%)' with the hidden mark for n = 1-10 (the % would reveal it, so it goes too)."""
    if is_small(n):
        return HIDDEN
    if not denom:
        return f"{int(n):,}"          # 0 of 0: no % (an '(—)' would look hidden; buddy test 2026-12-12)
    return f"{int(n):,} ({100 * n / denom:.{digits}f}%)"


def fmt_median_iqr(values, digits: int = 1) -> str:
    v = pd.Series(values).dropna()
    if len(v) == 0:
        return ""
    if len(v) < MIN_CELL:
        return HIDDEN
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return f"{med:.{digits}f} [{q1:.{digits}f}–{q3:.{digits}f}]"


def fmt_p(p) -> str:
    if p is None or pd.isna(p):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------------------
# Safety check + writers
# ---------------------------------------------------------------------------

# Columns whose numbers are counts of patients, events or records (checked for 1-10 even without "n (%)").
_COUNT_NAME = re.compile(r"(^n$|^n_|_n$|^n\b|\bn$|count|patients|at_risk|at risk|events|encounters|deaths|died"
                         r"|survivors|records|^readings|^rows$|patient.hours|^excluded$|^kept$)", re.I)
_LEADING_INT = re.compile(r"^\s*(\d[\d,]*)\s*(\(|$)")


def small_cell_violations(df: pd.DataFrame) -> list[str]:
    """List of 'column: value' cells that look like a 1-10 count."""
    bad = []
    for col in df.columns:
        count_like = bool(_COUNT_NAME.search(str(col)))
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            if count_like:
                hits = s[(s >= 1) & (s < MIN_CELL) & (s == s.round())]
                bad += [f"{col}: {v}" for v in hits.head(3)]
            continue
        for v in s.dropna().astype(str):
            m = _LEADING_INT.match(v)
            if m and (m.group(2) == "(" or count_like):
                n = int(m.group(1).replace(",", ""))
                if 1 <= n < MIN_CELL:
                    bad.append(f"{col}: {v}")
    return bad


def violation_columns(bad: list[str]) -> list[str]:
    """The column names of small_cell_violations() hits, without their values (for messages a site
    may paste into an e-mail)."""
    return sorted({b.split(": ", 1)[0] for b in bad})


ID_COLUMN_NAMES = ("patient_id", "hospitalization_id", "hospitalization_joined_id", "encounter_id")


def write_table(cfg: StudyConfig, df: pd.DataFrame, name: str) -> Path:
    ids = [c for c in df.columns if str(c).strip().lower() in ID_COLUMN_NAMES]
    if ids:
        raise ValueError(f"Refusing to write {name}: identifier column(s) {ids} must never be shared")
    bad = small_cell_violations(df)
    if bad:
        raise ValueError(f"Refusing to write {name}: a count of 1-10 is shown in column(s) {violation_columns(bad)}")
    path = cfg.final_dir / f"{cfg.file_prefix}_{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def published_tables(cfg: StudyConfig, before: str | None = None, part: str = "main") -> dict[str, pd.DataFrame]:
    """Shared CSV tables this site has already written for one part (name without the site prefix
    -> table, read back exactly as a reader sees them). before='05': only notebooks 00-04, i.e.
    the ones that run earlier (run_all.py order), so re-running one notebook gives the same result."""
    folder = cfg.for_part(part).final_dir
    out = {}
    for f in sorted(folder.glob(f"{cfg.file_prefix}_*.csv")):
        name = f.stem.removeprefix(f"{cfg.file_prefix}_")
        if before is None or name[:2] < before:
            out[name] = pd.read_csv(f, keep_default_na=True, encoding="utf-8")
    return out


def protect_tables(tables: dict[str, pd.DataFrame], public: dict | None = None,
                   context: dict[str, pd.DataFrame] | None = None, *, across_tables: bool) -> dict[str, pd.DataFrame]:
    """Complementary suppression over one notebook's tables (name -> table, names as written,
    e.g. '04a_table1_by_survival'). across_tables (the setting protect_across_tables):
      False - each table by itself (disclosure_specs.table_units); context and the counts in public are numbers of
              other tables and are not used;
      True  - this notebook's tables together with context, the tables already shared (published_tables()); they are
              fixed, so only this notebook's cells are hidden. public: extra known numbers (e.g. landmark hours).
    Use the returned tables for the files AND for any figure drawn from them."""
    from utils.disclosure_specs import protect_tables as _protect
    from utils.disclosure_specs import table_units

    if across_tables:
        return _protect(tables, public, context)
    settings = {k: v for k, v in (public or {}).items() if k == "landmark_hours"}     # a study setting, not a count
    protected = {}
    for unit in table_units(tables):
        protected |= _protect(unit, settings)
    return {name: protected[name] for name in tables}


def protect_side_by_side(name: str, table: pd.DataFrame, other_name: str, other: pd.DataFrame | None,
                         landmark_hours) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Two protected tables as ONE figure shows them (09o: 09n's counts 'of' 07b's): protected together whatever
    the setting protect_across_tables, because a reader of the figure sees both ('700 of 706' gives the 6 left out).
    Only cells of `table` are hidden (`other` is already shared); if that is not enough, the figure goes without
    `other` (None). Returns (table, other) for the figure; the shared tables stay as they are."""
    if other is None:
        return table, None
    try:
        return protect_tables({name: table}, {"landmark_hours": landmark_hours}, {other_name: other},
                              across_tables=True)[name], other
    except ValueError:
        return table, None


def write_tables(cfg: StudyConfig, tables: dict[str, pd.DataFrame], public: dict | None = None,
                 context: dict[str, pd.DataFrame] | None = None) -> tuple[dict[str, pd.DataFrame], list[Path]]:
    """protect_tables() with the study's setting, then write_table() for each table. Returns (protected tables, paths)."""
    protected = protect_tables(tables, public, context, across_tables=cfg.protect_across_tables)
    return protected, [write_table(cfg, df, name) for name, df in protected.items()]


def save_figure(cfg: StudyConfig, fig, name: str) -> list[Path]:
    """Save a matplotlib figure as SVG (text kept as text) and PNG; returns both paths.
    Synthetic runs get a red banner across the top so the figure cannot pass as a result."""
    import matplotlib.pyplot as plt

    if cfg.is_synthetic:
        # Above the figure's top edge (va="bottom"), so it never covers a title; bbox_inches="tight" keeps it.
        fig.text(0.5, 1.005, "SYNTHETIC DATA · stand-in cohort · NOT STUDY RESULTS", ha="center", va="bottom",
                 fontsize=9, fontweight="bold", color="white",
                 bbox={"boxstyle": "square,pad=0.3", "facecolor": "#C00000", "edgecolor": "none"})
    out = []
    for ext in ("svg", "png"):
        path = cfg.final_dir / f"{cfg.file_prefix}_{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", metadata={"Date": None} if ext == "svg" else None)
        out.append(path)
    plt.close(fig)
    return out


def update_manifest(cfg: StudyConfig, notebook: str, written: list[Path]) -> Path:
    """Record what produced each shared file (versions + settings, no data paths)."""
    path = cfg.final_dir / f"{cfg.file_prefix}_run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    manifest[notebook] = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("clifpy", "duckdb", "lifelines", "matplotlib", "pandas")},
        "clif_version": "2.1",
        "settings": cfg.public_settings(),
        "synthetic_data": cfg.is_synthetic,
        "files": sorted(p.name for p in written),
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


OS_FILES = {".ds_store", "thumbs.db", "desktop.ini"}


def clear_previous_run(final_root: Path, prefix: str, parts, stamp: str | None = None) -> tuple[int, list[Path]]:
    """Before a full run (run_all.py): delete this site's shared files of the previous run (all are written again)
    and MOVE every other file out of the part folders, e.g. the files of a run made before the site name was
    changed, to <final_root>/../previous_runs/<time>/<part>/ (not shared, not deleted). Otherwise an older run's
    files would be shared next to the new ones (PHI audit 2026-12-12). Returns (deleted, moved-to paths)."""
    final_root = Path(final_root)
    dest = final_root.parent / "previous_runs" / (stamp or datetime.now().strftime("%Y%m%d-%H%M%S"))
    deleted, moved = 0, []
    for part in parts:
        folder = final_root / part
        if not folder.is_dir():
            continue
        for f in sorted(folder.iterdir()):
            if not f.is_file() or f.name.lower() in OS_FILES or f.name.startswith("._"):
                continue
            if f.name.startswith(f"{prefix}_"):
                f.unlink()
                deleted += 1
            else:
                (dest / part).mkdir(parents=True, exist_ok=True)
                moved.append(f.rename(dest / part / f.name))
    return deleted, moved


def synthetic_banner(cfg: StudyConfig):
    import marimo as mo

    if not cfg.is_synthetic:
        return mo.md("")
    return mo.callout(
        mo.md(
            "**SYNTHETIC STAND-IN — NOT OHCA — NOT STUDY RESULTS.** "
            "This run uses the CLIF synthetic data set and a stand-in cohort "
            "(the synthetic data has no cardiac-arrest codes). Outputs go to "
            "`output/synthetic_demo/` with a `SYNTHETIC_` prefix."
        ),
        kind="danger",
    )


def stop_note(message: str):
    """Shown in marimo AND printed: in script mode (run_all.py) marimo's own messages are not shown."""
    import marimo as mo

    print(message)
    return mo.callout(mo.md(message), kind="warn")


# ---------------------------------------------------------------------------
# Styled copy of a folder's tables, for reading / pasting into Word
# ---------------------------------------------------------------------------

def write_tables_html(folder: Path, prefix: str, max_rows: int = 300) -> Path | None:
    """One HTML file with every '{prefix}_*.csv' in `folder`, styled (maroon headers).

    Built from the CSV files as written (already small-cell protected), so it shows exactly
    the same values. Long curve / hourly tables (> max_rows rows) are listed, not copied.
    Re-checks every table and refuses to write if a 1-10 count appears.
    """
    folder = Path(folder)
    csvs = sorted(folder.glob(f"{prefix}_*.csv"))
    if not csvs:
        return None
    sections, skipped, kept = [], [], []
    for f in csvs:
        df = pd.read_csv(f, dtype=str, keep_default_na=False, encoding="utf-8")
        name = f.stem.removeprefix(f"{prefix}_")
        if len(df) > max_rows:
            skipped.append(f"{escape(f.name)} ({len(df):,} rows)")
            continue
        bad = small_cell_violations(df)
        if bad:
            raise ValueError(f"Refusing to style {f.name}: a count of 1-10 is shown in column(s) {violation_columns(bad)}")
        kept.append(name)
        sections.append(f'<h2 id="{escape(name)}">{escape(name)}</h2>'
                        + df.to_html(index=False, border=0, escape=True, na_rep=""))
    toc = "".join(f'<li><a href="#{escape(n)}">{escape(n)}</a></li>' for n in kept)
    note = (f"<p class='note'>Styled copy of the {len(csvs)} CSV tables in this folder (same values). "
            f"{escape(HIDDEN_NOTE)}. Generated {datetime.now().isoformat(timespec='minutes')}.</p>")
    if skipped:
        note += "<p class='note'>Long tables not copied here (open the CSV): " + "; ".join(skipped) + ".</p>"
    path = folder / f"{prefix}_tables.html"
    path.write_text(
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{escape(prefix)} tables</title>"
        f"<style>{theme.TABLE_CSS}</style></head><body><h1>{escape(prefix)} — tables ({escape(folder.name)})</h1>"
        f"{note}<ul>{toc}</ul>{''.join(sections)}</body></html>", encoding="utf-8")
    return path
