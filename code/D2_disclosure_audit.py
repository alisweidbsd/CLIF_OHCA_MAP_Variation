"""Audit finished output folders for counts of 1-10 that are shown or could be worked out.

    uv run python code/D2_disclosure_audit.py                 # every part of output/final_no_phi/
                                                              # (and output/synthetic_demo/final/)
    uv run python code/D2_disclosure_audit.py <folder> ...    # only these folders and every part folder
                                                              # inside them, at any depth (a site's whole
                                                              # bundle, e.g. coordinating_center/site_outputs/X,
                                                              # also when unzipped with its final_no_phi/ folder)

Reads ONLY the aggregate files that are meant to be shared (never patient-level data):
  * every CSV: a count of 1-10 shown outright (the write-time check, run again);
  * every CSV by itself (utils/disclosure_specs.py; 00a-00d count as one, and 08a with 08b): a count of
    1-10 a reader of that table could work out (e.g. the cohort size minus the other cells of 05a). NOT
    what several tables give away together, unless the site ran with "protect_across_tables": true (the
    run manifest says so; kits before that setting always protected them so): then all CSVs of a part are
    ONE grid, the D1 part together with the main-study part, because a reader of the bundle sees both;
  * every SVG figure: the text drawn on it ("n = 5", "patients 7", "7 (3.5%)", and in the table
    figures 04b / 06f any cell that is a bare count) must not show a count of 1-10, nor two counts that
    differ by one ("700 of 706", 09o);
  * every file: of a type the kit writes (csv, svg, png, html, json, md) and written by the latest run
    (an older kit version's file would not be audited);
  * every part: ONE site prefix and ONE complete run (a run manifest with an entry for every notebook
    that writes to the part, and every file it lists), so a run that stopped early or an older run's
    files fail;
  * every CSV: no identifier or date column, and no cell that looks like a date or a month (only
    years are shared);
  * every file OUTSIDE the part folders (the top of the bundle, a final_no_phi/ folder around the
    parts): the kit writes only README_outputs.md there, so anything else (a stray CSV, a parquet)
    fails. Files the operating system adds (.DS_Store, Thumbs.db, desktop.ini, a Mac zip's
    __MACOSX/ and ._ files) hold no study data: they get a note to delete them, not a failure.
Prints to the terminal only, and only WHERE a problem is, never the value (a site may paste the
output into an e-mail). A folder passes when it prints "no shown or derivable counts of 1-10", with
how its tables were checked: each by itself, or all together.
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

from utils.config import OUTPUT_PARTS
from utils.disclosure_specs import audit_tables, table_units
from utils.outputs import ID_COLUMN_NAMES, small_cell_violations, violation_columns

if hasattr(sys.stdout, "reconfigure"):   # ✔ / ✖ / ■ print on Windows consoles and log files too
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
FINAL_ROOTS = [ROOT / "output" / "final_no_phi", ROOT / "output" / "synthetic_demo" / "final"]
MAIN_PART = OUTPUT_PARTS["main"]
PART_NAMES = set(OUTPUT_PARTS.values())
_CODE = re.compile(r"^[A-Za-z0-9]+_((?:\d{2}|D\d)[a-z]?)_")
# Counts drawn on figures: "n = 1,234", "n=12", "patients 1,234", "deaths 56", "95 (47.5%)", and "1,234 of 2,345"
# or "12 of —" (09o: a model's patients or deaths of those of the original model, which may be hidden; 09o writes
# "n = ..." when it has no original model to show)
_FIG_COUNT = re.compile(r"(?:\bn\s*=\s*|\bpatients\s+|\bdeaths\s+)(\d[\d,]*)(?![\d.])|(?<![\d.,])(\d[\d,]*)\s*\(\d+(?:\.\d+)?%\)"
                        r"|(?<![\d.,])(\d[\d,]*)\s+of\s+(?:\d|—)", re.I)
# "700 of 706" (09o shows 09n's counts next to 07b's): what is left out is a count too.
_FIG_PAIR = re.compile(r"(?<![\d.,])(\d[\d,]*)\s+of\s+(\d[\d,]*)")
# Figures drawn as tables: a text element that is only a whole number is a count there.
TABLE_FIGURES = ("04b", "06f")
_BARE_INT = re.compile(r"^\s*(\d[\d,]*)\s*$")
_TEXT_ELEMENT = re.compile(r"<text\b[^>]*>(.*?)</text>", re.S)
SHARED_TYPES = {".csv", ".svg", ".png", ".html", ".json", ".md"}
PART_TYPES = {".csv", ".svg"}                    # a folder holding these is a part
# Allowed outside the part folders: the guide run_all.py writes next to the parts, and the note that
# ships in coordinating_center/site_outputs/.
BUNDLE_FILES = {"README_outputs.md", "README.md"}
OS_JUNK = {".ds_store", "thumbs.db", "desktop.ini", "__macosx"}
# The notebooks that write shared files, per part (run_all.py runs them all; 02 writes intermediate files only).
# A part folder must hold one complete run: every one of them in its run manifest.
EXPECTED_NOTEBOOKS = {
    OUTPUT_PARTS["main"]: ["00_data_checks", "01_cohort", "03_map_nee", "04_table1", "05_survival",
                           "06_hourly_summaries", "07_cox_landmark", "08_severity_characteristics",
                           "09_hemodynamic_course"],
    OUTPUT_PARTS["D1"]: ["D1_data_quality_checks"],
}
_PREFIX = re.compile(r"^([A-Za-z0-9]+)_")
# Only years are shared (00d): a full date, a year-month or a US-style date in a cell is a finding.
_DATE = re.compile(r"\b(?:19|20)\d{2}[-/.](?:0[1-9]|1[0-2])(?:[-/.](?:0[1-9]|[12]\d|3[01]))?\b"
                   r"|\b\d{1,2}/\d{1,2}/(?:19|20)\d{2}\b")
_ID_NAME = re.compile(r"(?:^|_)(?:id|mrn|dttm|datetime|date|dob)$", re.I)


def is_os_junk(path: Path) -> bool:
    """A file or folder the operating system adds (Finder, Explorer, a Mac zip): no study data."""
    return (path.name.lower() in OS_JUNK or path.name.startswith("._")
            or any(p.lower() == "__macosx" for p in path.parts))


def _files(folder: Path, pattern: str = "*") -> list[Path]:
    """The folder's own files matching the pattern, without operating-system files."""
    return [f for f in sorted(folder.glob(pattern)) if f.is_file() and not is_os_junk(f)]


def load_folder(folder: Path) -> dict[str, pd.DataFrame]:
    """name -> table for every shared CSV in the folder (names keep the site prefix)."""
    return {f.stem: pd.read_csv(f, keep_default_na=True, encoding="utf-8")
            for f in _files(folder, "*.csv") if _CODE.match(f.name)}


def unrecognised(folder: Path) -> list[str]:
    """Shared CSVs whose name is not <SITE>_<code>_... : the audit could not check them."""
    return [f.name for f in _files(folder, "*.csv") if not _CODE.match(f.name)]


def figure_counts(svg: Path) -> list[str]:
    """Counts of 1-10 in the text of one SVG figure (text is kept as text: svg.fonttype = 'none').
    Each hit is returned as text; main() prints only how many there are."""
    raw = svg.read_text(encoding="utf-8", errors="replace")
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    hits = [m.group(0) for m in _FIG_COUNT.finditer(text)
            if 1 <= int((m.group(1) or m.group(2) or m.group(3)).replace(",", "")) <= 10]
    hits += [m.group(0) for m in _FIG_PAIR.finditer(text)
             if 1 <= int(m.group(2).replace(",", "")) - int(m.group(1).replace(",", "")) <= 10]
    m = _CODE.match(svg.name)
    if m and m.group(1) in TABLE_FIGURES:
        for element in _TEXT_ELEMENT.findall(raw):
            b = _BARE_INT.match(html.unescape(re.sub(r"<[^>]+>", "", element)))
            if b and 1 <= int(b.group(1).replace(",", "")) <= 10:
                hits.append(b.group(0))
    return hits


def unexpected_files(folder: Path) -> list[str]:
    """Files of a type the kit never writes, and (with a run manifest) files the latest run did not
    write, e.g. an output of an older kit version that would otherwise be shared unaudited."""
    files = _files(folder)
    out = [f"{f.name} (file type not written by the kit)" for f in files if f.suffix.lower() not in SHARED_TYPES]
    out += [f"{d.name}/ (a folder inside a part: the kit writes none)" for d in sorted(folder.iterdir())
            if d.is_dir() and not is_os_junk(d)]
    manifests = _files(folder, "*_run_manifest.json")
    if manifests:
        listed = {m.name for m in manifests}
        for m in manifests:
            for entry in json.loads(m.read_text(encoding="utf-8")).values():
                listed |= set(entry.get("files", []))
        out += [f"{f.name} (not written by the latest run: remove it or re-run)" for f in files
                if f.suffix.lower() in SHARED_TYPES and f.name not in listed
                and not f.name.endswith("_tables.html")]
    return out


def used(folder: Path, setting: str) -> list:
    """The values of a study setting in the folder's run manifest(s), one per notebook that recorded it."""
    entries = [e for m in _files(folder, "*_run_manifest.json")
               for e in json.loads(m.read_text(encoding="utf-8")).values()]
    return [e["settings"][setting] for e in entries if setting in e.get("settings", {})]


def across_tables(folder: Path) -> bool:
    """Audit this part's tables together (True) or each by itself (False): as its run protected them. Kits before
    the setting protected across tables, and without a manifest the stricter check applies."""
    return set(used(folder, "protect_across_tables")) != {False}


def run_problems(folder: Path) -> list[str]:
    """A part folder must hold ONE site's files from ONE complete run (PHI audit 2026-12-12): one site prefix, a
    run manifest with an entry for every notebook that writes to this part, and every file the manifest lists.
    A run that stopped early, a file deleted by hand, or an older run's files with another prefix all fail."""
    files = _files(folder)
    out = []
    prefixes = sorted({m.group(1) for f in files if (m := _PREFIX.match(f.name))})
    if len(prefixes) > 1:
        out.append(f"files of {len(prefixes)} site prefixes in one folder ({', '.join(prefixes)}): an older run's "
                   "files are mixed in. Run run_all.py again (it moves them out) or remove them")
    manifests = _files(folder, "*_run_manifest.json")
    if not manifests:
        out.append("no run manifest (<SITE>_run_manifest.json): the audit cannot tell which run wrote these files. "
                   "Run run_all.py again")
        return out
    if len({v for part in (folder, folder.parent / MAIN_PART) for v in used(part, "protect_across_tables")}) > 1:
        out.append("the notebooks ran with different protect_across_tables settings: run run_all.py again from the start")
    names = {f.name for f in files}
    for m in manifests:
        entries = json.loads(m.read_text(encoding="utf-8"))
        missing = [nb for nb in EXPECTED_NOTEBOOKS.get(folder.name, []) if nb not in entries]
        if missing:
            out.append(f"incomplete run ({m.name} has no entry for {', '.join(missing)}): did run_all.py stop "
                       "early? Run it again before sharing")
        gone = sorted({x for e in entries.values() for x in e.get("files", []) if x not in names})
        if gone:
            out.append(f"{len(gone)} file(s) listed in {m.name} are missing (e.g. {gone[0]}): share the whole run")
    return out


def identifier_problems(name: str, df: pd.DataFrame) -> list[str]:
    """Identifier or date columns, and cells that look like a date or a year-month (only years are shared).
    Locations only, never the values."""
    out = []
    cols = [str(c) for c in df.columns
            if str(c).strip().lower() in ID_COLUMN_NAMES or _ID_NAME.search(str(c).strip())]
    if cols:
        out.append(f"[{name}] identifier or date column(s) {cols}: never shared")
    for c in df.columns:
        n = int(df[c].dropna().astype(str).str.contains(_DATE).sum())
        if n:
            out.append(f"[{name}] {n} cell(s) of column {str(c)!r} look like a date or a month (only years are shared)")
    return out


def is_part(folder: Path) -> bool:
    """A part folder: it holds shared tables or figures and no kit part folder (a folder around the
    kit's parts is a bundle, and a CSV lying there is a stray file, not a part)."""
    return (any(f.suffix.lower() in PART_TYPES for f in _files(folder))
            and not any(p.is_dir() and p.name in PART_NAMES for p in folder.rglob("*")))


def expand(folders: list[Path]) -> list[Path]:
    """Every part folder in or under the given folders, at any depth: a part itself, a site's bundle
    (its parts), or a bundle unzipped with the final_no_phi/ folder around its parts."""
    out = []
    for f in folders:
        if not f.is_dir():
            continue
        for d in [f, *sorted(p for p in f.rglob("*") if p.is_dir())]:
            if not is_os_junk(d) and is_part(d) and d not in out:
                out.append(d)
    return out


def stray_files(folders: list[Path], parts: list[Path]) -> tuple[list[Path], list[Path]]:
    """(operating-system files anywhere, any other file outside the part folders). Outside the parts
    the kit writes only README_outputs.md, so anything else there would be shared unaudited."""
    junk, stray = [], []
    for f in folders:
        if not f.is_dir():
            continue
        for p in sorted(f.rglob("*")):
            if is_os_junk(p):
                if not any(is_os_junk(a) for a in p.relative_to(f).parents if a != Path(".")):
                    junk.append(p)                       # a __MACOSX/ folder is one item, not each file in it
            elif p.is_file() and p.parent not in parts and p.name not in BUNDLE_FILES and p not in stray:
                stray.append(p)
    return junk, stray


def missing_parts(folders: list[Path], parts: list[Path]) -> list[str]:
    """A bundle (a folder holding kit part folders) must hold every part: a run that stopped before D1 leaves no
    D1 folder, which the part checks alone would not notice. A part folder given directly is not a bundle."""
    out = []
    for f in folders:
        names = {p.name for p in parts if f in p.parents}
        if names and not PART_NAMES <= names:
            out.append(f"{_shown(f)} has no {', '.join(sorted(PART_NAMES - names))}/ part folder: did run_all.py "
                       "stop early? Run it again before sharing")
    return out


def _shown(path: Path) -> Path:
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def main(folders: list[Path]) -> int:
    bad = checked = 0
    parts = expand(folders)
    junk, stray = stray_files(folders, parts)
    if stray:
        print(f"\n✖ {len(stray)} file(s) outside the part folders, which the audit cannot read (the kit writes "
              "only README_outputs.md there): remove them before sharing")
        for p in stray:
            print(f"  [file] {_shown(p)}")
        bad += len(stray)
    for line in missing_parts(folders, parts):
        print(f"\n✖ {line}")
        bad += 1
    if junk:
        print(f"\nNote: {len(junk)} operating-system file(s) hold no study data but should not be sent: delete "
              "them, or zip with the command in README.md (it leaves them out): "
              + ", ".join(str(_shown(p)) for p in junk[:3]) + (" ..." if len(junk) > 3 else ""))
    for folder in parts:
        tables = load_folder(folder)
        skipped = unrecognised(folder)
        if skipped:   # e.g. a file renamed by hand: never pass a folder without reading it
            print(f"\n✖ {folder}: {len(skipped)} CSV file(s) not named <SITE>_<code>_... (SITE = letters "
                  f"and digits), so they could not be audited: {skipped[:3]}")
            bad += len(skipped)
        svgs = _files(folder, "*.svg")
        if not tables and not svgs:
            continue
        checked += 1
        across, context = across_tables(folder), {}
        main_part = folder.parent / MAIN_PART
        if across and folder.name != MAIN_PART and main_part.is_dir():
            context = load_folder(main_part)          # what a reader of the same bundle already knows
        print(f"\n■ {_shown(folder)}  ({len(tables)} tables, {len(svgs)} figures"
              + (f"; audited with the {len(context)} main-study tables" if context else "") + ")")
        found = 0
        for line in run_problems(folder):               # one site, one complete run
            print(f"  [run] {line}")
            found += 1
        for name, df in tables.items():                 # identifiers and dates
            for line in identifier_problems(name, df):
                print(f"  {line}")
                found += 1
        for name, df in tables.items():                 # a count of 1-10 shown outright
            shown_small = small_cell_violations(df)
            if shown_small:
                print(f"  [{name}] {len(shown_small)} shown count(s) of 1-10 in column(s) "
                      f"{violation_columns(shown_small)}")
                found += len(shown_small)
        landmarks = sorted({int(h) for hours in used(folder, "landmark_hours") for h in hours})
        for unit in [{**context, **tables}] if across else table_units(tables):     # worked out from what is shown
            for line in audit_tables(unit, {"landmark_hours": landmarks} if landmarks else None):
                print(f"  [grid] {line}")
                found += 1
        for svg in svgs:
            hits = figure_counts(svg)
            if hits:
                print(f"  [{svg.name}] the figure's text shows {len(hits)} count(s) of 1-10")
                found += len(hits)
        for line in unexpected_files(folder):
            print(f"  [file] {line}")
            found += 1
        scope = "all tables together" if across else "each table by itself"
        print(f"  ✔ no shown or derivable counts of 1-10 ({scope})" if not found else f"  ✖ {found} problem(s)")
        bad += found
    if not checked and not bad:
        print("✖ No shared tables found to audit in: " + ", ".join(str(f) for f in folders))
        return 1
    return 1 if bad else 0


if __name__ == "__main__":
    args = [Path(a).resolve() for a in sys.argv[1:]]
    sys.exit(main(args or [r for r in FINAL_ROOTS if r.is_dir()]))
