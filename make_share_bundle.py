"""Zip the kit for sending to a buddy coder or the CLIF sites: code only, never data or outputs.

    uv run python make_share_bundle.py                       # -> ../CLIF_Vasopressor_Final.zip
    uv run python make_share_bundle.py out.zip               # -> out.zip
    uv run python make_share_bundle.py --compare <folder>    # also compare with the shared CSVs in
                                                             # <folder> (e.g. a real run kept elsewhere)

Includes only an allow-list of files (below). Everything else is left out, in particular
config/config.json, output/ (patient-level and shared outputs), any __marimo__/ folder (saved
notebook views can hold results), .venv/, and the coordinating center's site, demo and pooled
outputs. Stops if a left-out pattern slips into the list, or if a file's text holds something that
must not travel: a home-folder or mounted-drive path, an e-mail address, or a count copied from a
site's shared outputs (output/final_no_phi/ and any --compare folder; e.g. a real table pasted into
a test as an example). Counts are compared when they have 4 or more digits (with or without
commas); smaller numbers are too common in code to compare. Digits inside a longer token (a hash,
a file name, a version, a date) are not numbers. A line holding the words "not a count" (e.g. a
citation year) and the files in COUNT_CHECK_SKIP are left out of the count comparison only.
"""

import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUNDLE_NAME = "CLIF_Vasopressor_Final"   # the kit's name when sent: the zip and its top folder (2026-12-14)
INCLUDE = [
    "README.md", "BUDDY_CODER_GUIDE.md", "BUDDY_TEST_REPORT.md", "pyproject.toml", "uv.lock", ".python-version",
    ".gitignore", "run_all.py", "make_share_bundle.py", ".vscode/settings.json", "config/config_template.json",
    "code/*.py", "utils/*.py", "tests/*.py", "docs/*.md",
    "coordinating_center/pool_sites.py", "coordinating_center/README.md", "coordinating_center/site_outputs/README.md",
]
NEVER = ("config/config.json", "output/", "__marimo__", ".venv", "site_outputs/", "demo_site_outputs", "pooled_outputs",
         ".parquet", ".csv")
# Files whose numbers are not counts (path and e-mail checks still apply to them).
COUNT_CHECK_SKIP = {
    "uv.lock": "generated lockfile: package hashes, sizes and URLs",
    "utils/charlson.py": "ICD-9-CM / ICD-10-CM code lists and a citation year",
}
OPT_OUT = "not a count"   # on a line: e.g. a citation year

# Content check. Real counts are the numbers >= 1,000 in a site's shared CSVs; examples in code and
# tests must use invented numbers instead.
# (the folder names are split so this line does not match itself)
PATTERNS = {"home-folder or drive path": re.compile("(/" "Users/|/" "home/|/" "Volumes/|~" "/|" r"[A-Za-z]:\\+Users)"),
            "e-mail address": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")}
# Counts in the shared CSVs are written with commas (1,234); in code they may appear either way
# (1,234 or 1234). A number must stand alone: not next to a letter, digit, '_', '-' (dates such as
# 2026-12-10) or '.' + digit (decimals, versions).
COMMA_NUMBER = r"(?<![\w.,-])\d{1,3}(?:,\d{3})+(?![\w,-]|\.\d)"
PLAIN_NUMBER = r"(?<![\w.,-])\d{4,}(?![\w,-]|\.\d)"
SHARED_COUNT = r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d,]|\.\d)"   # how counts are written in the shared CSVs


def real_counts(folders) -> set[str]:
    """The counts >= 1,000 in the shared (aggregate) CSVs of these folders, without commas."""
    real = set()
    for folder in folders:
        for csv in Path(folder).rglob("*.csv"):
            real |= {n.replace(",", "") for n in re.findall(SHARED_COUNT, csv.read_text(encoding="utf-8", errors="replace"))}
    return real


def count_hits(rel: str, text: str, real: set[str]) -> list[str]:
    """Where a file holds a count that also appears in a site's shared outputs (where, never the number)."""
    if rel in COUNT_CHECK_SKIP:
        return []
    out = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if OPT_OUT in line.lower():
            continue
        numbers = {n.replace(",", "") for n in re.findall(f"{COMMA_NUMBER}|{PLAIN_NUMBER}", line)}
        if numbers & real:
            out.append(f"{rel}, line {line_no}: a count that also appears in a site's shared outputs")
    return out


def main(args: list[str]) -> None:
    compare = [ROOT / "output" / "final_no_phi"]
    if "--compare" in args:
        i = args.index("--compare")
        compare.append(Path(args[i + 1]).expanduser())
        del args[i:i + 2]
    files = sorted({p for pattern in INCLUDE for p in ROOT.glob(pattern) if p.is_file()})
    rel = [p.relative_to(ROOT).as_posix() for p in files]
    bad = [r for r in rel if any(n in r for n in NEVER) and not r.endswith("site_outputs/README.md")]
    if bad:
        raise SystemExit(f"Refusing to bundle: {bad}")
    real = real_counts(compare)
    found = []
    for p, r in zip(files, rel):
        text = p.read_text(encoding="utf-8", errors="replace")
        found += [f"{r}: {what}" for what, pat in PATTERNS.items() if pat.search(text)]
        found += count_hits(r, text, real)
    if found:
        raise SystemExit("Refusing to bundle (remove or replace these first):\n  " + "\n  ".join(found[:20]))
    out = Path(args[0]) if args else ROOT.parent / f"{BUNDLE_NAME}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p, r in zip(files, rel):
            z.write(p, f"{BUNDLE_NAME}/{r}")
    print(f"✔ {len(files)} files -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
