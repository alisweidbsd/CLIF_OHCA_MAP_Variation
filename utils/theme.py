"""Figure style (the original matplotlib look, kept by user decision 2026-12-10) and styled-table CSS.

Every figure uses FIGURE_STYLE (Arial / Helvetica 9 pt, thin axes, 300 dpi PNG). Colours:
  * survivors      -> black, solid line, circles
  * non-survivors  -> mid grey, dashed line, squares
  * reference lines (65 mmHg, landmarks) -> light grey, dotted
  * the styled HTML copy of the tables (run_all.py) uses a maroon header.

SVG files keep their text as text (svg.fonttype = 'none'), so the disclosure audit (D2) and a
reviewer can search the labels of every figure. No figure draws an individual patient.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")   # file output only; no window (works the same on every site's computer)
import matplotlib.pyplot as plt  # noqa: E402

FIGURE_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.linewidth": 0.8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "svg.fonttype": "none",       # text stays searchable text in the SVG
    "svg.hashsalt": "clif-ohca-vasopressor",   # identical SVG ids from run to run
}

BLACK = "#000000"
WHITE = "#FFFFFF"
GREY = "#808080"
LIGHT_GREY = "#D9D9D9"
REFERENCE_GREY = "#B0B0B0"
FINAL_BOX_GREY = "#E8E8E8"
MAROON = "#800000"            # maroon: styled-table headers only

SURVIVOR_COLOR, SURVIVOR_STYLE = BLACK, "-o"
NONSURVIVOR_COLOR, NONSURVIVOR_STYLE = GREY, "--s"


def apply() -> None:
    plt.rcParams.update(FIGURE_STYLE)


apply()

# --- Styled HTML tables -----------------------------------------------------------------------
TABLE_CSS = f"""
body {{ font-family: Helvetica, Arial, sans-serif; color: {BLACK}; margin: 24px; }}
h1 {{ color: {MAROON}; font-size: 20px; }}
h2 {{ color: {MAROON}; font-size: 16px; margin-top: 28px; }}
p.note {{ color: #737373; font-size: 12px; }}
table {{ border-collapse: collapse; font-size: 12px; margin-bottom: 8px; }}
th {{ background: {MAROON}; color: {WHITE}; text-align: left; padding: 4px 8px; border: 1px solid {MAROON}; }}
td {{ padding: 3px 8px; border: 1px solid {LIGHT_GREY}; }}
tr:nth-child(even) td {{ background: #F2F2F2; }}
"""
