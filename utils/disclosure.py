"""Complementary (secondary) suppression: no count of 1-10 may be worked out from what is shown.

The primary rule (utils.outputs) hides every count of 1-10. That is not enough on its own:
when a table also shows a total, the hidden count is the total minus the other cells
(e.g. 1,000 - 993 = 7 in a cohort funnel; invented numbers), and a percentage with its denominator gives the
count back. This module finds such derivations and hides as few extra cells as possible so
that none of them reveals a count of 1-10.

How it works
  * Each shared table is described by a *spec* (one per output code, e.g. '06a'): which cells
    add up to which (a total = the sum of its parts), and which counts sit next to an implied
    complement (n of N shown -> N - n is known too). Specs read the formatted tables, so they
    see exactly what a reader sees.
  * The engine plays the reader: starting from the shown numbers it solves every sum that has
    one unknown cell, repeats until nothing new can be worked out, and then flags
      - any hidden cell whose value is now known and is 1-10,
      - any group of >= 2 hidden cells whose known sum is 1-10, and
      - the same for linked sums: two sums put together through a hidden total they share (e.g.
        first funnel step = cohort + excluded A, cohort = valid + excluded B, cohort hidden in both:
        first step - valid = A + B). A hidden total is replaced by its parts up to twice.
  * Then the range check (linear programming; added 2026-12-12 after the PHI audit of the first real
    run, which found counts that only a combination of several sums, or bounds, gives back): for every
    count a reader cannot see, the lowest and highest value that fits everything shown - every sum,
    "counts are never negative", "a hidden count is never 0", the medians (Grid.median) and the
    inequalities of the specs (Grid.leq) - worked out over all tables at once. A count whose lowest
    and highest value are the same number of 1-10 can be calculated, and is flagged.
    Knowing only that a group has between 1 and 10 patients is what a hidden cell ("—", or "<11"
    elsewhere) shows anyway, and is not flagged: such ranges cannot be avoided whenever a column of
    11-20 patients is split into two hidden cells, and CMS's rule is about counts that can be
    calculated (a decision of 2026-12-12; the PHI audit had suggested flagging any range within 1-10).
  * For each problem it hides the cheapest shown cell that breaks the derivation (lowest
    priority, then smallest value; totals such as the cohort size are never hidden), and
    starts again until no problem is left. Pinned cells (figure 09m's and 01b's final cohort, see _pin
    in utils/disclosure_specs.py) are hidden only when no other shown cell on the derivation can be:
    the engine then hides other cells of the same notebook instead, over as many rounds as it takes,
    even if that means more than one.

One mark for every hidden cell (this study's rule, see utils/outputs.py): a count of 1-10 and a
cell hidden for protection both read "—", so a reader cannot tell which hidden cells are small.
The engine therefore reads every "—" as a hidden cell of unknown value and flags it when a reader
can work out its value and that value is 1-10. That check is exact because a derived value IS the
true value; group sums of hidden cells are checked the same way.

Medians (code review 2026-12-12). A median is shown only from >= 11 patients with a value, so a shown
median tells a reader that its count of patients is >= 11, and a median hidden for that rule that the count
is 0-10 (08a: 1-10, an empty cell meaning 0). And a hidden count ("—") is never 0 (zeros are always shown).
These are ranges, not sums: for counts that sit behind a median (Grid.median), the engine also works out the
range of every nearby cell (interval propagation through the sums) and flags a hidden cell whose range
shrinks to a single value of 1-10 because of the medians; it then hides a median (or a count) to break it.
A median hidden for protection reads "—" like any other, so it tells the reader nothing.

No exception for numbers at risk any more: the Kaplan-Meier table (05b), whose consecutive numbers at
risk gave the deaths and discharges between grid times, was replaced by a cumulative-incidence table at a few
time points that is protected like every other table (2026-12-12). Still out of scope: derivations that need a
model or the value of a median rather than a sum or a range, and solutions that the linear relaxation allows
but whole numbers do not (the range is worked out over real numbers and then rounded inwards).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, identity, vstack

MIN_CELL = 11
HIDDEN_MARK = "—"
MEDIAN_VALUE = 1e9        # sort key of a median cell (not a count): hide counts of the same priority first
PRIMARY_LABELS = {"suppressed (n<11)", "<11 (—)", "<11"}   # older label styles, still read as small counts
SECONDARY = HIDDEN_MARK
SECONDARY_NPCT = HIDDEN_MARK
_LEADING_INT = re.compile(r"^\s*(-?\d[\d,]*)(?:\.0+)?\s*(\(|$)")
_PCT = re.compile(r"^\s*(\d[\d,]*)\s*\((\d+(?:\.\d+)?)%\)")
LP_TOL = 1e-5               # whole-number counts: an optimum within this of a whole number is that number

# Cell states, as a reader sees them.
SHOWN, PRIMARY, MASKED, HIDDEN, CONST = "shown", "primary", "masked", "hidden", "const"


def plain_loc(w):
    """(table, row, column) with a plain row number (for messages)."""
    if not isinstance(w, tuple) or len(w) != 3:
        return w
    return (w[0], w[1].item() if isinstance(w[1], np.generic) else w[1], w[2])


def is_small(v) -> bool:
    return v is not None and 1 <= v < MIN_CELL


@dataclass
class Cell:
    state: str
    value: float | None = None          # shown / const value (masked: the value before masking, if known)
    where: tuple | None = None          # (table name, row index, column) for cells that live in a table
    kind: str = "count"                 # 'count' or 'pct' (a percentage that reveals a count)
    priority: int = 1                   # higher = hide only if nothing cheaper breaks the derivation
    links: list = field(default_factory=list)   # other (table, row, column) cells blanked with this one
    denom: object = None                # a % cell: its denominator cell (see Grid._never_zero)
    pinned: bool = False                # hidden only when no unpinned cell on the derivation can be (_pin)


@dataclass
class Grid:
    """The cells of one or more tables, and the sums that link them."""

    tables: dict[str, pd.DataFrame]
    cells: dict[object, Cell] = field(default_factory=dict)
    constraints: list[tuple[object, list[object]]] = field(default_factory=list)
    # (count cell, its denominator cell, the % cell when it has its own column, else None)
    pct_of: list[tuple[object, object, tuple | None]] = field(default_factory=list)
    # sum(coef x cell) <= rhs: what a reader knows only as an inequality (Grid.leq).
    inequalities: list[tuple[dict, float]] = field(default_factory=list)
    shared: dict[str, object] = field(default_factory=dict)   # study-wide counts (e.g. "N") -> their cell
    # Cells whose '—' may stand for 0 (a table that hides its zeros too, e.g. 04a): see Grid.may_be_zero.
    zero_possible: set = field(default_factory=set)
    # (count cell, median cell, lowest count behind a median hidden for the n < 11 rule): see Grid.median.
    bounds: list[tuple[object, object, int]] = field(default_factory=list)
    bound_depth: int = 3        # how many sums away from a median-bounded count ranges are worked out
    # How many times a hidden total may be replaced by its parts when looking for linked sums.
    linked_depth: int = 2
    # Set when the medians and the sums contradict each other (then no range is flagged); tests check it.
    ranges_inconsistent: bool = False
    _n: int = 0
    _structure_cache: tuple | None = field(default=None, repr=False)
    _local_cache: tuple | None = field(default=None, repr=False)
    _range_cache: dict = field(default_factory=dict, repr=False)

    # ----- building ---------------------------------------------------------------------------------

    def table(self, code: str) -> tuple[str, pd.DataFrame] | tuple[None, None]:
        """(name, DataFrame) of the table whose name contains this output code (e.g. '06a')."""
        for name, df in self.tables.items():
            if re.search(rf"(^|_){re.escape(code)}_", name):
                return name, df
        return None, None

    def _new(self, cell: Cell) -> object:
        self._n += 1
        key = ("_", self._n)
        self.cells[key] = cell
        return key

    def const(self, value: float) -> object:
        """A number every reader knows (e.g. the cohort size, published elsewhere)."""
        return self._new(Cell(CONST, float(value)))

    def hidden(self) -> object:
        """A count that is never shown (e.g. the 'no' of a yes / no row)."""
        return self._new(Cell(HIDDEN))

    def may_be_zero(self, *keys) -> None:
        """These table cells can read '—' when they are 0, by a rule of the table a reader knows (Table 1 hides
        its counts under 11 with zeros included, then whole rows and columns): never read them as 1 or more."""
        self.zero_possible.update(k for k in keys if k is not None)

    def count(self, name: str, row, col, priority: int = 1, nan: str = "primary") -> object | None:
        """The count shown in one table cell. Returns None if the cell holds no count.
        nan: what an empty / NaN cell means - 'primary' (suppressed 1-10) or 'none' (no count)."""
        key = (name, row, col)
        if key in self.cells:
            return key
        state, value = parse_count(self.tables[name].at[row, col], nan)
        if state is None:
            return None
        self.cells[key] = Cell(state, value, where=key, priority=priority)
        return key

    def pct_count(self, name: str, row, col, denom: object, priority: int = 1) -> object | None:
        """A percentage cell that, with its denominator cell, reveals a count."""
        key = (name, row, col)
        if key in self.cells:
            return key
        raw = self.tables[name].at[row, col]
        d = self.cells.get(denom)
        bounds = None
        if pd.isna(raw) or str(raw).strip() == "":
            if d is not None and d.state in (SHOWN, CONST) and d.value == 0:
                state, value = SHOWN, 0.0
            else:
                state, value = PRIMARY, None
        elif isinstance(raw, str) and raw.strip() == SECONDARY:
            state, value = MASKED, None
        elif d is not None and d.state in (SHOWN, CONST):
            # A rounded % pins the count only when the denominator is small enough (1 decimal: under 1,000);
            # otherwise it gives a range (used by the range check), not a value.
            text = str(raw).strip().removesuffix("%").replace(",", "")
            decimals = len(text.split(".")[1]) if "." in text and isinstance(raw, str) else 1
            half = 0.5 * 10 ** -decimals
            lo = max(0, math.ceil((float(text) - half) * d.value / 100 - 1e-9))
            hi = min(d.value, math.floor((float(text) + half) * d.value / 100 + 1e-9))
            if lo >= hi:
                state, value = SHOWN, float(round(float(text) * d.value / 100))
            else:
                state, value, bounds = MASKED, None, (lo, hi)   # shown, but only as a range
        else:
            state, value = MASKED, None   # a percentage of an unknown denominator reveals nothing alone
        self.cells[key] = Cell(state, value, where=key, kind="pct", priority=priority, denom=denom)
        if bounds is not None:
            self.leq({key: 1.0}, bounds[1])
            self.leq({key: -1.0}, -bounds[0])
        return key

    def add(self, total: object, parts: list[object], derive: bool = True) -> None:
        """total = sum(parts). None members are ignored (cells that hold no count).
        derive=False: only check the sum of the hidden parts (a relation the reader can already
        reach by chaining other sums; using it to derive again would only add redundant routes)."""
        parts = [p for p in parts if p is not None]
        if total is None or not parts:
            return
        self.constraints.append((total, parts, derive))

    def leq(self, terms: dict, rhs: float) -> None:
        """sum(coef x cell) <= rhs, for what a reader knows only as an inequality (e.g. 'at least a quarter of
        these patients had none', from a quartile of 0). Used by the range check; None cells are ignored."""
        terms = {k: float(v) for k, v in terms.items() if k is not None and v}
        if terms:
            self.inequalities.append((terms, float(rhs)))

    def complement(self, total: object, part: object) -> object | None:
        """total = part + (an unseen remainder); returns the remainder cell."""
        if total is None or part is None:
            return None
        rest = self.hidden()
        self.add(total, [part, rest])
        return rest

    def percent_of(self, cell: object, denom: object, pct_cell: tuple | None = None) -> None:
        """A count whose percentage is of `denom`: n and p together reveal denom, so when denom is
        hidden (or a count of 1-10) the percentage is dropped. The percentage sits in the same
        'n (p%)' cell, or in its own column: pct_cell = (table name, row, column)."""
        if cell is not None and denom is not None:
            self.pct_of.append((cell, denom, pct_cell))

    def denom_hidden(self, denom: object, masked: set) -> bool:
        d = self.cells[denom]
        return denom in masked or d.state in (PRIMARY, MASKED)

    def pct_leaks(self) -> list[str]:
        """Shown percentages that, with their shown count, reveal a hidden or small denominator."""
        out = []
        for cell, denom, pct_cell in self.pct_of:
            c = self.cells[cell]
            if c.where is None or c.state != SHOWN or not c.value or not self.denom_hidden(denom, set()):
                continue
            if pct_cell is not None:
                shown = _is_number(self.tables[pct_cell[0]].at[pct_cell[1], pct_cell[2]])
            else:
                shown = bool(_PCT.match(str(self.tables[c.where[0]].at[c.where[1], c.where[2]])))
            if shown:
                out.append(f"{pct_cell or c.where}: its percentage reveals a hidden denominator "
                           f"{self.cells[denom].where or ''}")
        return out

    def link_leaks(self) -> list[str]:
        """Published cells still shown next to a hidden cell they go with (the spec's links, e.g. the % and CI
        of a hidden count, which give it back). Protection blanks them together, so this finds tables edited
        by hand or written by an older kit (review of the first real run, 2026-12-12).
        Also such a cell left EMPTY: protection blanks the p / % / CI of a cell it hides with "—", so an empty one
        would mark its hidden cell as a count of 1-10, against the one mark rule (review of the real run,
        2026-12-13: 08a's p values). That message names only the empty cell, never the hidden cell it goes with."""
        loc = plain_loc
        out, empty = [], set()
        for c in self.cells.values():
            if not c.links or c.where is None:
                continue
            text = str(self.tables[c.where[0]].at[c.where[1], c.where[2]]).strip()
            if not (text == HIDDEN_MARK or text in PRIMARY_LABELS or text.startswith("<11")):
                continue          # displayed (a % of an unknown denominator is MASKED but still shown)
            shown = [w for w in c.links if _is_shown(self.tables[w[0]].at[w[1], w[2]])]
            if shown:
                out.append(f"{loc(shown[0])}: shown next to the hidden {loc(c.where)}, which it gives back"
                           + (f" ({len(shown) - 1} more cell(s) of that row)" if len(shown) > 1 else ""))
            empty |= {w for w in c.links if _is_blank(self.tables[w[0]].at[w[1], w[2]])}
        out += [f"{loc(w)}: empty, but it goes with a hidden cell, so it must read \"{HIDDEN_MARK}\" like every hidden "
                "cell (an empty mark there tells which hidden cells are small)" for w in sorted(empty, key=str)]
        return out

    def same(self, a: object, b: object) -> None:
        """Two cells that always hold the same number (e.g. one count shown in two tables)."""
        self.add(a, [b])

    def median(self, name: str, row, col, size: object, dash_min: int = 1, priority: int = 1) -> object | None:
        """A median (or any statistic shown only from >= 11 patients) computed from `size` patients. Shown:
        size >= 11. '—' (the n < 11 rule): dash_min <= size <= 10 (dash_min = 1 where 0 patients leave the cell
        empty, as in 08a; 0 where '—' also stands for 0). Empty: size = 0. The median cell can be hidden for
        protection (kind 'median'); a hidden median gives no range."""
        if size is None:
            return None
        raw = self.tables[name].at[row, col]
        text = "" if pd.isna(raw) else str(raw).strip()
        if text == "":
            self.same(size, self.const(0))
            return None
        key = (name, row, col)
        if key not in self.cells:
            state = PRIMARY if text == HIDDEN_MARK else SHOWN
            self.cells[key] = Cell(state, MEDIAN_VALUE, where=key, kind="median", priority=priority)
        self.bounds.append((size, key, dash_min))
        return key

    # ----- solving ----------------------------------------------------------------------------------

    def _reader_knowledge(self) -> tuple[dict, dict, dict]:
        """Values a reader can work out: shown and public cells, then every sum with one unknown.
        Returns (known values, constraints per cell, which constraint gave each derived value)."""
        known = {k: c.value for k, c in self.cells.items() if c.state in (SHOWN, CONST) and c.kind != "median"}
        members = defaultdict(list)
        for i, (t, parts, derive) in enumerate(self.constraints):
            if derive:
                for m in (t, *parts):
                    members[m].append(i)
        unknown_n = [sum(m not in known for m in (t, *parts)) if d else -1 for t, parts, d in self.constraints]
        queue = [i for i, n in enumerate(unknown_n) if n == 1]
        source = {}

        def learn(cell, value, i):
            known[cell] = value
            source[cell] = i
            for j in members[cell]:
                unknown_n[j] -= 1
                if unknown_n[j] == 1:
                    queue.append(j)

        while True:
            while queue:
                i = queue.pop()
                if unknown_n[i] != 1:
                    continue
                t, parts, _ = self.constraints[i]
                missing = next(m for m in (t, *parts) if m not in known)
                if missing == t:
                    val = sum(known[p] for p in parts)
                else:
                    val = known[t] - sum(known[p] for p in parts if p != missing)
                learn(missing, val, i)
            # Counts are never negative: when a known total is already reached by its known parts,
            # every unknown part is 0 (e.g. 'Total excluded' = 0 -> each reason is 0).
            zeros = []
            for i, (t, parts, d) in enumerate(self.constraints):
                if d and unknown_n[i] >= 2 and t in known:
                    rest = known[t] - sum(known[p] for p in parts if p in known)
                    if abs(rest) < 0.5:
                        zeros.append((i, [p for p in parts if p not in known]))
            if not zeros:
                return known, members, source
            for i, unknown_parts in zeros:
                for p in unknown_parts:
                    if p not in known:
                        learn(p, 0.0, i)

    def _structure(self) -> tuple[dict, dict, list, dict]:
        """Cells that always hold the same number (g.same) form one class. Returns (class of each cell,
        members of each class, the sums between classes as (constraint, total, parts), the sums of
        each class total). Built once per set of constraints: hiding cells changes what a reader knows,
        not how the cells add up."""
        size = (len(self.constraints), len(self.cells))
        if self._structure_cache is not None and self._structure_cache[0] == size:
            return self._structure_cache[1]
        parent: dict = {}

        def find(x):
            root = x
            while parent.get(root, root) != root:
                root = parent[root]
            while x != root:
                parent[x], x = root, parent[x]
            return root

        for t, parts, derive in self.constraints:
            if derive and len(parts) == 1:
                a, b = find(t), find(parts[0])
                if a != b:
                    parent[b] = a
        rep = {k: find(k) for k in self.cells}
        members = defaultdict(list)
        for k in self.cells:
            members[rep[k]].append(k)
        sums = [(i, rep[t], tuple(rep[p] for p in parts)) for i, (t, parts, _) in enumerate(self.constraints)
                if len(parts) >= 2]
        by_total = defaultdict(list)
        for i, t, parts in sums:
            by_total[t].append((i, parts))
        self._structure_cache = (size, (rep, members, sums, by_total))
        return rep, members, sums, by_total

    def _linked_sums(self, known_cls: dict) -> list[tuple[tuple, object, tuple]]:
        """Sums that no single table states but a reader gets by putting two together: a part of one
        sum whose value is unknown, and which is the total of another sum, is replaced by that sum's
        parts (up to `linked_depth` times). E.g. funnel: first step = cohort + excluded A, and
        survival table: cohort = valid + excluded B, with the cohort hidden in both, give
        first step = valid + excluded A + excluded B, so first step - valid = A + B.
        Returns (constraints used, total class, part classes) for sums whose total is known and whose
        hidden sum differs from the sums they came from: replacing a hidden total by parts that are
        all hidden (or known to be 0) only splits the same hidden sum (still followed, for the next step)."""
        _, _, sums, by_total = self._structure()
        seen = {(t, frozenset(parts)) for _, t, parts in sums}
        frontier = [((i,), t, parts) for i, t, parts in sums if t in known_cls]
        out = []
        for _ in range(self.linked_depth):
            nxt = []
            for ids, t, parts in frontier:
                for p in dict.fromkeys(parts):            # ordered: protect() must be repeatable
                    if p in known_cls:
                        continue                          # a known part adds no new hidden sum
                    for j, sub in by_total.get(p, ()):
                        if j in ids:
                            continue
                        new = list(parts)
                        new.remove(p)
                        new += sub
                        key = (t, frozenset(new))
                        if t in new or len(key[1]) != len(new) or key in seen:
                            continue
                        seen.add(key)
                        nxt.append((ids + (j,), t, tuple(new)))
                        if any(known_cls.get(q, 0) for q in sub):   # a known part of 0 changes nothing
                            out.append(nxt[-1])
            frontier = nxt
        return out

    def problems(self, deep: bool = True) -> list[dict]:
        """Every way a reader can get a count of 1-10 that is not shown. The quick checks first (single values,
        sums of hidden cells, linked sums, pins by the medians); when they find nothing and deep=True, the range
        check over all tables (linear programming)."""
        known, _, _ = self._reader_knowledge()
        out = self._quick_problems(known)
        if deep and not out:
            out = self._range_problems(known)
        return out

    def all_problems(self) -> list[dict]:
        """The quick checks and the range check together (the audit lists every problem, not the first kind).
        Shown numbers that contradict the sums also set ranges_inconsistent (the audit then fails closed)."""
        known, _, _ = self._reader_knowledge()
        if self.contradicted(known):
            self.ranges_inconsistent = True
        return self._quick_problems(known) + self._range_problems(known)

    def contradicted(self, known: dict | None = None) -> bool:
        """Do the shown numbers contradict a sum or an inequality where the range check cannot see it, because every
        count involved is shown or worked out (review 2026-12-14: the range check only runs over unseen counts)? A
        count worked out below 0, a sum whose total is below its known parts, or one whose members are all known
        but do not add up: a file edited by hand, files of different runs, or a rule that does not hold at a site."""
        if known is None:
            known, _, _ = self._reader_knowledge()
        if any(v < -0.5 for v in known.values()):
            return True
        for t, parts, _ in self.constraints:
            if t not in known:
                continue
            got = sum(known[p] for p in parts if p in known)
            if got > known[t] + 0.5 or (all(p in known for p in parts) and abs(known[t] - got) > 0.5):
                return True
        for terms, rhs in self.inequalities:
            if all(k in known for k in terms) and sum(c * known[k] for k, c in terms.items()) > rhs + 0.5:
                return True
        return False

    def near(self, cell: object, n: int = 4, max_steps: int = 4) -> list[tuple]:
        """Up to n table cells in the sums nearest to a cell (to say where an unseen count sits, never its value).
        Study-wide counts sit behind other unseen counts, so the search goes up to max_steps sums away."""
        rows = [(t, *parts) for t, parts, _ in self.constraints] + [tuple(terms) for terms, _ in self.inequalities]
        by_cell = defaultdict(list)
        for i, members in enumerate(rows):
            for m in members:
                by_cell[m].append(i)
        out, seen, frontier = [], {cell}, [cell]
        for _ in range(max_steps):
            nxt = []
            for c in frontier:
                for i in by_cell.get(c, ()):
                    for m in rows[i]:
                        if m in seen:
                            continue
                        seen.add(m)
                        w = self.cells[m].where
                        if w is None:
                            nxt.append(m)
                        elif w not in out:
                            out.append(w)
            if len(out) >= n or not nxt:
                break
            frontier = nxt
        return out[:n]

    def _quick_problems(self, known: dict) -> list[dict]:
        out = []
        for k, c in self.cells.items():
            if c.state in (PRIMARY, MASKED, HIDDEN) and k in known:
                v = known[k]
                if c.state == PRIMARY or is_small(round(v)):
                    out.append({"kind": "cell", "cell": k, "value": v, "id": ("cell", k)})
        rep, members, _, _ = self._structure()
        reported = set()                  # hidden groups already flagged: one problem per group of cells
        for i, (t, parts, _) in enumerate(self.constraints):
            if t not in known:
                continue
            hidden_parts = [p for p in parts if p not in known]
            if len(hidden_parts) >= 2:
                s = known[t] - sum(known[p] for p in parts if p in known)
                if is_small(round(s)):
                    out.append({"kind": "sum", "constraints": [i], "cells": hidden_parts, "value": s, "id": ("sum", i)})
                    reported.add(frozenset(rep[p] for p in hidden_parts))
        known_cls = {rep[k]: v for k, v in known.items()}
        for ids, t, parts in self._linked_sums(known_cls):
            hidden = frozenset(p for p in parts if p not in known_cls)
            if len(hidden) >= 2 and hidden not in reported:
                s = known_cls[t] - sum(known_cls[p] for p in parts if p in known_cls)
                if is_small(round(s)):
                    reported.add(hidden)
                    shown_as = [next((m for m in members[h] if self.cells[m].where is not None), h)
                                for h in parts if h in hidden]
                    out.append({"kind": "sum", "constraints": list(ids), "cells": shown_as, "value": s,
                                "id": ("linked", hidden)})
        if self.bounds:
            out += self._bound_problems(known)
        return out

    # ----- the range check (linear programming over all tables) -------------------------------------

    def _lp_rows(self, known: dict) -> tuple[list, list]:
        """Every sum and inequality over the counts a reader cannot see, with the known counts moved to the
        right-hand side: ([(terms, rhs)] equalities, [(terms, rhs)] '<=' rows); terms = {cell: coefficient}."""
        def row(pairs, rhs):
            terms = defaultdict(float)
            for m, coef in pairs:
                if m in known:
                    rhs -= coef * known[m]
                else:
                    terms[m] += coef
            return {m: v for m, v in terms.items() if abs(v) > 1e-12}, rhs

        eq = [row(((t, 1.0), *((p, -1.0) for p in parts)), 0.0) for t, parts, _ in self.constraints]
        ub = [row(terms.items(), rhs) for terms, rhs in self.inequalities]
        return [r for r in eq if r[0]], [r for r in ub if r[0]]

    @staticmethod
    def _components(eq: list, ub: list) -> list[tuple[list, list, list]]:
        """Groups of unseen counts linked by the rows: [(cells, equality rows, '<=' rows)], in a fixed order."""
        parent: dict = {}

        def find(x):
            root = x
            while parent[root] != root:
                root = parent[root]
            while parent[x] != root:
                parent[x], x = root, parent[x]
            return root

        for terms, _ in eq + ub:
            ks = list(terms)
            for k in ks:
                parent.setdefault(k, k)
            for k in ks[1:]:
                a, b = find(ks[0]), find(k)
                if a != b:
                    parent[b] = a
        order, comps = [], {}
        for kind, rows in (("eq", eq), ("ub", ub)):
            for r in rows:
                root = find(next(iter(r[0])))
                if root not in comps:
                    comps[root] = ({}, [], [])
                    order.append(root)
                cells, ceq, cub = comps[root]
                (ceq if kind == "eq" else cub).append(r)
                for k in r[0]:
                    cells.setdefault(k, None)
        return [(list(comps[r][0]), comps[r][1], comps[r][2]) for r in order]

    def _bounds(self, cells: list) -> tuple[dict, dict]:
        """(lowest, highest) a reader knows for each count before any sum: a '—' count is never 0; a shown median
        comes from >= 11 patients, and one hidden by this run for the n < 11 rule from dash_min to 10 (a '—' median
        of a published table may be protection, so it says nothing; see Grid.median)."""
        lo = {k: (1.0 if self._never_zero(k) else 0.0) for k in cells}
        hi = {k: math.inf for k in cells}
        for size, med, dash_min in self.bounds:
            if size not in lo:
                continue
            if self.cells[med].state in (SHOWN, CONST):
                lo[size] = max(lo[size], float(MIN_CELL))
            elif self.cells[med].state == PRIMARY:
                lo[size], hi[size] = max(lo[size], float(dash_min)), min(hi[size], float(MIN_CELL - 1))
        return lo, hi

    @staticmethod
    def _component_ranges(cells: list, eq: list, ub: list, lo: dict, hi: dict) -> list | None:
        """[(cell, value)] for the cells of one group that can be calculated and are 1-10 (lowest = highest);
        None if the rows contradict each other. Cells that can reach 11 cannot be such a count: they are
        found in a few batches (maximise the sum of min(cell, 11) over the cells not yet cleared); the rest
        are solved one by one (highest, then lowest)."""
        n = len(cells)
        col = {k: j for j, k in enumerate(cells)}

        def matrix(rows, width):
            data, ri, ci = [], [], []
            for i, (terms, _) in enumerate(rows):
                for k, v in terms.items():
                    data.append(v)
                    ri.append(i)
                    ci.append(col[k])
            return coo_matrix((data, (ri, ci)), shape=(len(rows), width)).tocsr()

        a_eq = matrix(eq, n) if eq else None
        b_eq = np.array([r for _, r in eq]) if eq else None
        a_ub = matrix(ub, n) if ub else None
        b_ub = np.array([r for _, r in ub]) if ub else None
        bounds = [(lo[k], None if hi[k] == math.inf else hi[k]) for k in cells]
        if any(b is not None and b < a - LP_TOL for a, b in bounds):
            return None

        def solve(c, extra_ub=None, extra_b=None, extra_bounds=()):
            width = len(c)
            pad = lambda m: None if m is None else hstack([m, coo_matrix((m.shape[0], width - n))]).tocsr()  # noqa: E731
            A_eq = pad(a_eq) if width > n else a_eq
            A_ub = pad(a_ub) if width > n else a_ub
            b_u = b_ub
            if extra_ub is not None:
                A_ub = extra_ub if A_ub is None else vstack([A_ub, extra_ub]).tocsr()
                b_u = extra_b if b_u is None else np.concatenate([b_u, extra_b])
            return linprog(c, A_ub=A_ub, b_ub=b_u, A_eq=A_eq, b_eq=b_eq, bounds=bounds + list(extra_bounds),
                           method="highs")

        left = list(cells)
        while left:
            m = len(left)
            sel = coo_matrix((-np.ones(m), (np.arange(m), [col[k] for k in left])), shape=(m, n))
            link = hstack([sel, identity(m)]).tocsr()            # y_i - x_i <= 0
            res = solve(np.concatenate([np.zeros(n), -np.ones(m)]), link, np.zeros(m),
                        [(0.0, float(MIN_CELL))] * m)
            if res.status == 2:
                return None
            if res.status != 0:
                break
            reached = {k for k, y in zip(left, res.x[n:]) if y >= MIN_CELL - LP_TOL}
            if not reached:
                break
            left = [k for k in left if k not in reached]
        out = []
        for k in left:
            c = np.zeros(n)
            c[col[k]] = -1.0
            res = solve(c)
            if res.status == 2:
                return None
            if res.status != 0 or -res.fun >= MIN_CELL - LP_TOL:   # unbounded, or can reach 11
                continue
            c[col[k]] = 1.0
            low = solve(c)
            if low.status != 0:
                continue
            a, b = math.ceil(low.fun - LP_TOL), math.floor(-res.fun + LP_TOL)
            if a == b and 1 <= a < MIN_CELL:          # one whole number: the count can be calculated
                out.append((k, a))
        return out

    def _range_problems(self, known: dict, cells: set | None = None) -> list[dict]:
        """Counts a reader cannot see that the range check calculates as 1-10 (cells: only the groups holding
        these cells)."""
        eq, ub = self._lp_rows(known)
        out = []
        for comp, ceq, cub in self._components(eq, ub):
            if cells is not None and not cells.intersection(comp):
                continue
            lo, hi = self._bounds(comp)
            key = (tuple(comp), tuple(r for _, r in ceq), tuple(r for _, r in cub),
                   tuple(lo[k] for k in comp), tuple(hi[k] for k in comp))
            if key not in self._range_cache:
                self._range_cache[key] = self._component_ranges(comp, ceq, cub, lo, hi)
            found = self._range_cache[key]
            if found is None:                     # the shown numbers contradict each other: flag nothing here
                self.ranges_inconsistent = True
                continue
            out += [{"kind": "range", "cell": k, "value": v, "id": ("range", k)} for k, v in found]
        return out

    def _range_candidates(self, problem: dict, known: dict, source: dict) -> dict[object, int]:
        """Shown cells whose hiding could widen a range problem (cell -> sums away): the shown cells in the sums
        around its group of unseen counts, the shown cells a derived count there was worked out from, and the
        shown medians of its counts (every shown median as a last resort)."""
        by_cell = defaultdict(list)
        rows = [(t, *parts) for t, parts, _ in self.constraints] + [tuple(terms) for terms, _ in self.inequalities]
        for i, members in enumerate(rows):
            for m in members:
                by_cell[m].append(i)
        bounded = defaultdict(list)
        for size, med, _ in self.bounds:
            bounded[size].append(med)
        found, frontier, seen, derived = {}, [problem["cell"]], {problem["cell"]}, {}
        for dist in range(1, 12):
            nxt = []
            for m in frontier:
                for med in bounded.get(m, ()):
                    if self.cells[med].state == SHOWN:
                        found.setdefault(med, dist)
                for i in by_cell.get(m, ()):
                    for q in rows[i]:
                        c = self.cells[q]
                        if c.state == SHOWN and c.kind != "median" and c.value not in (0, None):
                            found.setdefault(q, dist)
                        elif q in known and q in source:
                            derived.setdefault(q, dist)
                        elif q not in known and q not in seen:
                            seen.add(q)
                            nxt.append(q)
            frontier = nxt
        for q, dist in derived.items():           # a derived count: the shown cells it was worked out from
            more = self._candidates({"kind": "cell", "cell": q}, known, source)
            for k, d in more.items():
                found.setdefault(k, dist + d)
        for _, med, _ in self.bounds:
            if self.cells[med].state == SHOWN:
                found.setdefault(med, 99)
        return found

    def _still_in_range(self, cell: object) -> bool:
        """Is this count still flagged by the range check (or now known outright)?"""
        known, _, _ = self._reader_knowledge()
        if cell in known:
            return True
        return any(p["cell"] == cell for p in self._range_problems(known, cells={cell}))

    # ----- ranges (medians) -------------------------------------------------------------------------

    def _local(self) -> tuple[list[int], dict]:
        """Constraints within bound_depth sums of a median-bounded count, and the constraints of each cell."""
        key = (len(self.constraints), len(self.bounds))
        if self._local_cache is not None and self._local_cache[0] == key:
            return self._local_cache[1]
        by_cell = defaultdict(list)
        for i, (t, parts, _) in enumerate(self.constraints):
            for m in (t, *parts):
                by_cell[m].append(i)
        cells, picked = {b[0] for b in self.bounds}, set()
        for _ in range(self.bound_depth):
            new = {i for c in cells for i in by_cell.get(c, ())} - picked
            picked |= new
            cells |= {m for i in new for m in (self.constraints[i][0], *self.constraints[i][1])}
        out = (sorted(picked), by_cell)
        self._local_cache = (key, out)
        return out

    def _never_zero(self, k: object) -> bool:
        """A hidden table count a reader sees as '—': never 0 (zeros are always shown, and protection only
        hides counts above 0). Can be 0: an empty cell; a % whose denominator is not shown, whether the % is
        shown or '—' (a % goes with its hidden denominator whatever its count, e.g. 09g's curve of a hidden
        pattern); a cell of a table that hides zeros too (Grid.may_be_zero: Table 1). Buddy test round 2,
        2026-12-13: read as 1 or more, those made a correct small site's sums contradict each other, so the range
        check could not run."""
        c = self.cells[k]
        if c.where is None or c.kind == "median" or k in self.zero_possible:
            return False
        if c.kind == "pct" and not (c.denom in self.cells and self.cells[c.denom].state in (SHOWN, CONST)):
            return False
        if c.state == MASKED and c.value:                  # hidden for protection in this run
            return True
        raw = self.tables[c.where[0]].at[c.where[1], c.where[2]]
        text = "" if raw is None or (not isinstance(raw, str) and pd.isna(raw)) else str(raw).strip()
        return c.state in (PRIMARY, MASKED) and (text == HIDDEN_MARK or text in PRIMARY_LABELS
                                                 or text.startswith("<11"))

    def _ranges(self, known: dict, with_medians: bool) -> tuple[dict, dict] | None:
        """(lowest, highest) value of each cell near the medians that a reader can work out from the shown
        numbers, 'a hidden count is never 0' and (with_medians) the medians. None if inconsistent."""
        idx, by_cell = self._local()
        lo, hi = {}, {}

        def init(m):
            if m in lo:
                return
            if m in known:
                lo[m] = hi[m] = float(known[m])
            else:
                lo[m] = 1.0 if self._never_zero(m) else 0.0
                hi[m] = math.inf

        for i in idx:
            t, parts, _ = self.constraints[i]
            for m in (t, *parts):
                init(m)
        if with_medians:
            for size, med, dash_min in self.bounds:
                init(size)
                st = self.cells[med].state
                if st in (SHOWN, CONST):
                    lo[size] = max(lo[size], float(MIN_CELL))
                elif st == PRIMARY:
                    lo[size], hi[size] = max(lo[size], float(dash_min)), min(hi[size], float(MIN_CELL - 1))
                if lo[size] > hi[size] + 1e-9:
                    return None
        local = set(idx)
        queue, queued = list(idx), set(idx)
        steps = 0
        while queue and steps < 200_000:
            i = queue.pop()
            queued.discard(i)
            steps += 1
            t, parts, _ = self.constraints[i]
            changed = []
            slo = sum(lo[p] for p in parts)
            n_inf = sum(hi[p] == math.inf for p in parts)
            fin = sum(hi[p] for p in parts if hi[p] != math.inf)
            shi = math.inf if n_inf else fin
            if slo > lo[t] + 1e-9:
                lo[t] = slo
                changed.append(t)
            if shi < hi[t] - 1e-9:
                hi[t] = shi
                changed.append(t)
            for p in parts:
                o_lo = slo - lo[p]
                o_hi = math.inf if (n_inf - (hi[p] == math.inf)) > 0 else fin - (hi[p] if hi[p] != math.inf else 0.0)
                if o_hi != math.inf:                    # part >= total's lowest - the others' highest
                    new_lo = float(math.ceil(lo[t] - o_hi - 1e-9))
                    if new_lo > lo[p] + 1e-9:
                        lo[p] = new_lo
                        changed.append(p)
                if hi[t] != math.inf:                   # part <= total's highest - the others' lowest
                    new_hi = float(math.floor(hi[t] - o_lo + 1e-9))
                    if new_hi < hi[p] - 1e-9:
                        hi[p] = new_hi
                        changed.append(p)
            for m in changed:
                if lo[m] > hi[m] + 1e-9:
                    return None
                for j in by_cell.get(m, ()):
                    if j in local and j not in queued:
                        queue.append(j)
                        queued.add(j)
        return lo, hi

    def _bound_problems(self, known: dict) -> list[dict]:
        """Hidden cells whose range shrinks to one value of 1-10 because of the medians (not without them)."""
        with_m = self._ranges(known, True)
        if with_m is None:                      # inconsistent: nothing reliable to flag (see ranges_inconsistent)
            self.ranges_inconsistent = True
            return []
        lo, hi = with_m
        pinned = []
        for k in lo:
            c = self.cells[k]
            if c.state not in (PRIMARY, MASKED, HIDDEN) or k in known or c.kind == "median":
                continue
            if abs(lo[k] - hi[k]) < 0.5 and (c.state == PRIMARY or is_small(round(lo[k]))):
                pinned.append(k)
        if not pinned:
            return []
        base = self._ranges(known, False)       # pinned without the medians too: a sum problem covers it
        if base is None:
            self.ranges_inconsistent = True
            return []
        blo, bhi = base
        return [{"kind": "bound", "cell": k, "value": lo[k], "id": ("bound", k)}
                for k in pinned if not abs(blo[k] - bhi[k]) < 0.5]

    def _bound_candidates(self, problem: dict) -> dict[object, int]:
        """Shown medians and counts near a range problem (cell -> sums away); every hideable shown median
        is a last resort."""
        _, by_cell = self._local()
        found, frontier, seen = {}, {problem["cell"]}, set()
        bounded = defaultdict(list)
        for size, med, _ in self.bounds:
            bounded[size].append(med)
        for dist in range(1, self.bound_depth + 3):
            nxt = set()
            for m in frontier:
                for med in bounded.get(m, ()):
                    if self.cells[med].state == SHOWN:
                        found.setdefault(med, dist)
                for i in by_cell.get(m, ()):
                    if i in seen:
                        continue
                    seen.add(i)
                    t, parts, _ = self.constraints[i]
                    for q in (t, *parts):
                        c = self.cells[q]
                        if c.state == SHOWN and c.kind != "median" and c.value not in (0, None):
                            found.setdefault(q, dist)
                        nxt.add(q)
            frontier = nxt - frontier
        for _, med, _ in self.bounds:
            if self.cells[med].state == SHOWN:
                found.setdefault(med, 99)
        return found

    def _candidates(self, problem: dict, known: dict, source: dict) -> dict[object, int]:
        """Shown cells on the derivation of this problem (cell -> steps back along it)."""
        starts = [source.get(problem["cell"])] if problem["kind"] == "cell" else problem["constraints"]
        frontier, done, found, dist = [s for s in starts if s is not None], set(), {}, 1
        while frontier:
            nxt = []
            for i in frontier:
                if i in done:
                    continue
                done.add(i)
                t, parts, _ = self.constraints[i]
                for m in (t, *parts):
                    c = self.cells[m]
                    if c.state == SHOWN and c.value not in (0, None):
                        found.setdefault(m, dist)
                    elif m in source and source[m] not in done:   # a derived value: follow how it was derived
                        nxt.append(source[m])
            frontier, dist = nxt, dist + 1
        return found

    def protect(self, max_rounds: int = 10_000, try_n: int = 40) -> list[object]:
        """Hide shown cells until no problem is left; returns the cells hidden for protection.
        Each round takes the first problem and hides the shown cell on its derivation that
        (1) removes that problem, (2) has the lowest priority, (3) leaves the fewest problems,
        (4) is closest to it, (5) is smallest. Pinned cells are candidates only when no other cell is."""
        masked = []
        for _ in range(max_rounds):
            probs = self.problems()
            if not probs:
                # Clean-up: show again every hidden cell that turned out not to be needed
                # (most important / largest first), so as few cells as possible stay hidden.
                for c in sorted(masked, key=lambda m: (-self.cells[m].priority, -(self.cells[m].value or 0))):
                    self.cells[c].state = SHOWN
                    if self.problems():
                        self.cells[c].state = MASKED
                return [c for c in masked if self.cells[c].state == MASKED]
            target = probs[0]
            known, _, source = self._reader_knowledge()
            if target["kind"] == "bound":
                cand = self._bound_candidates(target)
            elif target["kind"] == "range":
                cand = self._range_candidates(target, known, source)
            else:
                cand = self._candidates(target, known, source)
            cand = {m: v for m, v in cand.items() if not self.cells[m].pinned} or cand   # pinned: last resort
            if not cand:
                # The location only, never the value (a site may paste this message into an e-mail).
                where = (self.cells[target["cell"]].where if target["kind"] in ("cell", "range", "bound")
                         else [self.cells[k].where for k in target["cells"]][:4])
                raise ValueError(f"Cannot protect {where or 'an unseen count'}: no shown cell breaks the "
                                 "derivation. Check the table spec in utils/disclosure_specs.py.")
            ranked = sorted(cand, key=lambda m: (self.cells[m].priority, cand[m], self.cells[m].value, str(m)))[:try_n]
            best, best_key = None, None
            for c in ranked:
                self.cells[c].state = MASKED
                after = self.problems(deep=False)          # the quick checks; the range check only for the target
                if target["kind"] == "range":
                    fixes = not self._still_in_range(target["cell"])
                else:
                    fixes = all(p["id"] != target["id"] for p in after)
                self.cells[c].state = SHOWN
                key = (not fixes, self.cells[c].priority, len(after), cand[c], self.cells[c].value)
                if best_key is None or key < best_key:
                    best, best_key = c, key
            self.cells[best].state = MASKED
            masked.append(best)
        raise RuntimeError("complementary suppression did not converge")

    def apply(self, masked: list[object]) -> dict[str, pd.DataFrame]:
        """Tables with the masked cells replaced (text cells) or blanked (numeric cells)."""
        out = {n: df.copy() for n, df in self.tables.items()}

        def blank(name, row, col, kind):
            # The same mark as a count of 1-10, in text and numeric columns alike (one mark rule).
            df = out[name]
            if df[col].dtype != object:
                df[col] = df[col].astype(object)
            df.at[row, col] = HIDDEN_MARK

        for k in masked:
            c = self.cells[k]
            if c.where is not None:
                blank(*c.where, c.kind)
            for name, row, col in c.links:
                blank(name, row, col, "pct")
        # A shown count whose denominator is hidden would give the denominator back with its %: drop the %.
        hidden = set(masked)
        for cell, denom, pct_cell in self.pct_of:
            c = self.cells[cell]
            if c.where is None or cell in hidden or not self.denom_hidden(denom, hidden):
                continue
            if pct_cell is not None:           # the % in its own column (e.g. 06c)
                if c.state == SHOWN and c.value:
                    blank(*pct_cell, "pct")
                continue
            name, row, col = c.where
            m = _PCT.match(str(out[name].at[row, col]))
            if m:
                out[name].at[row, col] = f"{m.group(1)} (—)"
        return out


def _is_blank(raw) -> bool:
    """An empty cell (as read from the CSV: NaN, or a blank text)."""
    return raw is None or (not isinstance(raw, str) and pd.isna(raw)) or str(raw).strip() == ""


def _is_number(raw) -> bool:
    """A displayed number (not empty, not the hidden mark)."""
    if raw is None or (not isinstance(raw, str) and pd.isna(raw)):
        return False
    try:
        float(str(raw).replace(",", "").strip())
    except ValueError:
        return False
    return True


def _is_shown(raw) -> bool:
    """A displayed value: not empty and not a hidden mark - a number, or a text such as a P value of '<0.001'
    (Grid.link_leaks; PHI audit, 2026-12-13: _is_number missed it)."""
    if _is_blank(raw):
        return False
    text = str(raw).strip()
    return not (text == HIDDEN_MARK or text in PRIMARY_LABELS or text.startswith("<11"))


def parse_count(raw, nan: str = "primary") -> tuple[str | None, float | None]:
    """(state, value) of one displayed count."""
    if raw is None or (not isinstance(raw, str) and pd.isna(raw)):
        return (PRIMARY, None) if nan == "primary" else (None, None)
    if isinstance(raw, (int, float, np.integer, np.floating)):
        return SHOWN, float(raw)
    s = str(raw).strip()
    if s in PRIMARY_LABELS or s.startswith("<11"):
        return PRIMARY, None
    if s in (SECONDARY, SECONDARY_NPCT):
        return MASKED, None
    m = _LEADING_INT.match(s)
    if m:
        return SHOWN, float(m.group(1).replace(",", ""))
    if s == "" and nan == "primary":
        return PRIMARY, None
    return None, None
