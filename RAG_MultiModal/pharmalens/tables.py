"""Tables in PDFs -> table chunks (milestone 2).

Steps, per document (parse.py drives them, because it knows the outline):
  1. detect   PyMuPDF find_tables() on the pages where tables are wanted. Slow
              (about 1 s a page), so results are cached in data/tables/<file>.json.
  2. place    each table takes the section path and caption of the text above it.
  3. merge    a table continued on the next page is joined to its first part. When
              only the header is on the first page (and the detector split it into
              the wrong columns), the header is rebuilt from the words' positions
              over the body's columns.
  4. check    tables the detector got wrong are rejected and their page text is kept
              as ordinary text chunks. The worst case is merged columns: several
              numbers stacked in one cell can no longer be matched to their column.
  5. render   accepted tables become markdown (what the answer model reads) plus one
              sentence per row (what gets embedded), split by rows into pieces that
              each repeat the header.
Nothing here is specific to FDA labels.
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

CACHE_VERSION = 2    # 2: column x-ranges and row y-ranges are cached too

# "Table 4:", "TABLE 12", "p Table 6:" (a stray footnote letter before it is allowed).
CAPTION = re.compile(r"\b(?:Table|TABLE)\s+[A-Z]?\d+[A-Za-z]?\b")
CAPTION_MAX_START = 3          # room for ")] " before it; "See Table 4 for ..." is a reference, not a caption
BARE_NUMBER = re.compile(r"^[-\u2212\u2013+]?\d[\d,]*(?:\.\d+)?%?$")   # "7.9", "-0.7", "12%"
ARM_SIZE = re.compile(r"\b[nN]\s*=\s*\d")                             # "n=224", "N = 176"
RANGE = re.compile(r"\d%?\s+(?:to|and|or)\s+[-\u2212+]?\d")          # "-7.0% to +3.1%": one value, not two
MAX_CELL_CHARS = 500           # a longer cell is a page or box frame drawn around text (BYETTA p7)
SEARCH_CAPTION_CHARS = 120     # caption length used in the embedded text
MAX_LABEL_CHARS = 150         # column labels are cut here, so a header never fills a piece
LABEL_MAX_CHARS = 50          # longer cells are sentences (data), never column labels
LEADING_NUMBER = re.compile(r"^[-\u2212\u2013+(<>\u2264\u2265]?\s*\d")  # "23 (5.2)", "-0.7", "(12)", "<1"


@dataclass
class Table:
    page: int                                   # 1-based, first page of the table
    bbox: tuple[float, float, float, float]     # on the first page
    rows: list[list[str | None]]                # raw cells; None = covered by a spanning cell
    caption: str = ""
    own_caption: bool = False                   # caption found next to this table (not inherited)
    section: object = None                      # parse.Section
    lines_above: int = 0                        # text lines between the table and the page top / previous table
    lines_below: int = 0                        # text lines between the table and the page bottom / next table
    text_above: list[str] = field(default_factory=list)   # those lines (when no other table is in between)
    text_below: list[str] = field(default_factory=list)
    areas: list[tuple[int, tuple]] = field(default_factory=list)   # (page, bbox) of every piece
    cols: list = field(default_factory=list)    # [x0, x1] of each column (None if unknown)
    row_y: list = field(default_factory=list)   # [y0, y1] of each row

    def __post_init__(self):
        if not self.areas:
            self.areas = [(self.page, tuple(self.bbox))]

    @property
    def n_cols(self) -> int:
        return max((len(r) for r in self.rows), default=0)


# ---------------------------------------------------------------- 1. detect

def detect(pdf, pages: list[int], cache_file: Path | None = None) -> list[Table]:
    """Tables on the given 1-based pages, in page and top-to-bottom order.

    The cache is per page and tied to the PDF's size and modification time, so
    a re-downloaded PDF or a page not seen before is detected again.
    """
    src = Path(pdf.name)
    stamp = {"version": CACHE_VERSION, "size": src.stat().st_size, "mtime": src.stat().st_mtime_ns}
    cached: dict[str, list] = {}
    if cache_file and cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if all(data.get(k) == v for k, v in stamp.items()):
            cached = data["pages"]

    todo = [p for p in pages if str(p) not in cached]
    for p in todo:
        found = []
        for t in pdf[p - 1].find_tables().tables:
            geometry = t.rows            # a computed property in PyMuPDF: read it once
            found.append({"bbox": list(t.bbox), "rows": t.extract(),
                          "cols": _column_ranges(geometry, t.col_count),
                          "row_y": [[r.bbox[1], r.bbox[3]] for r in geometry]})
        cached[str(p)] = found
    if cache_file and todo:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({**stamp, "pages": cached}), encoding="utf-8")

    out = []
    for p in pages:
        for t in sorted(cached[str(p)], key=lambda t: t["bbox"][1]):
            out.append(Table(page=p, bbox=tuple(t["bbox"]), rows=t["rows"],
                             cols=t.get("cols", []), row_y=t.get("row_y", [])))
    return out


def _column_ranges(rows, col_count: int) -> list:
    """[x0, x1] of each column of a PyMuPDF table, from its rows' cell rectangles."""
    out = []
    for j in range(col_count):
        rects = [r.cells[j] for r in rows if j < len(r.cells) and r.cells[j]]
        out.append([min(c[0] for c in rects), max(c[2] for c in rects)] if rects else None)
    return out


# ---------------------------------------------------------------- 2. caption

def find_caption(lines_above: list[str], rows: list[list]) -> tuple[str, list[list]]:
    """Caption from the last few lines above the table, else from its first row.

    Returns (caption, rows); the first row is dropped when it was the caption.
    The caption may wrap, so the "Table N" line and the lines after it are joined.
    """
    window = lines_above[-4:]
    for i in range(len(window) - 1, -1, -1):
        m = CAPTION.search(window[i])
        if m and m.start() <= CAPTION_MAX_START:
            return " ".join([window[i][m.start():]] + window[i + 1:])[:300].strip(), rows
    if rows:
        first = " ".join(_cell(c) for c in rows[0] if _cell(c))
        m = CAPTION.search(first)
        if m and m.start() <= CAPTION_MAX_START:
            return first[m.start():][:300].strip(), rows[1:]
    return "", rows


# ---------------------------------------------------------------- 3. merge

def merge_continuations(tables: list[Table], max_gap_lines: int = 3) -> list[Table]:
    """Join a table that continues on the next page to the part before it.

    A continuation: next page, no caption of its own, same number of columns,
    same section, and (almost) no text between the two parts. A repeated header
    row is dropped.

    A caption can start at the bottom of the previous page while its table sits on
    the next page ("Table 3: ... in a 5-Year Trial" / "of Adults with Type 2
    Diabetes"). Then the table is a new one and takes that caption.
    """
    out: list[Table] = []
    for t in tables:
        prev = out[-1] if out else None
        if prev and t.page == prev.areas[-1][0] + 1 and not t.own_caption:
            tail_caption = find_caption(prev.text_below, [])[0]
            if tail_caption:
                t.caption = " ".join([tail_caption] + t.text_above)[:300].strip()
                t.own_caption = True
                out.append(t)
                continue
        if (prev and t.page == prev.areas[-1][0] + 1 and not t.own_caption
                and prev.lines_below <= max_gap_lines and t.lines_above <= max_gap_lines
                and prev.n_cols == t.n_cols and prev.section == t.section):
            rows = t.rows
            if rows and prev.rows and _norm(rows[0]) == _norm(prev.rows[0]):
                rows = rows[1:]
            prev.rows = prev.rows + rows
            prev.areas = prev.areas + t.areas
            prev.lines_below, prev.text_below = t.lines_below, t.text_below
            continue
        out.append(t)
    return out


def header_like(row: list) -> bool:
    """A row of column labels: first cell empty, some labels, and no values
    (bare numbers or group sizes). "| | | bid | 500 mg bid |" is one; "| | N = 165 |" is not."""
    cells = [_cell(c) for c in row]
    return (bool(cells) and not cells[0] and any(cells[1:])
            and not any(BARE_NUMBER.match(c) or ARM_SIZE.search(c) for c in cells if c))


def is_header_piece(a: Table, b: Table, max_gap_lines: int = 3) -> bool:
    """Is `a` only the header of the table `b` that starts on the next page?

    JANUVIA Table 8: its header row sits alone at the bottom of page 17 (detected
    with the wrong columns), its body starts page 18, and the header's wrapped last
    words ("bid") form page 18's first row. Same columns and a data row first is
    the ordinary continuation case, left to merge_continuations.
    """
    labels_only = not any(BARE_NUMBER.match(_cell(c)) for r in a.rows for c in r if c)   # "(N=235)" is fine
    return (b.page == a.areas[-1][0] + 1 and len(a.rows) <= 2 and labels_only and not b.own_caption
            and a.lines_below <= max_gap_lines and b.lines_above <= max_gap_lines
            and any(b.cols) and bool(b.rows)
            and (a.n_cols != b.n_cols or header_like(b.rows[0])))


def assign_words(words: list[tuple], cols: list) -> list[str]:
    """Rebuild a header row: put each word (x0, y0, x1, y1, text) in the column it
    sits over, then read each column top to bottom, left to right.

    A word between columns goes to the nearest one. A word repeated where the header
    crosses the page ("bid" at the foot of one page and the top of the next) is kept once.
    """
    known = [j for j, c in enumerate(cols) if c]
    buckets: list[list] = [[] for _ in cols]
    for x0, y0, x1, y1, text in words:
        xc = (x0 + x1) / 2
        inside = [j for j in known if cols[j][0] - 2 <= xc <= cols[j][1] + 2]
        j = inside[0] if inside else min(known, key=lambda k: abs(xc - (cols[k][0] + cols[k][1]) / 2))
        buckets[j].append((y0, x0, text))
    out = []
    for b in buckets:
        b.sort()
        lines, line_y = [], None
        for y0, x0, text in b:                 # group words into lines by their top
            if line_y is None or y0 - line_y > 3:
                lines.append([])
                line_y = y0
            lines[-1].append((x0, text))
        tokens: list[str] = []
        for line in lines:
            for _x, text in sorted(line):
                if not tokens or tokens[-1] != text:
                    tokens.append(text)
        out.append(" ".join(tokens))
    return out


def join_split_header(a: Table, b: Table, header: list[str], drop_first_row: bool) -> Table:
    """Make `b` the whole table: rebuilt header, then its rows. It takes the header
    piece's caption, page and section, and covers both pieces' areas."""
    b.rows = [header] + (b.rows[1:] if drop_first_row else b.rows)
    b.caption, b.own_caption = a.caption, a.own_caption
    b.areas = a.areas + b.areas
    b.page, b.bbox, b.section = a.page, a.bbox, a.section
    b.lines_above, b.text_above = a.lines_above, a.text_above
    return b


# ---------------------------------------------------------------- 4. check

def stacked_cells(rows: list[list]) -> int:
    """Cells holding values of several columns, a sign the detector merged columns:
    mostly bare numbers ("468 470 469 469", "0.4\\n0.4") or two group sizes
    ("JARDIANCE 10 JARDIANCE 25 mg (n=224) mg (n=223)"). One value with its
    confidence interval or percentage ("23 (5.2)", "-0.7 (-0.9, -0.6)") is fine."""
    n = 0
    for row in rows:
        for c in row:
            if not c or RANGE.search(str(c)):
                continue
            tokens = str(c).split()
            bare = sum(bool(BARE_NUMBER.match(tok)) for tok in tokens)
            if (bare >= 2 and bare / len(tokens) >= 0.6) or len(ARM_SIZE.findall(str(c))) >= 2:
                n += 1
    return n


def problems(t: Table) -> list[str]:
    """Why a table should not be trusted; empty when it is fine."""
    cells = [c for r in t.rows for c in r]
    filled = sum(1 for c in cells if c and str(c).strip()) / (len(cells) or 1)
    issues = []
    if len(t.rows) < 2:
        issues.append("fewer than 2 rows")
    if t.n_cols < 2:
        issues.append("single column")
    if filled < 0.5:
        issues.append(f"mostly empty ({filled:.0%} filled)")
    if stacked_cells(t.rows) >= 2:
        issues.append("merged columns (several values stacked in one cell)")
    longest = max((len(str(c)) for c in cells if c), default=0)
    if longest > MAX_CELL_CHARS:
        issues.append(f"a {longest}-character cell: a frame around text, not a table")
    if not t.caption and len(t.rows) >= 2 and weak_header(t.rows):
        issues.append("no caption and the column labels are fragments (header probably on another page)")
    return issues


# Rejections whose table is real and readable as a picture: the detector merged its
# columns, or its header is on another page. Frames, single columns and empty grids
# are not tables at all, so they are not kept as images.
CROP_REASONS = ("merged columns", "column labels are fragments")
NOT_A_TABLE = ("frame around text", "single column", "mostly empty")


def worth_cropping(t: Table, issues: list[str]) -> bool:
    """Should a rejected table be saved as an image for a vision model to read later?"""
    return (len(t.rows) >= 2
            and any(r in i for i in issues for r in CROP_REASONS)
            and not any(r in i for i in issues for r in NOT_A_TABLE))


def rejected_continues(prev: Table, t: Table, max_gap_lines: int = 3) -> bool:
    """Is rejected table `t` the next-page part of rejected table `prev`?

    Like merge_continuations, but without the same-columns check: the columns are
    what the detector got wrong, so they rarely match.
    """
    return (t.page == prev.areas[-1][0] + 1 and not t.own_caption
            and prev.lines_below <= max_gap_lines and t.lines_above <= max_gap_lines
            and prev.section == t.section)


UNIT_WORDS = {"mg", "mcg", "ml", "bid", "tid", "qid", "qd", "iu", "kg", "dl", "and", "the"}


def _names_something(label: str) -> bool:
    """Does a column label hold a real word ("Placebo", "JANUVIA", "Week"), not only
    doses and units ("500 mg bid", "10 mg")?"""
    return any(len(w) >= 3 and w.lower() not in UNIT_WORDS for w in re.findall(r"[A-Za-z]+", label))


def weak_header(rows: list[list]) -> bool:
    """More than half of the value columns have no real label: the numbers cannot be
    told apart. Only used for tables without a caption; a captioned table often has
    dose-only columns whose drug is named in the caption."""
    labels = column_labels(rows[:header_rows(rows)])[1:]
    return bool(labels) and sum(not _names_something(lab) for lab in labels) > len(labels) / 2


# ---------------------------------------------------------------- 5. render

def _cell(c) -> str:
    return re.sub(r"\s+", " ", str(c or "").replace("\u00ad", "")).strip()


def _norm(row: list) -> list[str]:
    return [_cell(c).lower() for c in row]


def header_rows(rows: list[list]) -> int:
    """Rows at the top that label the columns. Always the first row; then up to two
    more whose first cell is empty and whose other cells are labels, not numbers
    ("| | Placebo | JANUVIA |" then "| | N = 176 | N = 179 |")."""
    h = 1
    while h < min(3, len(rows) - 1):
        first = _cell(rows[h][0]) if rows[h] else ""
        rest = [_cell(c) for c in rows[h][1:] if _cell(c)]
        if first or not rest or any(BARE_NUMBER.match(c) for c in rest):
            break
        h += 1
    return h


def column_labels(head: list[list]) -> list[str]:
    """One label per column from the header rows. A None cell is covered by a
    spanning cell to its left ("Number of Patients (%)" over several columns)."""
    filled = []
    for row in head:
        out, last = [], ""
        for c in row:
            last = last if c is None else _cell(c)
            out.append(last)
        filled.append(out)
    labels = []
    for j in range(max(len(r) for r in filled)):
        parts: list[str] = []
        for r in filled:
            v = r[j] if j < len(r) else ""
            if v and (not parts or parts[-1] != v):
                parts.append(v)
        labels.append(" ".join(parts))
    return labels


def row_sentences(labels: list[str], body: list[list[str]]) -> list[str]:
    """One sentence per body row: "Nasopharyngitis: JANUVIA 100 mg 23 (5.2); Placebo 12 (3.3)".

    A row with a single distinct value ("HbA1c (%)" spanning the table) is a group
    heading: it prefixes the sentences of the rows under it.

    In a table of numbers, a row of text labels inside the body ("Monotherapy |
    JANUVIA 100 mg | Placebo", then "| N = 443 | N = 363") names the columns for
    the rows under it, until the next such row.
    """
    numeric = _mostly_numbers(body)
    out, group = [], ""
    sub: list[str] = [""] * len(labels)     # column labels from rows inside the body
    in_labels = False                        # the previous row was a label row
    for cells in body:
        values = [c for c in cells if c]
        if not values:
            out.append("")
            continue
        if len(set(values)) == 1 and (len(values) > 1 or cells[0]):
            group = values[0]
            out.append("")
            continue
        rest = [c for c in cells[1:] if c]
        if numeric and rest and all(len(c) <= LABEL_MAX_CHARS and not LEADING_NUMBER.match(c) for c in rest):
            row = (list(cells) + [""] * len(labels))[:len(labels)]
            sub = [f"{s} {c}".strip() for s, c in zip(sub, row)] if in_labels else row
            group = cells[0] or group
            in_labels = True
            out.append("")
            continue
        in_labels = False
        cols = [f"{lab} {s}".strip() for lab, s in zip(labels, sub)]
        cols = cols[:1] + strip_shared_prefix(cols[1:])
        pairs = [f"{lab} {val}".strip() for lab, val in zip(cols[1:], cells[1:]) if val]
        name = f"{group} - {cells[0]}" if group and cells[0] else (cells[0] or group)
        out.append(f"{name}: {'; '.join(pairs)}" if name else "; ".join(pairs))
    return out


def strip_shared_prefix(labels: list[str]) -> list[str]:
    """Drop the leading words every value column shares ("Number of Patients (%)
    JANUVIA 100 mg" / "Number of Patients (%) Placebo" -> "JANUVIA 100 mg" / "Placebo").

    A spanning header repeated in every row sentence dilutes the embedding; the
    stored markdown keeps it. Labels are kept whole if stripping would empty one.
    """
    words = [lab.split() for lab in labels if lab]
    if len(words) < 2:
        return labels
    n = 0
    while all(len(w) > n for w in words) and len({w[n] for w in words}) == 1:
        n += 1
    if n == 0 or any(len(w) == n for w in words):
        return labels
    return [" ".join(lab.split()[n:]) if lab else lab for lab in labels]


def short_caption(caption: str, limit: int = SEARCH_CAPTION_CHARS) -> str:
    """The caption cut at a word boundary, for embedding: a long caption would
    outweigh the table's rows in the vector. The stored text keeps it whole."""
    if len(caption) <= limit:
        return caption
    return caption[:limit].rsplit(" ", 1)[0]


def _mostly_numbers(body: list[list[str]]) -> bool:
    """Is this a table of numbers? At least a third of the rows hold only numbers
    in their value columns (all but the first)."""
    rows = [[c for c in r[1:] if c] for r in body]
    rows = [r for r in rows if r]
    numeric = sum(all(LEADING_NUMBER.match(c) for c in r) for r in rows)
    return bool(rows) and numeric / len(rows) >= 1 / 3


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(c.replace("|", "/") for c in cells) + " |"


def render(t: Table, max_chars: int) -> list[tuple[str, str]]:
    """(text, search_text) pieces of at most ~max_chars, split by rows.

    text is the caption plus a markdown table with the header repeated in every
    piece; search_text is the caption plus one sentence per row.
    """
    h = header_rows(t.rows)
    labels = [lab[:MAX_LABEL_CHARS] for lab in column_labels(t.rows[:h])]
    body = [[_cell(c) for c in r] for r in t.rows[h:]]
    sentences = row_sentences(labels, body)
    head = _md_row(labels) + "\n" + "|" + "---|" * len(labels)

    groups: list[list[int]] = [[]]
    size = len(t.caption) + len(head) + 15
    for i, cells in enumerate(body):
        n = len(_md_row(cells)) + 1
        if groups[-1] and size + n > max_chars:
            groups.append([])
            size = len(t.caption) + len(head) + 15
        groups[-1].append(i)
        size += n

    pieces = []
    for k, idx in enumerate(groups):
        cap = t.caption + (" (continued)" if k and t.caption else "")
        md = "\n".join([head] + [_md_row(body[i]) for i in idx])
        text = f"{cap}\n{md}" if cap else md
        lines = [sentences[i] for i in idx if sentences[i]]
        if not lines:   # only group/label rows in this piece: embed their words
            lines = [" ".join(c for c in body[i] if c) for i in idx]
        search = "\n".join([short_caption(cap)] * bool(cap) + [line for line in lines if line]) or md
        pieces.append((text[:max_chars], search))
    return pieces
