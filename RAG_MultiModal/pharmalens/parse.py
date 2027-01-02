"""Generic PDF -> page-aware text chunks with full section paths.

Works on any PDF with numbered headings. Each chunk records its document, page and
the full path of headings above it, e.g.
    "Full Prescribing Information > 5 WARNINGS AND PRECAUTIONS > 5.1 Pancreatitis"
Every chunk of a section carries the path, including chunks that continue it on
later pages. Section numbers and titles are read from the document itself;
document-type specifics live in profiles.py.

How a line becomes a heading:
  1. it matches a profile landmark (e.g. "MEDICATION GUIDE"), or
  2. it starts with a section number ("5", "5.1", "5.1.2") AND looks like a heading
     (bold, or larger than body text) AND its number follows on from the previous
     heading (5 -> 5.1 -> 5.2 -> 6; small gaps allowed). The numbering check is what
     rejects bold table cells like "1 mg" or "12 Weeks".
A bold line directly under a heading (no paragraph gap) is the heading's wrapped tail.

Tables (milestone 2, see tables.py): a detected table becomes its own chunk(s) with
kind="table", under the section it sits in, and its area is removed from the text
chunks so its content is not stored twice. A table the detector got wrong is left
as ordinary text.

Figures (milestone 3, see figures.py): every figure is cropped and listed with its
section and caption; a figure with a "Figure N" caption also becomes a chunk with
kind="figure" and the crop's path in `image`.
"""
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import pymupdf

from . import config, figures, tables
from .profiles import PROFILES, Profile

# Number, then a title starting with a capital: "5.1 Pancreatitis". A lowercase start
# ("7 mg 14 mg", "3 mg/0.5 mL") is a measurement, e.g. a bold table header, not a heading.
NUMBERED = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){0,4})\.?\s+([A-Z(].*)$")
TOC_LINE = re.compile(r"^\d{1,3}(?:\.\d{1,3})*\.?\s+[A-Z]")
QUESTION = re.compile(r"^(What|How|Who|Why|When|Where|Which|Can|Should|Do|Does|Is|Are|Will)\b")


@dataclass
class Line:
    text: str
    bold: bool = False
    size: float = 0.0
    y0: float = 0.0     # top and bottom of the row on its page
    y1: float = 0.0


BLANK = Line("")   # paragraph break


@dataclass(frozen=True)
class Section:
    path: str              # "Full Prescribing Information > 5 WARNINGS AND PRECAUTIONS > 5.1 Pancreatitis"
    part: str              # level-0 part, e.g. "Full Prescribing Information", "Medication Guide"
    section_no: str = ""   # deepest number, e.g. "5.1"
    top_no: str = ""       # top-level number, e.g. "5" (usable as a search filter)
    skip: bool = False


@dataclass
class Chunk:
    id: str
    doc: str           # document id, e.g. the drug brand
    page: int          # 1-based, as a human reads it
    section: str       # full path
    section_no: str
    top_no: str
    part: str
    text: str
    source: str        # URL or other pointer to the original document
    kind: str = "text"      # "text", "table" or "figure"
    search_text: str = ""   # what gets embedded, when it differs from text (tables: row sentences)
    image: str = ""         # figures: crop path, relative to the data folder


# ---------------------------------------------------------------- text helpers

def _clean(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\ufffd", "")   # soft hyphens, unmapped symbol glyphs
    text = re.sub(r"-{4,}", " ", text)                         # dashed rules
    text = re.sub(r"-\n(?=[a-z])", "", text)                   # words split across lines
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _split(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraph/sentence boundaries into ~size-char windows with overlap."""
    if len(text) <= size:
        return [text]
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start + size // 2, end), text.rfind(". ", start + size // 2, end))
            if cut > start:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def _page_lines(page) -> list[Line]:
    """Visual rows in reading order, with bold/size so headings can be told from body text.

    PDF text lines are sorted top-to-bottom, and pieces that share a row (a bullet and
    its text, a superscript and its word) are merged into one line. Sorting matters:
    some PDFs (DailyMed labels among them) draw headings before their body text.
    A BLANK line marks a paragraph gap.
    """
    items = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:      # image block
            continue
        for ln in block["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if spans:
                items.append((ln["bbox"], spans))
    items.sort(key=lambda it: (it[0][1], it[0][0]))

    rows: list[dict] = []
    for (x0, y0, x1, y1), spans in items:
        r = rows[-1] if rows else None
        if r and y0 < r["y1"] - 1 and y1 > r["y0"] + 1:     # vertically overlaps the current row
            r["parts"].append((x0, spans))
            r["y0"], r["y1"] = min(r["y0"], y0), max(r["y1"], y1)
        else:
            rows.append({"y0": y0, "y1": y1, "parts": [(x0, spans)]})

    out: list[Line] = []
    prev_y1 = None
    for r in rows:
        height = r["y1"] - r["y0"]
        if prev_y1 is not None and r["y0"] - prev_y1 > 0.5 * height:
            out.append(BLANK)
        spans = [s for _, sp in sorted(r["parts"], key=lambda p: p[0]) for s in sp]
        out.append(Line(
            text=" ".join("".join(s["text"] for s in sp).strip() for _, sp in sorted(r["parts"], key=lambda p: p[0])),
            bold=all(s["flags"] & 16 or "bold" in s["font"].lower() for s in spans),
            size=max(s["size"] for s in spans),
            y0=r["y0"], y1=r["y1"],
        ))
        prev_y1 = r["y1"]
    out.append(BLANK)
    return out


def _body_size(doc) -> float:
    """Most common font size, weighted by characters: the body text size."""
    sizes: Counter = Counter()
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            for ln in block.get("lines", []):
                for s in ln["spans"]:
                    sizes[round(s["size"], 1)] += len(s["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 0.0


def _looks_like_toc(lines: list[str]) -> bool:
    rows = [l.strip() for l in lines if l.strip()]
    return len(rows) >= 5 and sum(bool(TOC_LINE.match(r)) for r in rows) / len(rows) >= 0.6


# ---------------------------------------------------------------- outline state

class _Outline:
    """Tracks where we are in the document: part > unnumbered section | numbered headings."""

    def __init__(self, profile: Profile, body_size: float):
        self.p = profile
        self.body_size = body_size
        self._new_part(profile.start_part, skip=False)

    def _new_part(self, label: str, skip: bool) -> None:
        self.part, self.skip = label, skip
        self.label: str | None = None                      # current unnumbered (level-1) section
        self.nums: list[tuple[tuple[int, ...], str]] = []  # chain of numbered headings, e.g. [(5,), (5, 1)]
        self.last_top: int | None = None                   # last top-level number in this part
        self.first_title: str | None = None                # title of the part's first top-level heading

    def section(self) -> Section:
        parts = [self.part] if self.part else []
        if self.label:
            parts.append(self.label)
        parts += [f"{'.'.join(map(str, n))} {t}" for n, t in self.nums]
        deepest = ".".join(map(str, self.nums[-1][0])) if self.nums else ""
        top = str(self.nums[0][0][0]) if self.nums else ""
        return Section(" > ".join(parts), self.part, deepest, top, self.skip)

    def _looks_like_heading(self, line: Line) -> bool:
        return line.bold or (self.body_size > 0 and line.size >= self.body_size * 1.15)

    def _number_follows(self, num: tuple[int, ...], title: str) -> bool:
        gap = self.p.max_gap
        if 0 in num:                                   # "0.5 mg" is a dose, not a section
            return False
        if self.last_top is None:                      # first heading of a part starts near 1
            return num[0] <= gap and all(n <= gap for n in num[1:])
        if len(num) == 1:
            # A restart at 1 is only accepted when it repeats the part's first heading
            # (a table of contents followed by the body); otherwise a small step forward.
            if num[0] == 1 and self.first_title and title.upper() == self.first_title.upper():
                return True
            return self.last_top < num[0] <= self.last_top + gap
        # Subsection: its top number is the current one, or a small step forward
        # (the parent heading itself may have been missed).
        if num[0] != self.last_top and not (self.last_top < num[0] <= self.last_top + gap):
            return False
        if len(num) > 2 and num[:-1] not in [n for n, _ in self.nums]:
            return False
        siblings = [n for n, _ in self.nums if len(n) == len(num) and n[:-1] == num[:-1]]
        if siblings:
            return siblings[-1][-1] < num[-1] <= siblings[-1][-1] + gap
        return num[-1] <= gap

    def _landmark(self, line: Line, s: str) -> bool:
        for lm in self.p.landmarks:
            if lm.parts and self.part not in lm.parts:
                continue
            if lm.require_bold and not line.bold:
                continue
            m = lm.pattern.match(s)
            if m:
                label = lm.label or (m.group(1) if m.groups() else s).strip()
                if lm.level == 0:
                    self._new_part(label, lm.skip)
                else:
                    self.label, self.nums = label, []
                return True
        return False

    def feed(self, line: Line) -> str | None:
        """Update the outline if `line` is a heading: returns "landmark", "numbered" or None."""
        s = line.text.strip()
        if not s:
            return None
        if self._landmark(line, s):
            return "landmark"
        if len(s) > self.p.max_heading_chars or not self._looks_like_heading(line):
            return None
        m = NUMBERED.match(s)
        if not m:
            return None
        num, title = tuple(int(x) for x in m.group(1).split(".")), m.group(2).strip()
        if not self._number_follows(num, title):
            return None
        if len(num) == 1 and self.first_title is None:
            self.first_title = title
        self.last_top = num[0]
        # Keep only the ancestors of this heading, then add it.
        self.nums = [(n, t) for n, t in self.nums if len(n) < len(num) and num[:len(n)] == n]
        self.nums.append((num, title))
        self.label = None
        return "numbered"

    def extend_title(self, line: Line) -> bool:
        """Append a wrapped heading's next line to the current heading's title.

        Called only for the line(s) directly under a heading (no paragraph gap).
          * numbered heading: any bold, short, non-numbered line continues it.
          * unnumbered title in capitals ("WARNING: ... PATIENTS WITH" + "CHRONIC LUNG
            DISEASE"): continues only with another bold all-caps line.
          * unfinished question ("What is the most important information I should
            know about" + "JANUVIA?"): continues with bold lines until the "?".
        """
        s = line.text.strip()
        if not s or not line.bold or len(s) > self.p.max_heading_chars:
            return False
        if self.nums:
            if NUMBERED.match(s):
                return False
            n, t = self.nums[-1]
            self.nums[-1] = (n, f"{t} {s}")
            return True
        if self.label:
            caps_title = self.label.isupper() and s.isupper() and not s.endswith(".")
            open_question = QUESTION.match(self.label) and not self.label.endswith("?")
            if caps_title or open_question:
                self.label = f"{self.label} {s}"
                return True
        return False


# ---------------------------------------------------------------- public API

def _walk(pdf, profile: Profile):
    """Yield (page_no, line, kind, section) for every line of the document, in order.

    kind is "landmark" or "numbered" when the line is a heading, "wrap" when it is the
    wrapped tail of the heading above it, else None. section is the outline *after*
    the line. The outline carries over pages, so a section continuing on the next
    page keeps its full path. parse_pdf and the tests both build on this.
    """
    outline = _Outline(profile, _body_size(pdf))
    for pno, page in enumerate(pdf, start=1):
        after_heading = False
        for line in _page_lines(page):
            if after_heading and outline.extend_title(line):
                kind = "wrap"
            else:
                kind = outline.feed(line)
                after_heading = kind is not None and line is not BLANK   # next line may be the title's tail
            yield pno, line, kind, outline.section()


def _table_ok(sec: Section, profile: Profile) -> bool:
    return not sec.skip and sec.part not in profile.no_table_parts


def _inside(line: Line, box) -> bool:
    """Is the row's vertical middle within the box? Rows span the page width."""
    mid = (line.y0 + line.y1) / 2
    return box[1] - 1 <= mid <= box[3] + 1


def _words(pdf, page: int, rect, y_offset: float = 0.0) -> list[tuple]:
    """(x0, y0, x1, y1, text) of the words inside rect on a 1-based page."""
    return [(w[0], w[1] + y_offset, w[2], w[3] + y_offset, w[4])
            for w in pdf[page - 1].get_text("words", clip=pymupdf.Rect(rect))]


def _join_split_headers(pdf, placed: list[tables.Table]) -> list[tables.Table]:
    """Join a header left alone at the foot of a page to its table on the next page,
    rebuilding the header from word positions over the body's columns."""
    out: list[tables.Table] = []
    for t in placed:
        head = out[-1] if out else None
        if head and tables.is_header_piece(head, t):
            words = _words(pdf, head.page, head.bbox)
            drop = tables.header_like(t.rows[0])   # the header's wrapped tail is the body's first row
            if drop and t.row_y:
                y0, y1 = t.row_y[0]
                # 10,000 pt down: the next page's words come after the first page's
                words += _words(pdf, t.page, (t.bbox[0], y0, t.bbox[2], y1), y_offset=10_000)
            out[-1] = tables.join_split_header(head, t, tables.assign_words(words, t.cols), drop)
            continue
        out.append(t)
    return out


def find_tables(pdf, walked: list, profile: Profile) -> tuple[list[tables.Table], list[tuple]]:
    """Detect, place, merge and check the document's tables.

    walked is list(_walk(pdf, profile)). Returns (accepted, rejected), where
    rejected holds (table, reasons): those stay in the text chunks.
    """
    pages = sorted({pno for pno, line, _k, sec in walked if line.text.strip() and _table_ok(sec, profile)})
    if not pages:
        return [], []
    found = tables.detect(pdf, pages, config.TABLE_CACHE_DIR / f"{Path(pdf.name).stem}.json")

    by_page: dict[int, list] = {}           # page -> [(line, section after it)]
    end_section: dict[int, Section] = {}    # page -> section at its last line
    for pno, line, _k, sec in walked:
        end_section[pno] = sec
        if line.text.strip():
            by_page.setdefault(pno, []).append((line, sec))
    first_section = walked[0][3] if walked else Section("", "")

    placed = []
    for t in found:
        top, bottom = t.bbox[1], t.bbox[3]
        lines = by_page.get(t.page, [])
        others = [o.bbox for o in found if o.page == t.page and o is not t]
        above = [(l, s) for l, s in lines if (l.y0 + l.y1) / 2 < top - 1]
        below = [(l, s) for l, s in lines if (l.y0 + l.y1) / 2 > bottom + 1]

        def free(ls):   # lines not inside another table
            return [l for l, _ in ls if not any(_inside(l, b) for b in others)]

        # The section a table sits in is the outline at the last line above it.
        t.section = above[-1][1] if above else end_section.get(t.page - 1, first_section)
        if not _table_ok(t.section, profile):
            continue
        # Text lines between the table and the page edge; another table in between
        # means it is not the first/last thing on the page (matters for merging).
        if not any(b[3] <= top for b in others):
            t.text_above = [l.text.strip() for l in free(above)]
        if not any(b[1] >= bottom for b in others):
            t.text_below = [l.text.strip() for l in free(below)]
        t.lines_above = len(t.text_above) if not any(b[3] <= top for b in others) else 99
        t.lines_below = len(t.text_below) if not any(b[1] >= bottom for b in others) else 99
        near = [l.text.strip() for l in free(above) if l.y1 >= top - 80]
        t.caption, t.rows = tables.find_caption(near, t.rows)
        t.own_caption = bool(t.caption)
        placed.append(t)

    accepted, rejected = [], []
    for t in tables.merge_continuations(_join_split_headers(pdf, placed)):
        issues = tables.problems(t)
        if issues:
            rejected.append((t, issues))
        else:
            accepted.append(t)
    return accepted, rejected


def save_rejected_tables(pdf, rejected: list[tuple]) -> list[dict]:
    """Crop the rejected tables worth reading as pictures (see tables.worth_cropping).

    Their text stays in the text chunks; the crops wait for a vision model. Writes
    data/tables/<file>/p{page}_y{y}_x{x}.png for every piece of such a table, and
    data/tables/<file>/rejected.json listing them. Returns that list.

    A piece on the next page with no caption of its own (tables.rejected_continues)
    is added to the table before it: one entry, its pages and images in order.
    """
    out_dir = config.TABLE_CACHE_DIR / Path(pdf.name).stem
    listed = []
    last = None                      # (table, entry) of the last listed table
    for t, issues in rejected:
        if not tables.worth_cropping(t, issues):
            last = None              # something else in between: no continuation
            continue
        images = []
        areas = t.areas or [(t.page, t.bbox)]
        for page, box in areas:
            path = out_dir / f"p{page}_y{int(box[1])}_x{int(box[0])}.png"
            figures.crop(pdf, page, box, path, config.FIGURE_DPI, margin=4)
            try:
                images.append(path.relative_to(config.DATA_DIR).as_posix())
            except ValueError:
                images.append(path.as_posix())
        if last and tables.rejected_continues(last[0], t):
            prev, entry = last
            entry["pages"] = sorted(set(entry["pages"]) | {p for p, _b in areas})
            entry["reasons"] += [i for i in issues if i not in entry["reasons"]]
            entry["images"] += images
            # Later pieces continue from this one.
            last = (SimpleNamespace(areas=prev.areas + areas, lines_below=t.lines_below,
                                    section=prev.section), entry)
            continue
        sec = t.section
        entry = {
            "pages": sorted({p for p, _b in areas}),
            "caption": t.caption,
            "section": sec.path if sec else "",
            "part": sec.part if sec else "",
            "reasons": list(issues),
            "images": images,
        }
        listed.append(entry)
        last = (t, entry)
    manifest = out_dir / "rejected.json"
    if listed or manifest.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(listed, indent=1, ensure_ascii=False), encoding="utf-8")
    return listed


def _content_pages(walked: list, ok) -> list[int]:
    return sorted({pno for pno, line, _k, sec in walked if line.text.strip() and ok(sec)})


def find_figures(pdf, walked: list, profile: Profile, table_boxes: dict[int, list] | None = None,
                 describe: bool = config.DESCRIBE_FIGURES) -> list[figures.Figure]:
    """Detect, filter, place, crop (and optionally describe) the document's figures.

    walked is list(_walk(pdf, profile)); table_boxes maps page -> boxes of detected
    tables, so a table's ruling is not taken for a drawn figure. Writes the crops and
    data/figures/<file>/figures.json; returns every placed figure.
    """
    pages = _content_pages(walked, lambda sec: not sec.skip)
    if not pages:
        return []
    stem = Path(pdf.name).stem
    found = figures.drop_false_drawings(
        figures.detect(pdf, pages, config.FIGURE_DIR / f"{stem}.json"), table_boxes or {})

    by_page: dict[int, list] = {}           # page -> [(line, section after it)]
    end_section: dict[int, Section] = {}
    for pno, line, _k, sec in walked:
        end_section[pno] = sec
        if line.text.strip():
            by_page.setdefault(pno, []).append((line, sec))
    first_section = walked[0][3] if walked else Section("", "")

    def bottom_of_figures(page: int, above_y: float = float("inf")) -> float:
        return max((o.bbox[3] for o in found if o.page == page and o.bbox[3] <= above_y + 1), default=0.0)

    placed = []
    for f in found:
        top = f.bbox[1]
        above_all = [(l, s) for l, s in by_page.get(f.page, []) if (l.y0 + l.y1) / 2 < top - 1]
        f.section = above_all[-1][1] if above_all else end_section.get(f.page - 1, first_section)
        if f.section.skip:
            continue
        # Caption: text between this figure and the figure above it, or, when the figure
        # starts the page, the previous page's text after its last figure.
        floor = max((o.bbox[3] for o in found if o.page == f.page and o is not f and o.bbox[3] <= top + 1),
                    default=0.0)
        above = [l.text.strip() for l, _ in above_all
                 if l.y0 >= floor - 1 and l.y1 >= top - figures.CAPTION_DISTANCE]
        prev_tail = [] if above_all else [
            l.text.strip() for l, _ in by_page.get(f.page - 1, []) if l.y0 >= bottom_of_figures(f.page - 1)]
        below = [l.text.strip() for l, _ in by_page.get(f.page, []) if (l.y0 + l.y1) / 2 > f.bbox[3] + 1]
        f.caption = figures.find_caption(above, prev_tail, below, profile.caption_below)
        placed.append(f)

    crop_dir = config.FIGURE_DIR / stem
    for f in placed:
        path = crop_dir / figures.crop_name(f)
        figures.save_crop(pdf, f, path, config.FIGURE_DPI)
        try:
            f.image = path.relative_to(config.DATA_DIR).as_posix()
        except ValueError:
            f.image = path.as_posix()
        f.description = figures.cached_description(f, path, crop_dir / "descriptions.json", describe)
    figures.write_manifest(placed, crop_dir / "figures.json")
    return placed


def parse_pdf(path, doc_id: str, source: str = "", profile: str | Profile = "generic",
              use_tables: bool | None = None, use_figures: bool | None = None) -> list[Chunk]:
    """Chunks of one PDF: text chunks, then table chunks, then figure chunks.

    use_tables / use_figures override config.FIND_TABLES / FIND_FIGURES; the profile
    can turn either off too.
    """
    profile = PROFILES[profile] if isinstance(profile, str) else profile
    pdf = pymupdf.open(path)
    walked = list(_walk(pdf, profile))

    use_tables = profile.tables and (config.FIND_TABLES if use_tables is None else use_tables)
    accepted, rejected = find_tables(pdf, walked, profile) if use_tables else ([], [])
    if use_tables:
        save_rejected_tables(pdf, rejected)
    use_figures = profile.figures and (config.FIND_FIGURES if use_figures is None else use_figures)
    table_boxes: dict[int, list] = {}
    for t in accepted + [t for t, _why in rejected]:
        for page, box in t.areas:
            table_boxes.setdefault(page, []).append(box)
    figs = find_figures(pdf, walked, profile, table_boxes) if use_figures else []
    masks: dict[int, list] = {}
    for t in accepted:
        for page, box in t.areas:
            masks.setdefault(page, []).append(box)

    # Group lines by (page, section), so a chunk never straddles a heading or a page.
    groups: list[list] = []          # [page_no, Section, [line texts]]
    for pno, line, kind, sec in walked:
        if kind is None and line.text and any(_inside(line, b) for b in masks.get(pno, ())):
            continue                 # inside an accepted table: it gets its own chunk
        if not groups or groups[-1][0] != pno or kind in ("landmark", "numbered"):
            groups.append([pno, sec, []])
        elif kind == "wrap":
            groups[-1][1] = sec      # same group, longer title
        groups[-1][2].append(line.text)

    chunks: list[Chunk] = []
    for pno, sec, lines in groups:
        if sec.skip or (profile.detect_toc and _looks_like_toc(lines)):
            continue
        body = _clean("\n".join(lines))
        if len(body) < config.MIN_CHUNK_CHARS:      # e.g. a bare heading at the bottom of a page
            continue
        for piece in _split(body, config.CHUNK_CHARS, config.CHUNK_OVERLAP):
            chunks.append(Chunk(
                id=f"{doc_id}-p{pno}-{len(chunks)}",
                doc=doc_id, page=pno, section=sec.path,
                section_no=sec.section_no, top_no=sec.top_no, part=sec.part,
                text=piece, source=source,
            ))

    for n, t in enumerate(accepted):
        sec = t.section
        for i, (text, search) in enumerate(tables.render(t, config.TABLE_CHUNK_CHARS)):
            chunks.append(Chunk(
                id=f"{doc_id}-p{t.page}-t{n}-{i}",
                doc=doc_id, page=t.page, section=sec.path,
                section_no=sec.section_no, top_no=sec.top_no, part=sec.part,
                text=text, source=source, kind="table", search_text=search,
            ))

    # Figure chunks: only figures with a caption or a model description. Their text
    # adds the body sentences citing the figure, from the same part of the document.
    part_text: dict[str, list[str]] = {}
    for _pno, line, _k, sec in walked:
        part_text.setdefault(sec.part, []).append(line.text)
    joined = {part: "\n".join(lines) for part, lines in part_text.items()}   # line breaks mark captions
    for n, f in enumerate(figs):
        if not (f.caption or f.description):
            continue
        sec = f.section
        citing = figures.citing_sentences(f.number, joined.get(sec.part, ""))
        chunks.append(Chunk(
            id=f"{doc_id}-p{f.page}-f{n}",
            doc=doc_id, page=f.page, section=sec.path,
            section_no=sec.section_no, top_no=sec.top_no, part=sec.part,
            text=figures.chunk_text(f, citing)[:config.CHUNK_CHARS], source=source,
            kind="figure", image=f.image,
        ))
    return chunks


def embed_text(c: Chunk) -> str:
    """Text that gets embedded: a context header, then the chunk itself.

    The header puts the document and full section path into every chunk's vector,
    so a "5.2 Heart Failure" chunk matches "warnings" even if its text never says so.
    A table is embedded as one sentence per row, which matches questions better
    than markdown pipes; the markdown is what gets stored and shown.
    """
    return f"{c.doc} | {c.section}\n{c.search_text or c.text}"


def parse_all(profile: str = config.PARSE_PROFILE) -> list[Chunk]:
    manifest = json.loads(config.MANIFEST.read_text())
    parsed_chunks: list[Chunk] = []
    for entry in manifest.values():
        chunks = parse_pdf(config.PDF_DIR / entry["file"], entry["brand"], entry["url"], profile)
        n = Counter(c.kind for c in chunks)
        print(f"{entry['brand']:<12} {n['text']:>4} text {n['table']:>4} table {n['figure']:>4} figure chunks")
        parsed_chunks.extend(chunks)
    return parsed_chunks


if __name__ == "__main__":
    chunks = parse_all()
    print(f"total: {len(chunks)} chunks")
    print(json.dumps(asdict(chunks[len(chunks) // 3]), indent=2)[:1200])
