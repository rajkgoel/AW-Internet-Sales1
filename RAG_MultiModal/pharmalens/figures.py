"""Figures in PDFs -> figure records and figure chunks (milestone 3, no-model part).

Steps, per document (parse.py drives them, because it knows the outline):
  1. detect    embedded images and drawn figures (clusters of vector paths), minus
               icons and page frames. Cached in data/figures/<file>.json.
  2. filter    drop drawings that are a table's grid or sit around an image.
  3. place     each figure takes the section path of the text above it, and its
               "Figure N" caption: the lines above it, or the foot of the previous
               page when the figure starts the page. Captions below the figure are
               only used if the profile says so: in FDA labels a caption below a
               figure introduces the *next* figure.
  4. crop      each figure is saved as a PNG in data/figures/<file>/.
  5. describe  a description from a vision model when one is configured
               (config.DESCRIBE_FIGURES); otherwise the caption plus the body
               sentences that cite the figure ("... (see Figure 9).").
Every placed figure is listed in data/figures/<file>/figures.json (section, caption,
image). Only figures with a caption or a description become chunks: an uncaptioned
step illustration would only repeat its step's text until a model can describe it.
Nothing here is specific to FDA labels.
"""
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

CACHE_VERSION = 1

# "Figure 3", "FIGURE 12:", ")] Figure 9" (stray footnote characters before it allowed).
CAPTION = re.compile(r"^\W{0,3}(?:Figure|FIGURE|Fig\.)\s+(\d+[A-Za-z]?)\b")
# Sentence ends, the end of a caption line (marked with CAPTION_END), and line breaks
# before a caption line. A caption has no full stop, so without these it would run
# into the sentence after it.
CAPTION_END = "\u2029"
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\u2029\s*|\n(?=\W{0,3}(?:Figure|FIGURE|Fig\.)\s+\d)")
MIN_SIDE = 60            # pt: smaller images are icons or logos
FRAME_WIDTH = 0.85       # a drawing wider than this share of the page is a frame around text
MIN_PATHS = 20           # a drawn figure has many paths (axes, ticks, curves)
CAPTION_WINDOW = 4       # lines above a figure searched for its caption
CAPTION_DISTANCE = 120   # pt: how far above the figure its caption may start
MAX_CAPTION = 300
MAX_CITING_CHARS = 600


@dataclass
class Figure:
    page: int                                   # 1-based
    bbox: tuple[float, float, float, float]
    kind: str                                   # "image" (embedded picture) or "drawing" (vector)
    caption: str = ""
    section: object = None                      # parse.Section
    image: str = ""                             # crop path, relative to the data folder
    description: str = ""                       # from a vision model, when available

    @property
    def number(self) -> str:
        m = CAPTION.match(self.caption)
        return m.group(1) if m else ""


# ---------------------------------------------------------------- 1. detect

def detect(pdf, pages: list[int], cache_file: Path | None = None) -> list[Figure]:
    """Figure candidates on the given 1-based pages, in page and top-to-bottom order.

    Cached per page, tied to the PDF's size and modification time (as tables.detect).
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
        cached[str(p)] = _page_candidates(pdf[p - 1])
    if cache_file and todo:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({**stamp, "pages": cached}), encoding="utf-8")

    out = []
    for p in pages:
        for c in sorted(cached[str(p)], key=lambda c: (c["bbox"][1], c["bbox"][0])):
            out.append(Figure(page=p, bbox=tuple(c["bbox"]), kind=c["kind"]))
    return out


def _page_candidates(page) -> list[dict]:
    width = page.rect.width
    found = []
    for info in page.get_images(full=True):
        for r in page.get_image_rects(info[0]):
            if min(r.width, r.height) >= MIN_SIDE:
                found.append({"kind": "image", "bbox": [r.x0, r.y0, r.x1, r.y1]})
    drawings = page.get_drawings()
    for r in page.cluster_drawings(drawings=drawings):
        if min(r.width, r.height) < MIN_SIDE or is_frame((r.x0, r.y0, r.x1, r.y1), width):
            continue
        if sum(r.contains(d["rect"]) for d in drawings) >= MIN_PATHS:
            found.append({"kind": "drawing", "bbox": [r.x0, r.y0, r.x1, r.y1]})
    return found


def is_frame(bbox, page_width: float) -> bool:
    """A drawing spanning nearly the page width is a frame or rule around text,
    not a chart (charts in these documents are narrower, or embedded images)."""
    return (bbox[2] - bbox[0]) > FRAME_WIDTH * page_width


# ---------------------------------------------------------------- 2. filter

def overlap(a, b) -> float:
    """Share of box a covered by box b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return w * h / area if w > 0 and h > 0 and area > 0 else 0.0


def drop_false_drawings(figs: list[Figure], table_boxes: dict[int, list]) -> list[Figure]:
    """Remove drawings that are a table's ruling or the border around an image."""
    out = []
    for f in figs:
        if f.kind == "drawing":
            if any(overlap(f.bbox, b) > 0.5 for b in table_boxes.get(f.page, [])):
                continue
            if any(o.kind == "image" and o.page == f.page and overlap(f.bbox, o.bbox) > 0.5 for o in figs):
                continue
        out.append(f)
    return out


# ---------------------------------------------------------------- 3. caption

def _caption_from(lines: list[str], i: int) -> str:
    """The caption starting at lines[i], joined with its wrapped lines after it."""
    first = lines[i].strip()
    first = first[len(re.match(r"^\W*", first).group(0)):]       # drop ")] " before "Figure"
    return " ".join([first] + [l.strip() for l in lines[i + 1:]])[:MAX_CAPTION].strip()


def find_caption(above: list[str], prev_tail: list[str], below: list[str] = (),
                 caption_below: bool = False) -> str:
    """Caption of a figure from the text around it.

    above      lines above the figure on its page (nearest last), within reach and
               below any other figure above it
    prev_tail  last lines of the previous page after its last figure; pass them only
               when the figure starts its page (no text above it)
    below      lines under the figure (nearest first); used only if caption_below
    A caption is a line starting with "Figure N"; its wrapped lines (up to the
    figure) are joined to it. "(see Figure 9)" in a sentence is not a caption.
    """
    window = above[-CAPTION_WINDOW:]
    for i in range(len(window) - 1, -1, -1):
        if CAPTION.match(window[i].strip()):
            return _caption_from(window, i)
    tail = prev_tail[-CAPTION_WINDOW:]
    for i in range(len(tail) - 1, -1, -1):
        if CAPTION.match(tail[i].strip()):
            return _caption_from(tail, i)
    if caption_below:
        for i, line in enumerate(below[:CAPTION_WINDOW]):
            if CAPTION.match(line.strip()):
                return _caption_from(below[:i + 2], i)
    return ""


def citing_sentences(number: str, text: str, limit: int = MAX_CITING_CHARS) -> list[str]:
    """Sentences of the body text that refer to "Figure <number>", e.g.
    "... consistent across the pre-specified subgroups (see Figure 9)."
    Captions themselves (a sentence starting with "Figure N") are skipped.

    text keeps its line breaks: a caption line has no full stop, so it is split off
    at the line break before it, or it would swallow the sentence that follows.
    """
    if not number:
        return []
    ref = re.compile(rf"\bFig(?:ure|\.)?\s+{re.escape(number)}(?![\dA-Za-z])", re.I)
    out, size = [], 0
    text = "\n".join(line + CAPTION_END if CAPTION.match(line.strip()) else line for line in text.split("\n"))
    for s in SENTENCE_BREAK.split(text):
        s = re.sub(r"\s+", " ", s).strip()
        if ref.search(s) and not CAPTION.match(s) and s not in out:
            if size + len(s) > limit:
                break
            out.append(s)
            size += len(s)
    return out


# ---------------------------------------------------------------- 4-5. crop, describe, chunk text

def crop(pdf, page: int, bbox, path: Path, dpi: int, margin: float = 0.0) -> None:
    """Write an area of a 1-based page as a PNG (skipped if it exists)."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        rect = pdf[page - 1].rect
        clip = (max(rect.x0, bbox[0] - margin), max(rect.y0, bbox[1] - margin),
                min(rect.x1, bbox[2] + margin), min(rect.y1, bbox[3] + margin))
        pdf[page - 1].get_pixmap(clip=clip, dpi=dpi).save(path)


def save_crop(pdf, fig: Figure, path: Path, dpi: int) -> None:
    """Write the figure's area as a PNG (skipped if it exists)."""
    crop(pdf, fig.page, fig.bbox, path, dpi)


PROMPT = ("Describe this figure from a drug label for someone who cannot see it. "
          "Say what kind of figure it is, what is plotted or shown, and the key numbers, "
          "labels and differences between groups. Be factual and concise.")


def describe(image_path: Path, caption: str, enabled: bool) -> str:
    """Description from the vision model (vlm.py), or "" when not enabled.

    Kept separate so the rest of the pipeline works without any model; switch it on
    with config.DESCRIBE_FIGURES once the model files are available.
    """
    if not enabled:
        return ""
    from PIL import Image

    from . import vlm
    text = f"{PROMPT}\nCaption: {caption}" if caption else PROMPT
    return vlm.generate([{"role": "user", "content": [
        {"type": "image", "image": Image.open(image_path)}, {"type": "text", "text": text}]}])


def chunk_text(fig: Figure, citing: list[str]) -> str:
    """Text of a figure chunk: caption, then the description or the citing sentences."""
    body = fig.description or " ".join(citing)
    return "\n".join(p for p in (fig.caption, body) if p)


def crop_name(fig: Figure) -> str:
    """A crop file name that stays the same when other figures are added or dropped."""
    return f"p{fig.page}_y{int(fig.bbox[1])}_x{int(fig.bbox[0])}.png"


def cached_description(fig: Figure, image_path: Path, store: Path, enabled: bool) -> str:
    """describe(), cached in a JSON file next to the crops (a model call is slow)."""
    done = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    key = image_path.name
    if key not in done and enabled:
        done[key] = describe(image_path, fig.caption, enabled)
        store.write_text(json.dumps(done, indent=1), encoding="utf-8")
    return done.get(key, "")


def write_manifest(figs: list[Figure], path: Path) -> None:
    """All placed figures of a document, with or without a chunk, for later use
    (describing them with a model, showing them at answer time)."""
    rows = []
    for f in figs:
        row = asdict(f)
        row["section"] = f.section.path if f.section else ""
        row["part"] = f.section.part if f.section else ""
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
