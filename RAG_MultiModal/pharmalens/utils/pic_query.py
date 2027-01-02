"""Find pictures (figures) of a label and display them.

Usage (from RAG_MultiModal):
    python -m pharmalens.utils.pic_query JARDIANCE "Figure 8"           figure chunks in the index
    python -m pharmalens.utils.pic_query JARDIANCE "Figure 8" --show    ... and open the images
    python -m pharmalens.utils.pic_query LANTUS "Step 3" --all          every picture, captioned or not
    python -m pharmalens.utils.pic_query MOUNJARO "Package Label" --all --show
    python -m pharmalens.utils.pic_query LANTUS --list                  all pictures, grouped by part
    python -m pharmalens.utils.pic_query LANTUS --no-caption --show     pictures without a caption
    python -m pharmalens.utils.pic_query LANTUS "Step 3" --no-caption --show
    python -m pharmalens.utils.pic_query LANTUS --list --no-caption

Two sources:
  * the index (default): figure chunks, i.e. pictures with a "Figure N" caption;
    `text` matches the start of the stored text (the caption), as in table_query.
  * --all: data/figures/<label>/figures.json, every picture found in the label,
    including uncaptioned ones (Instructions for Use steps, cartons, structures);
    `text` matches the start of the caption or any part of the section path.
--show opens the first few images in the default image viewer.

Read-only: nothing is embedded or written.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from pharmalens import config

KIND = "figure"
OUTPUT_FIELDS = ["id", "page", "section", "part", "kind", "text", "image"]
LIMIT = 100
MAX_SHOW = 5        # --show opens at most this many images


def _quote(value: str) -> str:
    """A string literal for a Milvus filter expression."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def query_pictures(doc: str, text: str = "") -> list[dict]:
    """Figure chunks of `doc` whose stored text starts with `text` (e.g. "Figure 8").

    Empty text returns every figure chunk of the document, in page order.
    """
    from pharmalens.index import _loaded, client   # only needed for the index source

    _loaded(config.TEXT_COLLECTION)
    filters = [f"doc == {_quote(doc.upper())}", f"kind == {_quote(KIND)}"]
    if text:
        filters.append(f"text like {_quote(text + '%')}")
    rows = client().query(
        config.TEXT_COLLECTION,
        filter=" and ".join(filters),
        output_fields=OUTPUT_FIELDS,
        limit=LIMIT,
    )
    return sorted(rows, key=lambda r: (r["page"], r["id"]))


def _figure_folder(doc: str) -> Path:
    """data/figures/<PDF file name>: found through the download manifest."""
    brand = doc.upper()
    if config.MANIFEST.exists():
        for entry in json.loads(config.MANIFEST.read_text()).values():
            if entry["brand"] == brand:
                return config.FIGURE_DIR / Path(entry["file"]).stem
    return config.FIGURE_DIR / brand


def list_pictures(doc: str, text: str = "", no_caption: bool = False) -> list[dict]:
    """Every picture listed for `doc`, captioned or not.

    text matches the start of the caption ("Figure 3") or any part of the section
    path ("Step 3", "Package Label"), ignoring case. Empty text lists everything.
    no_caption keeps only pictures without a "Figure N" caption (not in the index).
    """
    listing = _figure_folder(doc) / "figures.json"
    if not listing.exists():
        sys.exit(f"No picture list at {listing}. Parse the label first (python -m pharmalens.index).")
    rows = json.loads(listing.read_text(encoding="utf-8"))
    t = text.lower()
    if t:
        rows = [r for r in rows if r["caption"].lower().startswith(t) or t in r["section"].lower()]
    if no_caption:
        rows = [r for r in rows if not r["caption"]]
    return sorted(rows, key=lambda r: (r["page"], r["bbox"][1]))


def all_pictures(doc: str, no_caption: bool = False) -> dict[str, list[dict]]:
    """Every picture in `doc` (only uncaptioned ones with no_caption), grouped by
    document part ("Full Prescribing Information", "Instructions for Use", ...) in page order."""
    groups: dict[str, list[dict]] = {}
    for r in list_pictures(doc, no_caption=no_caption):
        groups.setdefault(r["part"] or "(no part)", []).append(r)
    return groups


def print_all_pictures(doc: str, no_caption: bool = False) -> None:
    """Print all pictures of `doc` (only uncaptioned ones with no_caption) as a
    compact list: one line each, grouped by part."""
    groups = all_pictures(doc, no_caption)
    total = sum(len(rows) for rows in groups.values())
    if no_caption:
        print(f"{doc.upper()}: {total} picture(s) without a caption (not in the index)\n")
    else:
        captioned = sum(bool(r["caption"]) for rows in groups.values() for r in rows)
        print(f"{doc.upper()}: {total} picture(s), {captioned} with a caption (those are also in the index)\n")
    for part, rows in groups.items():
        print(f"== {part} ({len(rows)})")
        for r in rows:
            prefix = part + " > "
            where = r["section"][len(prefix):] if r["section"].startswith(prefix) else r["section"]
            label = r["caption"][:70] or "(no caption)"
            w, h = int(r["bbox"][2] - r["bbox"][0]), int(r["bbox"][3] - r["bbox"][1])
            print(f"  p{r['page']:<4}{w:>4}x{h:<4} {where[:45]:<45} {label}  [data/{r['image']}]")
        print()


def show(images: list[str]) -> None:
    """Open images (paths relative to the data folder) in the default viewer."""
    for rel in images[:MAX_SHOW]:
        path = config.DATA_DIR / rel
        if not path.exists():
            print(f"  (missing: {path})")
        elif sys.platform == "win32":
            os.startfile(path)                                   # noqa: S606 - local file, default viewer
        else:
            subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(path)], check=False)
    if len(images) > MAX_SHOW:
        print(f"(opened the first {MAX_SHOW} of {len(images)} images)")


def main(argv: list[str]) -> None:
    flags = {a for a in argv if a.startswith("--")}
    args = [a for a in argv if not a.startswith("--")]
    if not args or flags - {"--all", "--show", "--list", "--no-caption"}:
        sys.exit(__doc__)
    doc, text = args[0], args[1] if len(args) > 1 else ""
    no_caption = "--no-caption" in flags
    if no_caption:
        flags.add("--all")           # uncaptioned pictures are only in the picture list

    if "--list" in flags:
        print_all_pictures(doc, no_caption)
        return
    if "--all" in flags:
        rows = list_pictures(doc, text, no_caption)
        for r in rows:
            label = r["caption"] or "(no caption)"
            print(f"page {r['page']} | {r['kind']} | {r['section']}\n  {label}\n  data/{r['image']}\n")
    else:
        rows = query_pictures(doc, text)
        for r in rows:
            print(f"{r['id']} | page {r['page']} | {r['section']}\n{r['text']}\n  data/{r['image']}\n")
    if not rows:
        where = "listed" if "--all" in flags else "in the index (try --all for uncaptioned pictures)"
        print(f"No pictures for doc={doc!r} matching {text!r} {where}.")
        return
    print(f"{len(rows)} picture(s)")
    if "--show" in flags:
        show([r["image"] for r in rows])


if __name__ == "__main__":
    main(sys.argv[1:])
