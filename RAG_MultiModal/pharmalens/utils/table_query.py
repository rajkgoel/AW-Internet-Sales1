"""Show how a table is stored in the index.

Usage (from RAG_MultiModal):
    python -m pharmalens.utils.table_query JANUVIA "Table 8:"
    python -m pharmalens.utils.table_query JANUVIA          (every table chunk of the label)

Read-only: queries the Milvus collection, embeds nothing.
"""
import sys

from pharmalens import config
from pharmalens.index import _loaded, client

KIND = "table"
OUTPUT_FIELDS = ["id", "page", "section", "part", "kind", "text"]
LIMIT = 100


def _quote(value: str) -> str:
    """A string literal for a Milvus filter expression."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def query_tables(doc: str, text: str = "") -> list[dict]:
    """Table chunks of `doc` whose stored text starts with `text` (e.g. "Table 8:").

    Empty text returns every table chunk of the document. Results are in page order;
    a large table comes back as several pieces, each repeating its header.
    """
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


def main(argv: list[str]) -> None:
    if not argv:
        sys.exit(__doc__)
    doc, text = argv[0], argv[1] if len(argv) > 1 else ""
    rows = query_tables(doc, text)
    if not rows:
        print(f"No table chunks for doc={doc!r} starting with {text!r}.")
        return
    for r in rows:
        print(f"{r['id']} | page {r['page']} | {r['section']}\n{r['text']}\n")
    print(f"{len(rows)} chunk(s)")


if __name__ == "__main__":
    main(sys.argv[1:])
