"""Embed chunks with bge-small and store them in Milvus Lite.

Usage:  python -m pharmalens.index        (rebuilds the text collection)
"""
from functools import lru_cache

from pymilvus import DataType, MilvusClient
from sentence_transformers import SentenceTransformer

from . import config
from .parse import Chunk, embed_text, parse_all

OUTPUT_FIELDS = ["doc", "page", "section", "section_no", "top_no", "part", "kind", "text", "source", "image"]


@lru_cache(maxsize=1)
def embedder() -> SentenceTransformer:
    return SentenceTransformer(config.EMBED_MODEL, device="cpu")


@lru_cache(maxsize=1)
def client() -> MilvusClient:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    return MilvusClient(uri=config.MILVUS_URI)


def _create_collection(name: str) -> None:
    c = client()
    if c.has_collection(name):
        c.drop_collection(name)
    schema = c.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=config.EMBED_DIM)
    schema.add_field("doc", DataType.VARCHAR, max_length=64)          # document id, e.g. drug brand
    schema.add_field("page", DataType.INT64)
    schema.add_field("section", DataType.VARCHAR, max_length=512)     # full heading path
    schema.add_field("section_no", DataType.VARCHAR, max_length=24)   # deepest number, "5.1"
    schema.add_field("top_no", DataType.VARCHAR, max_length=8)        # top-level number, "5"
    schema.add_field("part", DataType.VARCHAR, max_length=128)        # e.g. "Medication Guide"
    schema.add_field("kind", DataType.VARCHAR, max_length=16)         # "text", "table" or "figure"
    schema.add_field("image", DataType.VARCHAR, max_length=256)       # figures: crop path under data/
    schema.add_field("text", DataType.VARCHAR, max_length=4096)
    schema.add_field("source", DataType.VARCHAR, max_length=256)
    idx = c.prepare_index_params()
    idx.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
    c.create_collection(name, schema=schema, index_params=idx)


def build_text_index(chunks: list[Chunk] | None = None) -> int:
    chunks = chunks if chunks is not None else parse_all()
    # Embed "DOC | section path" + text; store the plain text for the prompt.
    vectors = embedder().encode(
        [embed_text(c) for c in chunks], batch_size=32, normalize_embeddings=True, show_progress_bar=True
    )
    _create_collection(config.TEXT_COLLECTION)
    rows = [
        {"id": c.id, "vector": v.tolist(), "doc": c.doc, "page": c.page,
         "section": c.section[:512], "section_no": c.section_no, "top_no": c.top_no,
         "part": c.part[:128], "kind": c.kind, "text": c.text[:4096], "source": c.source,
         "image": c.image[:256]}
        for c, v in zip(chunks, vectors)
    ]
    client().insert(config.TEXT_COLLECTION, rows)
    return len(rows)


@lru_cache(maxsize=None)
def _loaded(name: str) -> bool:
    client().load_collection(name)   # a fresh process must load a collection before searching it
    return True


def search(query: str, k: int = config.TOP_K, doc: str | None = None,
           top_no: str | int | None = None, part: str | None = None,
           kind: str | None = None) -> list[dict]:
    """Vector search, optionally restricted to one document, top-level section, part
    and/or chunk kind ("text", "table" or "figure").

    top_no=5 keeps only chunks under the document's section 5 (5, 5.1, 5.2, ...).
    """
    _loaded(config.TEXT_COLLECTION)
    qv = embedder().encode(config.QUERY_PREFIX + query, normalize_embeddings=True)
    filters = []
    if doc:
        filters.append(f'doc == "{doc}"')
    if top_no is not None:
        filters.append(f'top_no == "{top_no}"')
    if part:
        filters.append(f'part == "{part}"')
    if kind:
        filters.append(f'kind == "{kind}"')
    hits = client().search(
        config.TEXT_COLLECTION,
        data=[qv.tolist()],
        limit=k,
        filter=" and ".join(filters),
        output_fields=OUTPUT_FIELDS,
    )[0]
    return [{**h["entity"], "score": round(h["distance"], 3)} for h in hits]


if __name__ == "__main__":
    n = build_text_index()
    print(f"indexed {n} chunks into {config.MILVUS_URI}")
