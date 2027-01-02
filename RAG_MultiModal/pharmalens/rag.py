"""Retrieve -> prompt -> answer with citations.

Usage:  python -m pharmalens.rag "What is the recommended dose of Januvia in severe renal impairment?"
"""
import sys

from . import config, vlm
from .index import search

SYSTEM = (
    "You answer questions about FDA drug labels using ONLY the numbered context passages. "
    "Cite every fact with its passage number in square brackets, e.g. [2]. "
    "If the context does not contain the answer, say you could not find it in the labels. "
    "Be concise and quote doses and numbers exactly. "
    "Passages marked 'table' are markdown tables: read each value under its column header. "
    "Passages marked 'figure' describe a chart or picture in the label; cite them like text."
)


def _guess_drug(question: str) -> str | None:
    q = question.upper()
    hits = [d["brand"] for d in config.DRUGS if d["brand"] in q]
    return hits[0] if len(hits) == 1 else None


def build_prompt(question: str, passages: list[dict]) -> list[dict]:
    context = "\n\n".join(
        f"[{i}] ({p['doc']}, page {p['page']}, section {p['section']}"
        f"{', ' + p['kind'] if p.get('kind') in ('table', 'figure') else ''})\n{p['text']}"
        for i, p in enumerate(passages, start=1)
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": f"Context:\n{context}\n\nQuestion: {question}"}]},
    ]


def ask(question: str, k: int = config.TOP_K, drug: str | None = None,
        top_no: str | int | None = None, generate: bool = True) -> dict:
    """Retrieve passages and answer. generate=False returns retrieval only (no model needed).

    top_no restricts retrieval to one top-level section of the label, e.g. 5.
    """
    drug = (drug or _guess_drug(question) or "").upper() or None   # filter when one brand is named
    passages = search(question, k=k, doc=drug, top_no=top_no)
    answer = vlm.generate(build_prompt(question, passages)) if generate else None
    citations = [
        f"[{i}] {p['doc']} label, p. {p['page']}, {p['section']} ({p['source']})"
        + (f" [image: data/{p['image']}]" if p.get("image") else "")
        for i, p in enumerate(passages, start=1)
    ]
    return {"question": question, "drug_filter": drug, "answer": answer,
            "citations": citations, "passages": passages}


if __name__ == "__main__":
    res = ask(" ".join(sys.argv[1:]) or "What is the recommended dose of JANUVIA in severe renal impairment?")
    print("\nQ:", res["question"], f"(filter: {res['drug_filter']})")
    print("\nA:", res["answer"])
    print("\nSources:")
    print("\n".join(res["citations"]))
