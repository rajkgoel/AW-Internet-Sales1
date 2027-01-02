"""Retrieval tests against the built index (data/pharmalens.db).

Each case: a question, optional filters, and the section that must come back.
These grow into the milestone 5 evaluation set. Known weaknesses are marked xfail,
so they are tracked and show up as XPASS once fixed.

Needs: the index (python -m pharmalens.index) and the cached bge-small model.
Rebuild the index after parser changes, or these test the old chunks.
"""
import os

# Never download models during tests; use the local Hugging Face cache.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest  # noqa: E402

from pharmalens import config  # noqa: E402

pytestmark = pytest.mark.retrieval

if not os.path.exists(config.MILVUS_URI):
    pytest.skip("index not built (run: python -m pharmalens.index)", allow_module_level=True)

from pharmalens.index import search  # noqa: E402


def hits(question: str, k: int = 5, **filters) -> list[dict]:
    return search(question, k=k, **filters)


def sections(results: list[dict]) -> list[str]:
    return [h["section"] for h in results]


# (question, filters, top_n, expected fragment of the section path, expected doc or None)
CASES = [
    ("recommended dose in severe renal impairment", {"doc": "JANUVIA"}, 3,
     "2.2 Recommendations for Use in Renal Impairment", "JANUVIA"),
    ("risk of lactic acidosis boxed warning", {}, 1, "WARNING: LACTIC ACIDOSIS", None),
    ("risk of thyroid C-cell tumors", {}, 3, "THYROID C-CELL TUMORS", None),
    ("bronchospasm in patients with chronic lung disease such as asthma or COPD", {}, 1,
     "WARNING: RISK OF ACUTE BRONCHOSPASM IN PATIENTS WITH CHRONIC LUNG DISEASE", "AFREZZA"),
    ("how do I do a safety test before injecting", {"doc": "LANTUS"}, 1,
     "Step 3: Do a safety test", "LANTUS"),
    ("what are the possible side effects", {"doc": "JANUVIA", "part": "Medication Guide"}, 1,
     "What are the possible side effects of JANUVIA?", "JANUVIA"),
    ("what if there is a drop of liquid on the needle", {"doc": "MOUNJARO"}, 1,
     "drop of liquid on the tip of the needle", "MOUNJARO"),
]


@pytest.mark.parametrize("question, filters, top_n, fragment, doc", CASES,
                         ids=[c[0][:40] for c in CASES])
def test_expected_section_in_top_results(question, filters, top_n, fragment, doc):
    results = hits(question, **filters)[:top_n]
    assert any(fragment in s for s in sections(results)), sections(results)
    if doc:
        assert any(h["doc"] == doc and fragment in h["section"] for h in results)


def test_doc_filter_returns_only_that_label():
    assert {h["doc"] for h in hits("dosage", k=10, doc="OZEMPIC")} == {"OZEMPIC"}


def test_section_filter_returns_only_that_section():
    results = hits("what are the warnings", k=10, doc="JANUVIA", top_no=5)
    assert results
    assert all(h["top_no"] == "5" for h in results)
    assert all(h["section"].startswith("Full Prescribing Information > 5 WARNINGS AND PRECAUTIONS")
               for h in results)


def test_cross_label_question_returns_several_labels():
    results = hits("contraindicated in patients with severe renal impairment or dialysis", k=5, top_no=4)
    assert len({h["doc"] for h in results}) >= 3


def test_results_carry_citation_fields():
    h = hits("recommended dose", k=1, doc="JANUVIA")[0]
    for field in ("doc", "page", "section", "section_no", "top_no", "part", "kind", "text", "source", "image"):
        assert field in h
    assert h["source"].startswith("https://dailymed.nlm.nih.gov/")


def test_kind_filter_returns_only_tables():
    results = hits("adverse reactions compared with placebo", k=10, doc="JANUVIA", kind="table")
    assert results
    assert {h["kind"] for h in results} == {"table"}


def test_table_question_finds_the_table():
    # Milestone 2: the incidence numbers live in a table chunk.
    results = hits("percentage of patients with nasopharyngitis on JANUVIA versus placebo", k=5, doc="JANUVIA")
    assert any(h["kind"] == "table" and "Nasopharyngitis" in h["text"] for h in results), sections(results)


def test_figure_question_finds_the_figure():
    # Milestone 3: a captioned chart is its own chunk, pointing at its crop.
    results = hits("Kaplan-Meier curve of time to first cardiovascular death or hospitalization for heart failure",
                   k=5, doc="JARDIANCE", kind="figure")
    assert results
    assert {h["kind"] for h in results} == {"figure"}
    assert all(h["image"].endswith(".png") for h in results)
    assert any(h["top_no"] == "14" for h in results)


# ------------------------------------------------------------ known weaknesses

def test_lantus_pen_storage_has_its_own_section():
    # Was a known weakness: storage text sat under "Step 6". Fixed by the -ing topic rule.
    results = hits("how should I store unopened insulin pens", k=3, doc="LANTUS")
    assert any("Storing" in s for s in sections(results)), sections(results)


@pytest.mark.xfail(strict=False, reason="vector search is weak on exact terms like 'NDC', even with the "
                                        "product data tables dropped; to fix with hybrid search (milestone 4)")
def test_package_sizes_come_from_how_supplied():
    results = hits("NDC package sizes available", k=3, doc="VICTOZA")
    assert any("16 HOW SUPPLIED" in s for s in sections(results)), sections(results)
