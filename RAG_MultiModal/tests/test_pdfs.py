"""Regression tests on the real DailyMed labels in data/pdfs.

Runs once per label in manifest.json. Skipped if the PDFs have not been downloaded
(python -m pharmalens.download).
"""
import json
import re
from functools import lru_cache

import pymupdf
import pytest

from pharmalens import config
from pharmalens.parse import TOC_LINE, _walk, parse_pdf
from pharmalens.profiles import PROFILES

pytestmark = pytest.mark.pdf

if not config.MANIFEST.exists():
    pytest.skip("label PDFs not downloaded (run: python -m pharmalens.download)", allow_module_level=True)

MANIFEST = json.loads(config.MANIFEST.read_text())
DOCS = sorted(MANIFEST)
PROFILE = PROFILES[config.PARSE_PROFILE]
LEADING_NUMBER = re.compile(r"^(\d{1,3}(?:\.\d{1,3})*)")


@lru_cache(maxsize=None)
def walk(doc: str) -> list:
    pdf = pymupdf.open(config.PDF_DIR / MANIFEST[doc]["file"])
    return list(_walk(pdf, PROFILE))


@lru_cache(maxsize=None)
def chunks(doc: str) -> list:
    return parse_pdf(config.PDF_DIR / MANIFEST[doc]["file"], doc, MANIFEST[doc]["url"], PROFILE)


def section_paths(doc: str) -> set[str]:
    return {c.section for c in chunks(doc)}


# ------------------------------------------------------------ every label

@pytest.mark.parametrize("doc", DOCS)
def test_every_contents_entry_is_found_in_the_body(doc):
    """Each section number on the label's contents page must be detected as a heading.

    Only "missing" is checked: the contents page itself sometimes merges two entries
    on one line (a subscript in "Vitamin B12"), so the body may legitimately have more.
    """
    toc, found = [], set()
    for _pno, line, kind, sec in walk(doc):
        text = line.text.strip()
        if sec.part == "Contents" and TOC_LINE.match(text):
            toc.append(LEADING_NUMBER.match(text).group(1))
        if kind == "numbered" and sec.part == "Full Prescribing Information":
            found.add(sec.section_no)
    assert toc, "no contents page entries found"
    missing = [n for n in toc if n not in found]
    assert not missing, f"sections in contents but not found in body: {missing}"


@pytest.mark.parametrize("doc", DOCS)
def test_label_has_highlights_and_prescribing_information(doc):
    parts = {c.part for c in chunks(doc)}
    assert {"Highlights", "Full Prescribing Information"} <= parts


@pytest.mark.parametrize("doc", DOCS)
def test_label_has_a_patient_document(doc):
    parts = {c.part for c in chunks(doc)}
    assert parts & {"Medication Guide", "Patient Information", "Instructions for Use"}


@pytest.mark.parametrize("doc", DOCS)
def test_chunk_invariants(doc):
    cs = chunks(doc)
    assert cs
    assert len({c.id for c in cs}) == len(cs), "chunk ids must be unique"
    for c in cs:
        assert c.kind in ("text", "table"), c.id
        if c.kind == "text":
            assert config.MIN_CHUNK_CHARS <= len(c.text) <= config.CHUNK_CHARS, c.id
        else:
            assert 0 < len(c.text) <= config.TABLE_CHUNK_CHARS, c.id
            assert c.search_text, c.id
            assert c.part not in PROFILE.no_table_parts, f"table chunk in {c.part}: {c.id}"
        assert c.section.startswith(c.part), c.id
        assert c.part not in ("Contents", "Product Data"), f"skipped part was chunked: {c.part}"
        if c.section_no:
            assert c.top_no == c.section_no.split(".")[0], c.id


@pytest.mark.parametrize("doc", DOCS)
def test_no_section_title_is_a_measurement(doc):
    # A bold table cell like "7 mg 14 mg" must never become a heading.
    bad = [p for p in section_paths(doc) if re.search(r"> \d+(\.\d+)* [a-z]", p)]
    assert not bad, bad


# ------------------------------------------------------------ known sections

@pytest.mark.parametrize("doc, path", [
    ("JANUVIA", "Full Prescribing Information > 2 DOSAGE AND ADMINISTRATION > "
                "2.2 Recommendations for Use in Renal Impairment"),
    ("JANUVIA", "Full Prescribing Information > 5 WARNINGS AND PRECAUTIONS > 5.1 Pancreatitis"),
    ("JANUVIA", "Medication Guide > What is JANUVIA?"),
    ("OZEMPIC", "Full Prescribing Information > WARNING: RISK OF THYROID C-CELL TUMORS"),
    ("OZEMPIC", "Full Prescribing Information > 14 CLINICAL STUDIES > 14.3 Kidney Outcomes Trial of "
                "OZEMPIC in Adults with Type 2 Diabetes Mellitus and Chronic Kidney Disease"),
    ("OZEMPIC", "Full Prescribing Information > 7 DRUG INTERACTIONS > 7.1 Concomitant Use with an Insulin "
                "Secretagogue (e.g., Sulfonylurea) or with Insulin"),
    ("RYBELSUS", "Full Prescribing Information > 6 ADVERSE REACTIONS > 6.2 Postmarketing Experience"),
    ("AFREZZA", "Highlights > WARNING: RISK OF ACUTE BRONCHOSPASM IN PATIENTS WITH CHRONIC LUNG DISEASE"),
    ("LANTUS", "Instructions for Use > Step 3: Do a safety test"),
    ("LANTUS", "Instructions for Use > Storing the LANTUS Solostar Pen"),
    ("LANTUS", "Package Label"),
    ("MOUNJARO", "Instructions for Use > Step 1 Choose your injection site"),
])
def test_known_section_exists(doc, path):
    if doc not in MANIFEST:
        pytest.skip(f"{doc} not downloaded")
    assert path in section_paths(doc)


def test_subsection_keeps_its_path_across_pages():
    if "JANUVIA" not in MANIFEST:
        pytest.skip("JANUVIA not downloaded")
    six_one = [c for c in chunks("JANUVIA") if c.section_no == "6.1"]
    assert len({c.page for c in six_one}) > 1
    assert {c.section for c in six_one} == {
        "Full Prescribing Information > 6 ADVERSE REACTIONS > 6.1 Clinical Trials Experience"}


@pytest.mark.parametrize("doc, fragment", [
    ("AFREZZA", "Highlights > DISEASE"),                       # wrapped warning title, split off
    ("MOUNJARO", "Medication Guide > What if my Pen"),         # IFU question under the wrong part
    ("VICTOZA", "> 3 Pens"),                                   # carton text taken as a heading
])
def test_fixed_bugs_stay_fixed(doc, fragment):
    if doc not in MANIFEST:
        pytest.skip(f"{doc} not downloaded")
    assert not [p for p in section_paths(doc) if fragment in p]


# ------------------------------------------------------------ tables (milestone 2)
# Cases from the table survey of JANUVIA, JARDIANCE, MOUNJARO and LANTUS.

def tables_of(doc: str) -> list:
    if doc not in MANIFEST:
        pytest.skip(f"{doc} not downloaded")
    return [c for c in chunks(doc) if c.kind == "table"]


@pytest.mark.parametrize("doc", ["JANUVIA", "JARDIANCE", "MOUNJARO", "LANTUS"])
def test_surveyed_labels_have_table_chunks(doc):
    assert len(tables_of(doc)) >= 5


def test_table_chunk_has_caption_section_and_rows():
    t1 = [c for c in tables_of("JANUVIA") if c.text.startswith("Table 1:")]
    assert t1, "JANUVIA Table 1 not found"
    assert t1[0].section == "Full Prescribing Information > 6 ADVERSE REACTIONS > 6.1 Clinical Trials Experience"
    assert "Nasopharyngitis" in t1[0].text
    assert "Nasopharyngitis:" in t1[0].search_text


def test_table_content_is_not_also_in_the_text_chunks():
    # A value from JANUVIA Table 1's nasopharyngitis row.
    assert tables_of("JANUVIA")
    assert not [c.id for c in chunks("JANUVIA") if c.kind == "text" and "23 (5.2)" in c.text]


@pytest.mark.parametrize("doc, captions", [
    ("JANUVIA", ["Table 4:", "Table 5:", "Table 6:"]),
    ("LANTUS", ["Table 2:", "Table 3:", "Table 10:"]),   # Table 11 has merged columns: left as text
])
def test_known_captions_are_found(doc, captions):
    texts = [c.text for c in tables_of(doc)]
    for cap in captions:
        assert any(t.startswith(cap) for t in texts), cap


def test_table_split_across_pages_is_merged():
    # MOUNJARO Table 1: header row at the bottom of page 10, body on page 11.
    t1 = [c for c in tables_of("MOUNJARO") if c.text.startswith("Table 1:")]
    assert t1, "MOUNJARO Table 1 not found"
    assert t1[0].page == 10
    assert "Nausea" in t1[0].text


def test_header_split_from_its_body_is_rebuilt():
    # JANUVIA Table 8: header alone at the foot of page 17, body on page 18.
    t8 = [c for c in tables_of("JANUVIA") if c.text.startswith("Table 8:")]
    assert t8, "JANUVIA Table 8 not found"
    header = t8[0].text.splitlines()[1]
    for label in ("Placebo", "Sitagliptin (JANUVIA) 100 mg QD", "Metformin HCl 500 mg bid",
                  "Metformin HCl 1000 mg bid"):
        assert label in header, (label, header)
    assert t8[0].page == 17
    assert "Sitagliptin (JANUVIA) 100 mg QD N = 175 -0.7" in t8[0].search_text


def test_table_with_merged_columns_is_left_as_text():
    # MOUNJARO Table 5: four drug arms collapsed into one column by the detector.
    assert not [c.id for c in tables_of("MOUNJARO") if c.text.startswith("Table 5:")]
