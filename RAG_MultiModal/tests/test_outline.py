"""Unit tests for heading detection and section paths. No PDFs needed.

Each test feeds hand-made lines (text + bold + size) into the outline tracker,
the same way the parser does, and checks the resulting section path. Most tests
pin down a rule added after a real label broke the parser.
"""
import pytest

from pharmalens.parse import BLANK, Line, _clean, _looks_like_toc, _Outline, _split
from pharmalens.profiles import FDA_LABEL, GENERIC

BODY = 10.0   # body font size used by every test


def H(text: str) -> Line:
    """A bold line, as headings are."""
    return Line(text, bold=True, size=BODY)


def B(text: str) -> Line:
    """A plain body line."""
    return Line(text, bold=False, size=BODY)


def before(n: int) -> list[Line]:
    """Headings 1 .. n-1. A document must start near section 1, so tests about
    section n first walk through the sections before it."""
    return [H(f"{i} SECTION {i}") for i in range(1, n)]


def outline(profile=GENERIC, *lines: Line) -> _Outline:
    ol = _Outline(profile, BODY)
    for line in lines:
        ol.feed(line)
    return ol


def fpi(*lines: Line) -> _Outline:
    """An FDA-label outline already inside the full prescribing information."""
    return outline(FDA_LABEL, H("FULL PRESCRIBING INFORMATION"), *lines)


# ------------------------------------------------------------ numbered headings

def test_subsection_path_includes_parent():
    ol = outline(GENERIC, *before(5), H("5 WARNINGS AND PRECAUTIONS"), H("5.1 Pancreatitis"))
    sec = ol.section()
    assert sec.path == "5 WARNINGS AND PRECAUTIONS > 5.1 Pancreatitis"
    assert (sec.section_no, sec.top_no) == ("5.1", "5")


def test_sibling_replaces_sibling_and_next_top_level_replaces_all():
    ol = outline(GENERIC, *before(5), H("5 WARNINGS"), H("5.1 Pancreatitis"), H("5.2 Heart Failure"))
    assert ol.section().path == "5 WARNINGS > 5.2 Heart Failure"
    ol.feed(H("6 ADVERSE REACTIONS"))
    assert ol.section().path == "6 ADVERSE REACTIONS"


def test_third_level_heading():
    ol = outline(GENERIC, H("1 Intro"), H("1.1 Scope"), H("1.1.1 Details"))
    assert ol.section().path == "1 Intro > 1.1 Scope > 1.1.1 Details"
    assert ol.section().section_no == "1.1.1"


def test_path_comes_from_document_not_a_fixed_list():
    # Any titles and any numbering work; nothing is hardcoded.
    ol = outline(GENERIC, H("1 Overview"), H("2 Brand New Section"), H("2.1 Something Else"))
    assert ol.section().path == "2 Brand New Section > 2.1 Something Else"


def test_body_text_with_number_is_not_a_heading():
    ol = outline(GENERIC, *before(5), H("5 WARNINGS"))
    assert ol.feed(B("5.1 Pancreatitis")) is None          # not bold, same size
    assert ol.section().path == "5 WARNINGS"


def test_larger_font_counts_as_heading_without_bold():
    ol = _Outline(GENERIC, BODY)
    assert ol.feed(Line("1 Introduction", bold=False, size=BODY * 1.3)) == "numbered"


@pytest.mark.parametrize("cell", ["7 mg 14 mg", "3 mg/0.5 mL", "1 mg"])
def test_bold_measurement_is_not_a_heading(cell):
    # RYBELSUS: a bold table header "7 mg 14 mg" was taken as section 7.
    ol = outline(GENERIC, *before(6), H("6 ADVERSE REACTIONS"), H("6.1 Clinical Trials"))
    assert ol.feed(H(cell)) is None
    assert ol.section().section_no == "6.1"


def test_big_jump_is_rejected():
    ol = outline(GENERIC, *[H(f"{n} SECTION {n}") for n in range(1, 17)])
    assert ol.feed(H("30 Tablets")) is None                # 16 -> 30 is not a next section
    assert ol.section().top_no == "16"


def test_going_backwards_is_rejected():
    ol = outline(GENERIC, *[H(f"{n} SECTION {n}") for n in range(1, 15)])
    assert ol.feed(H("12 Weeks")) is None                  # a table row inside section 14


def test_small_gap_is_allowed():
    # Labels skip sections (9, 15), so 8 -> 10 must work.
    ol = outline(GENERIC, *[H(f"{n} SECTION {n}") for n in range(1, 9)])
    assert ol.feed(H("10 OVERDOSAGE")) == "numbered"


def test_first_heading_of_a_part_must_start_near_one():
    # JANUVIA's Medication Guide: a bold "25 mg" was accepted as its first heading.
    assert _Outline(GENERIC, BODY).feed(H("25 Tablets")) is None


def test_zero_in_number_is_rejected():
    assert _Outline(GENERIC, BODY).feed(H("0.5 Overview")) is None


def test_restart_at_one_only_for_the_same_first_title():
    # A table of contents (1..3) followed by the body (1 again) is a restart...
    ol = outline(GENERIC, H("1 Introduction"), H("2 Methods"), H("3 Results"))
    assert ol.feed(H("1 Introduction")) == "numbered"
    # ...but any other "1 ..." is not (OZEMPIC: bold table header "1 mg").
    ol = outline(GENERIC, H("1 Introduction"), H("2 Methods"), H("3 Results"))
    assert ol.feed(H("1 Something Else")) is None


def test_subsection_of_a_missing_parent_two_levels_down_is_rejected():
    ol = outline(GENERIC, *before(5), H("5 WARNINGS"), H("5.1 First"))
    assert ol.feed(H("5.2.1 Orphan")) is None              # 5.2 never appeared


# ------------------------------------------------------------ wrapped titles

def test_wrapped_numbered_heading_is_joined():
    ol = outline(GENERIC, *before(7), H("7 DRUG INTERACTIONS"),
                 H("7.1 Concomitant Use with an Insulin Secretagogue (e.g., Sulfonylurea) or"))
    assert ol.extend_title(H("with Insulin"))
    assert ol.section().path.endswith("7.1 Concomitant Use with an Insulin Secretagogue (e.g., Sulfonylurea) or with Insulin")


def test_plain_body_line_does_not_extend_a_heading():
    ol = outline(GENERIC, *before(5), H("5 WARNINGS"), H("5.1 Pancreatitis"))
    assert ol.section().section_no == "5.1"
    assert not ol.extend_title(B("There have been postmarketing reports"))


def test_wrapped_caps_warning_title_is_joined():
    # AFREZZA: "... PATIENTS WITH" / "CHRONIC LUNG DISEASE" became a section "DISEASE".
    ol = fpi(H("WARNING: RISK OF ACUTE BRONCHOSPASM IN PATIENTS WITH"))
    assert ol.extend_title(H("CHRONIC LUNG DISEASE"))
    assert ol.section().path == ("Full Prescribing Information > "
                                 "WARNING: RISK OF ACUTE BRONCHOSPASM IN PATIENTS WITH CHRONIC LUNG DISEASE")
    assert not ol.extend_title(H("See full prescribing information for complete boxed warning"))


def test_wrapped_question_is_joined_until_question_mark():
    ol = outline(FDA_LABEL, H("JANUVIA Medication Guide"),
                 H("What is the most important information I should know about"))
    assert ol.extend_title(H("JANUVIA?"))
    assert ol.section().path == ("Medication Guide > "
                                 "What is the most important information I should know about JANUVIA?")
    assert not ol.extend_title(H("JANUVIA can cause serious side effects"))   # question is closed


# ------------------------------------------------------------ FDA label profile

def test_fda_parts_and_contents_skip():
    ol = outline(FDA_LABEL)
    assert ol.section().part == "Highlights"
    ol.feed(H("FULL PRESCRIBING INFORMATION: CONTENTS*"))
    assert ol.section().skip
    ol.feed(H("FULL PRESCRIBING INFORMATION"))
    assert ol.section().part == "Full Prescribing Information" and not ol.section().skip


def test_part_landmark_restarts_numbering():
    # The contents page lists 1..17; the body must then accept "1" again.
    ol = outline(FDA_LABEL, H("FULL PRESCRIBING INFORMATION: CONTENTS*"),
                 *[H(f"{n} SECTION {n}") for n in range(1, 18)])
    ol.feed(H("FULL PRESCRIBING INFORMATION"))
    assert ol.feed(H("1 INDICATIONS AND USAGE")) == "numbered"
    assert ol.section().path == "Full Prescribing Information > 1 INDICATIONS AND USAGE"


def test_boxed_warning():
    ol = fpi(H("WARNING: RISK OF THYROID C-CELL TUMORS"))
    assert ol.section().path == "Full Prescribing Information > WARNING: RISK OF THYROID C-CELL TUMORS"


def test_highlights_heading_only_bold_and_only_in_highlights():
    ol = outline(FDA_LABEL)
    assert ol.feed(B("CONTRAINDICATIONS")) is None
    assert ol.feed(H("CONTRAINDICATIONS")) == "landmark"
    assert ol.section().path == "Highlights > CONTRAINDICATIONS"
    assert fpi().feed(H("CONTRAINDICATIONS")) is None       # all-caps rule is Highlights-only


@pytest.mark.parametrize("title, part", [
    ("OZEMPIC INSTRUCTIONS FOR USE ® [oh-ZEM-pick]", "Instructions for Use"),
    ("Instructions for Use – 1 mg dose, 3 mL pen", "Instructions for Use"),
    ("JANUVIA (jah-NEW-vee-ah) Medication Guide ®", "Medication Guide"),
    ("PATIENT INFORMATION LANTUS (LAN-tus) ®", "Patient Information"),
    ("PRINCIPAL DISPLAY PANEL - 10 mL Vial Carton", "Package Label"),
])
def test_patient_document_and_package_titles(title, part):
    ol = fpi()
    assert ol.feed(H(title)) == "landmark"
    assert ol.section().part == part
    assert not ol.section().skip


def test_product_data_tables_are_skipped():
    ol = outline(FDA_LABEL, H("PRINCIPAL DISPLAY PANEL - 3 mL Pen Carton"))
    assert ol.feed(H("Product Information")) == "landmark"
    assert ol.section().part == "Product Data" and ol.section().skip


@pytest.mark.parametrize("line", [
    "Read this Instructions for Use and the Medication Guide before using your",   # MOUNJARO p41
    "Dispense the enclosed Medication Guide to each patient.",
    "See 17 for PATIENT COUNSELING INFORMATION and Medication Guide.",
])
def test_sentences_mentioning_a_title_are_not_titles(line):
    ol = fpi()
    ol.feed(H(line))
    assert ol.section().part == "Full Prescribing Information"


def test_patient_title_must_be_bold():
    ol = fpi()
    ol.feed(B("Medication Guide"))
    assert ol.section().part == "Full Prescribing Information"


def test_questions_are_sections_only_in_patient_documents():
    ol = outline(FDA_LABEL, H("JANUVIA Medication Guide"))
    assert ol.feed(H("What is JANUVIA?")) == "landmark"
    assert ol.section().path == "Medication Guide > What is JANUVIA?"
    assert fpi().feed(H("What is JANUVIA?")) is None


@pytest.mark.parametrize("line", ["Do not share your pen with other people", "What to do next."])
def test_instructions_and_sentences_are_not_questions(line):
    ol = outline(FDA_LABEL, H("JANUVIA Medication Guide"))
    assert ol.feed(H(line)) is None


def test_steps_are_sections_in_instructions_for_use():
    ol = outline(FDA_LABEL, H("LANTUS INSTRUCTIONS FOR USE"))
    assert ol.feed(H("Step 3: Do a safety test")) == "landmark"
    assert ol.section().path == "Instructions for Use > Step 3: Do a safety test"


@pytest.mark.parametrize("title", [
    "Storing the LANTUS Solostar Pen",
    "Caring for Your LANTUS SoloStar Pen",
    "Throwing your pen away",
])
def test_ing_topics_are_sections_in_instructions_for_use(title):
    ol = outline(FDA_LABEL, H("LANTUS INSTRUCTIONS FOR USE"))
    assert ol.feed(H(title)) == "landmark"
    assert ol.section().path == f"Instructions for Use > {title}"


@pytest.mark.parametrize("line", [
    "Before first use",                            # sub-point: stays inside its topic
    "Handle your pen with care",                   # not an -ing word
    "Storing your pen is easy.",                   # sentence
    "Units of LANTUS in your pen:",                # label for what follows
])
def test_other_bold_lines_in_instructions_are_not_topics(line):
    ol = outline(FDA_LABEL, H("LANTUS INSTRUCTIONS FOR USE"), H("Storing the LANTUS Solostar Pen"))
    assert ol.feed(H(line)) is None
    assert ol.section().path == "Instructions for Use > Storing the LANTUS Solostar Pen"


def test_ing_topics_only_in_instructions_for_use():
    assert outline(FDA_LABEL, H("JANUVIA Medication Guide")).feed(H("Storing JANUVIA tablets")) is None


def test_generic_profile_has_no_fda_landmarks():
    ol = _Outline(GENERIC, BODY)
    assert ol.feed(H("MEDICATION GUIDE")) is None
    assert ol.feed(H("WARNING: SOMETHING")) is None


def test_blank_line_is_never_a_heading():
    assert _Outline(FDA_LABEL, BODY).feed(BLANK) is None


# ------------------------------------------------------------ text helpers

def test_split_respects_size_and_overlaps():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    pieces = _split(text, size=300, overlap=50)
    assert len(pieces) > 1
    assert all(len(p) <= 300 for p in pieces)
    assert pieces[0][-20:].strip() in pieces[1]            # overlap carries text forward


def test_split_short_text_is_one_piece():
    assert _split("short text", size=300, overlap=50) == ["short text"]


def test_clean_rejoins_hyphenated_words_and_collapses_space():
    assert _clean("treat-\nment   of\n\n\n\npatients") == "treatment of\n\npatients"


def test_toc_detection():
    toc = ["1 INTRODUCTION", "2 METHODS", "2.1 Design", "3 RESULTS", "4 DISCUSSION"]
    assert _looks_like_toc(toc)
    assert not _looks_like_toc(["This is a paragraph.", "And another one.", "1 More", "Text", "Text"])
