"""Document-type profiles for the generic parser in parse.py.

The parser finds numbered headings (1, 1.2, 1.2.3 ...) in any document on its own.
A profile only adds what is specific to one kind of document:

  * landmarks: unnumbered lines that start a new part of the document
    (level 0, e.g. "Medication Guide") or an unnumbered section (level 1,
    e.g. a boxed warning). Level 0 also restarts the section numbering.
    A landmark can be limited to some parts and/or to bold lines.
  * whether to drop a part (e.g. a table of contents).
  * tuning for heading detection.

To parse a new kind of document, add a Profile here and pass its name to
parse_pdf / set PARSE_PROFILE in config.py. Nothing in parse.py needs to change.
"""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Landmark:
    pattern: re.Pattern        # matched against the stripped line
    level: int                 # 0 = document part (restarts numbering), 1 = unnumbered section
    label: str | None = None   # fixed label; None = the text the pattern captured (group 1) or the line
    skip: bool = False         # drop this part's text from the chunks (e.g. a table of contents)
    parts: tuple[str, ...] = ()  # only active inside these parts; empty = everywhere
    require_bold: bool = False   # only bold lines match


@dataclass(frozen=True)
class Profile:
    name: str
    landmarks: tuple[Landmark, ...] = ()
    start_part: str = ""            # part label before the first level-0 landmark
    max_gap: int = 3                # largest jump allowed between consecutive section numbers
    max_heading_chars: int = 120    # longer lines are never headings
    detect_toc: bool = True         # drop groups that are mostly numbered heading lines
    tables: bool = True             # turn detected tables into table chunks (see tables.py)
    no_table_parts: tuple[str, ...] = ()   # parts whose tables stay plain text
    figures: bool = True            # find figures, crop them, make chunks for captioned ones
    caption_below: bool = False     # figure captions may sit under the figure (not in FDA labels)


def _lm(rx: str, level: int, label: str | None = None, *, skip: bool = False, flags: int = 0,
        parts: tuple[str, ...] = (), require_bold: bool = False) -> Landmark:
    return Landmark(re.compile(rx, flags), level, label, skip, parts, require_bold)


# Any document: numbered headings only.
GENERIC = Profile("generic")

# Parts of an FDA label written for patients (labels set by the landmarks below).
PATIENT_PARTS = ("Medication Guide", "Patient Information", "Instructions for Use")

# FDA prescribing information as published on DailyMed. Only the document's landmark
# lines are listed; section numbers and titles are read from the document itself.
FDA_LABEL = Profile(
    "fda_label",
    start_part="Highlights",
    detect_toc=False,   # the contents page is a landmark below; avoids flagging tables as TOCs
    # Highlights boxes are a two-column layout the table finder misreads (and misses its
    # real tables); carton panels are artwork. Both stay plain text.
    no_table_parts=("Highlights", "Package Label"),
    landmarks=(
        _lm(r"^HIGHLIGHTS OF PRESCRIBING INFORMATION$", 0, "Highlights"),
        _lm(r"^FULL PRESCRIBING INFORMATION: CONTENTS", 0, "Contents", skip=True),
        _lm(r"^FULL PRESCRIBING INFORMATION$", 0, "Full Prescribing Information"),
        # Patient documents. Their title row often carries the brand and pronunciation
        # ("OZEMPIC INSTRUCTIONS FOR USE ® [oh-ZEM-pick]"), so match a short bold line
        # containing the title. Not titles: a sentence ending in "." ("Dispense the
        # enclosed Medication Guide to each patient.") or a bold reading instruction,
        # which may wrap before its "." ("Read this Instructions for Use and the
        # Medication Guide before using your").
        _lm(r"^(?!read\b)(?!.*\.$).{0,40}\bMEDICATION GUIDE\b.{0,40}$", 0, "Medication Guide",
            flags=re.I, require_bold=True),
        _lm(r"^(?!read\b)(?!.*\.$).{0,40}\bINSTRUCTIONS FOR USE\b.{0,80}$", 0, "Instructions for Use",
            flags=re.I, require_bold=True),
        _lm(r"^(?!read\b)(?!.*\.$).{0,40}\bPATIENT INFORMATION\b.{0,40}$", 0, "Patient Information",
            flags=re.I, require_bold=True),
        # Carton/container panels close a DailyMed label; they are kept (NDCs, pack sizes).
        # Titled "PRINCIPAL DISPLAY PANEL - ..." or "PACKAGE LABEL - Mounjaro Prefilled Pen ...".
        _lm(r"^(?:PRINCIPAL DISPLAY PANEL|PACKAGE LABEL)\b", 0, "Package Label", flags=re.I,
            require_bold=True),
        # After them come product data tables (ingredient lists, NDC codes, marketing
        # dates) repeated per product. They crowd out real answers, so they are dropped.
        _lm(r"^Product Information$", 0, "Product Data", skip=True, require_bold=True),
        # Boxed warning, e.g. "WARNING: RISK OF THYROID C-CELL TUMORS"
        _lm(r"^(WARNING:.*)$", 1),
        # Highlights headings ("CONTRAINDICATIONS", "DOSAGE AND ADMINISTRATION"): bold,
        # all-caps lines. Their surrounding dashes are drawn as graphics, not text.
        _lm(r"^([A-Z][A-Z ,/&()\-]{3,60})$", 1, parts=("Highlights",), require_bold=True),
        # Patient documents are organised by bold questions ("What is JANUVIA?",
        # "How should I store LANTUS?"). A question may wrap onto a second line; the
        # parser joins bold lines until the "?". "Do not ..." is an instruction, and a
        # line ending in "." is a sentence, so neither is a heading.
        _lm(r"^((?:What|How|Who|Why|When|Where|Which|Can|Should|Do|Does|Is|Are|Will)\b(?!\s+not\b)(?!.*\.$).*)$",
            1, parts=PATIENT_PARTS, require_bold=True),
        # Instructions for Use steps: "Step 5: Injecting Your LANTUS Dose".
        _lm(r"^(Step\s+\d+[A-Za-z]?\b.*)$", 1, parts=("Instructions for Use",), require_bold=True),
        # Instructions for Use topics, which start with an -ing word: "Storing the LANTUS
        # Solostar Pen", "Caring for Your Pen", "Throwing your pen away". Limited to -ing
        # words on purpose: sub-points like "Before first use" stay inside their topic.
        _lm(r"^([A-Z][a-z]+ing\b[^.:;,?!]{2,60})$", 1, parts=("Instructions for Use",),
            require_bold=True),
    ),
)

PROFILES = {p.name: p for p in (GENERIC, FDA_LABEL)}
