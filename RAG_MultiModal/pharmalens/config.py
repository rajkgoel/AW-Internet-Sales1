"""Paths, model names and the starter drug list. Everything tunable lives here."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
MANIFEST = PDF_DIR / "manifest.json"
MILVUS_URI = str(DATA_DIR / "pharmalens.db")

# --- Models -------------------------------------------------------------
# Small, CPU-friendly text embedder (384-dim). bge models want this prefix on queries.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# One vision-language model for both answers (now) and figure captions (milestone 3).
# Swap to "Qwen/Qwen3-VL-4B-Instruct" for better answers if speed is acceptable.
# PHARMALENS_VLM may name a Hub id or a local folder holding the model files.
VLM_MODEL = os.environ.get("PHARMALENS_VLM", "Qwen/Qwen3-VL-2B-Instruct")
MAX_NEW_TOKENS = 400

# Image-text embedder for picture search (milestone 3): images and questions share
# one vector space. PHARMALENS_CLIP may name a Hub id or a local folder.
CLIP_MODEL = os.environ.get("PHARMALENS_CLIP", "openai/clip-vit-base-patch32")

# --- Parsing / chunking / retrieval ---------------------------------------
PARSE_PROFILE = "fda_label"   # a profile name from profiles.py; "generic" for other documents
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
MIN_CHUNK_CHARS = 80          # shorter groups (bare headings) are dropped
TOP_K = 5

# --- Tables (milestone 2) --------------------------------------------------
FIND_TABLES = True            # False = text chunks only (faster, as in milestone 1)
TABLE_CHUNK_CHARS = 2000      # a table larger than this is split by rows, header repeated
TABLE_CACHE_DIR = DATA_DIR / "tables"   # find_tables() is slow; results are cached per PDF

# --- Figures (milestone 3) -------------------------------------------------
FIND_FIGURES = True           # False = no figure chunks or crops
FIGURE_DIR = DATA_DIR / "figures"       # crops, per-PDF detection cache and figure lists
FIGURE_DPI = 110              # resolution of the saved crops
# Describe figures with the vision model (VLM_MODEL). Needs the model files, and
# takes roughly 20-60 s per figure on CPU. Off = caption + citing sentences.
DESCRIBE_FIGURES = os.environ.get("PHARMALENS_DESCRIBE_FIGURES", "0") == "1"

# --- Collections ----------------------------------------------------------
TEXT_COLLECTION = "label_text"

# --- Starter set: brand-name diabetes labels ------------------------------
# DailyMed lists many repackager copies of each label; `match` picks the
# manufacturer's own label (all substrings must appear in the SPL title).
DRUGS = [
    {"brand": "JANUVIA",   "match": ["JANUVIA", "MERCK"]},
    {"brand": "JARDIANCE", "match": ["JARDIANCE", "BOEHRINGER"]},
    {"brand": "FARXIGA",   "match": ["FARXIGA", "ASTRAZENECA"]},
    {"brand": "INVOKANA",  "match": ["INVOKANA", "JANSSEN"]},
    {"brand": "OZEMPIC",   "match": ["OZEMPIC (SEMAGLUTIDE) INJECTION", "NOVO NORDISK"]},
    {"brand": "RYBELSUS",  "match": ["RYBELSUS", "NOVO NORDISK"]},
    {"brand": "VICTOZA",   "match": ["VICTOZA", "NOVO NORDISK"]},
    {"brand": "TRULICITY", "match": ["TRULICITY", "LILLY"]},
    {"brand": "MOUNJARO",  "match": ["MOUNJARO", "LILLY"]},
    {"brand": "TRADJENTA", "match": ["TRADJENTA", "BOEHRINGER"]},

    # --- Expansion to 40 labels: picked from candidates checked against DailyMed, keeping
    #     brands that have a manufacturer label. Left out: ONGLYZA, QTERN, BYDUREON (no current
    #     manufacturer label) and HUMALOG/NOVOLOG/HUMULIN/NOVOLIN (several variant labels).
    # DPP-4 inhibitors and combinations
    {"brand": "NESINA",       "match": ["NESINA", "TAKEDA"]},
    {"brand": "OSENI",        "match": ["OSENI", "TAKEDA"]},
    {"brand": "JANUMET",      "match": ["JANUMET (SITAGLIPTIN", "MERCK"]},        # not JANUMET XR
    {"brand": "JENTADUETO",   "match": ["JENTADUETO (LINAGLIPTIN", "BOEHRINGER"]},  # not JENTADUETO XR
    # SGLT2 inhibitors and combinations
    {"brand": "STEGLATRO",    "match": ["STEGLATRO", "MERCK"]},
    {"brand": "BRENZAVVY",    "match": ["BRENZAVVY", "THERACOSBIO"]},
    {"brand": "INPEFA",       "match": ["INPEFA", "LEXICON"]},
    {"brand": "XIGDUO",       "match": ["XIGDUO", "ASTRAZENECA"]},
    {"brand": "SYNJARDY",     "match": ["SYNJARDY (", "BOEHRINGER"]},
    {"brand": "INVOKAMET",    "match": ["INVOKAMET", "JANSSEN"]},
    {"brand": "GLYXAMBI",     "match": ["GLYXAMBI", "BOEHRINGER"]},
    {"brand": "TRIJARDY",     "match": ["TRIJARDY", "BOEHRINGER"]},
    {"brand": "SEGLUROMET",   "match": ["SEGLUROMET", "MERCK"]},
    {"brand": "STEGLUJAN",    "match": ["STEGLUJAN", "MERCK"]},
    # GLP-1 agonists and insulin/GLP-1 combinations
    {"brand": "BYETTA",       "match": ["BYETTA", "ASTRAZENECA"]},
    {"brand": "SOLIQUA",      "match": ["SOLIQUA", "SANOFI"]},
    {"brand": "XULTOPHY",     "match": ["XULTOPHY", "NOVO NORDISK"]},
    # Insulins
    {"brand": "LANTUS",       "match": ["LANTUS", "SANOFI"]},
    {"brand": "TOUJEO",       "match": ["TOUJEO", "SANOFI"]},
    {"brand": "BASAGLAR",     "match": ["BASAGLAR", "LILLY"]},
    {"brand": "TRESIBA",      "match": ["TRESIBA", "NOVO NORDISK"]},
    {"brand": "FIASP",        "match": ["FIASP", "NOVO NORDISK"]},
    {"brand": "LYUMJEV",      "match": ["LYUMJEV", "LILLY"]},
    {"brand": "APIDRA",       "match": ["APIDRA", "SANOFI"]},
    {"brand": "AFREZZA",      "match": ["AFREZZA", "MANNKIND"]},
    # Thiazolidinediones and other mechanisms
    {"brand": "ACTOS",        "match": ["ACTOS (PIOGLITAZONE", "TAKEDA"]},
    {"brand": "ACTOPLUS MET", "match": ["ACTOPLUS MET", "TAKEDA"]},
    {"brand": "CYCLOSET",     "match": ["CYCLOSET", "AVVISTO"]},
    {"brand": "SYMLINPEN",    "match": ["SYMLINPEN", "ASTRAZENECA"]},
    {"brand": "TZIELD",       "match": ["TZIELD", "SANOFI"]},
]
