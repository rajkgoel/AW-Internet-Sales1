# PharmaLens: multi-modal RAG over FDA drug labels

Ask questions about FDA prescribing information ("What is the JANUVIA dose in severe
renal impairment?") and get answers that cite the drug, page and label section.
Labels are public PDFs from [DailyMed](https://dailymed.nlm.nih.gov/).

Everything runs locally on CPU: bge-small embeddings, Milvus Lite and a small
Qwen3-VL vision-language model.

## Milestones

| # | Milestone | Status |
|---|---|---|
| 1 | Text RAG: parse PDFs into section-aware chunks, embed, retrieve, answer with citations | Retrieval done; answers wait on the model download (see below) |
| 2 | Tables: extract tables, store as markdown and summaries | Done: table chunks (markdown + row sentences); tables the detector garbles stay text |
| 3 | Images: caption figures with the VLM, CLIP-embed page images, pass page images at answer time | In progress: figures found, cropped and placed; captioned ones are chunks. VLM descriptions, CLIP and image answers wait on model access |
| 4 | Hybrid keyword + vector search, metadata filters, re-ranking | |
| 5 | Evaluation: ~50 Q/A pairs, retrieval hit rate and answer correctness in Opik | |
| 6 | Stretch: role-based filtering, incremental ingestion | |

## Starter data (10 diabetes brand labels)

685 pages, about 280 real figures (at least 150x150 px) and about 330 tables in total.
Parsing gives about 1,670 text chunks.

## Run

From this folder, using the workspace venv:

```powershell
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe -m pharmalens.download   # 10 label PDFs -> data/pdfs
..\.venv\Scripts\python.exe -m pharmalens.index      # parse, embed, store -> data/pharmalens.db
..\.venv\Scripts\python.exe -m pharmalens.rag "What is the recommended dose of JANUVIA in severe renal impairment?"
```

Or open [PharmaLens.ipynb](PharmaLens.ipynb).

## Tests

```powershell
..\.venv\Scripts\python.exe -m pytest                 # everything
..\.venv\Scripts\python.exe -m pytest -m "not pdf and not retrieval"   # fast unit tests only
```

| File | What it checks | Needs |
|---|---|---|
| `tests/test_outline.py` | heading rules and section paths, with hand-made lines | nothing |
| `tests/test_tables.py` | table captions, page merging, the quality check, markdown and row sentences | nothing |
| `tests/test_figures.py` | figure captions (above / previous page, never below), citing sentences, frame and grid filters | nothing |
| `tests/test_pdfs.py` | every label: contents page vs headings found, chunk invariants, known sections, fixed bugs | downloaded PDFs |
| `tests/test_retrieval.py` | questions return the expected section; filters; known weaknesses (xfail) | built index |

Rebuild the index after parser changes before running the retrieval tests.

Table detection is slow (about 1 s a page) the first time; results are cached in
`data/tables/`, one file per PDF. Set `FIND_TABLES = False` in config.py for text only.

Figures are cropped to `data/figures/<label>/`, with a `figures.json` listing every
figure's page, section and caption. Figures with a "Figure N" caption become chunks
(`kind="figure"`, crop path in `image`). To describe figures with the vision model
once its files are available, set `PHARMALENS_DESCRIBE_FIGURES=1` (slow on CPU;
descriptions are cached next to the crops).

## Model access on the IPD network

The corporate proxy blocks huggingface.co, so models cannot be downloaded there.
`BAAI/bge-small-en-v1.5` was already in the local cache, so retrieval works when
`HF_HUB_OFFLINE=1` is set. The answer model needs one of these:

- Run the project on a network where Hugging Face is allowed.
- Ask IT for approved access to the model, then point `PHARMALENS_VLM` at the
  folder that holds its files.

## Layout

```
pharmalens/
  config.py     paths, models, drug list
  download.py   DailyMed API -> PDFs + manifest.json
  parse.py      generic PDF -> chunks with doc / page / full heading path
  profiles.py   document-type specifics (FDA label landmarks); add a profile for new doc types
  tables.py     tables -> captions, page merging, quality check, markdown + row sentences
  figures.py    figures -> filters, captions, crops, optional VLM descriptions
  index.py      bge-small embeddings -> Milvus Lite; search()
  vlm.py        Qwen3-VL wrapper (text and images)
  rag.py        retrieve -> prompt -> answer with citations
  utils/
    table_query.py  Query the data stored for tables
data/           generated, git-ignored
```
