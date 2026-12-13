# EduRAG: Multimodal Textbook Assistant

EduRAG lets students upload textbook PDFs (for example NCERT Science, Maths or Social Science) and ask questions about the text, figures, diagrams, graphs, maps, tables, equations and scanned pages. Every answer comes only from the selected book(s), cites the PDF page (and the printed page number when it can be detected), and shows the original figure or table that was used.

It is a **deterministic RAG pipeline**. There are no agents, no LangGraph, and no LLM tool calling. Every step is fixed code, and the LLM is only asked to describe images during ingestion and to write the final answer.

---

## 1. Features

| Requirement | How EduRAG does it |
|---|---|
| Text RAG with page citations | PyMuPDF block extraction, section-aware `RecursiveCharacterTextSplitter`, page offsets kept per chunk |
| Visual RAG | Embedded images **and** vector drawings are merged into figure regions and rendered from the page (labels drawn over the figure are kept). Gemini vision writes a factual description that gets indexed. At answer time the **original crop** is sent to Gemini |
| Table RAG | `page.find_tables()` gives a CSV (structured original) plus Markdown (indexed). Max/min/sum/average/sort questions are computed with **Pandas** on the CSV. Generated code is never executed |
| Scanned PDFs | Pages with no text layer are rendered and transcribed by Gemini vision. Unreadable pages are reported in the book status, never silently dropped |
| Hybrid retrieval | Chroma dense search + BM25, fused with `EnsembleRetriever` (reciprocal rank fusion), plus a separate search over figures/tables/pages so visuals are not crowded out. Optional cross-encoder reranker |
| Book isolation | Every query is filtered by `book_id` in Chroma and BM25, with a second check on the results |
| No duplicate indexing | Book ID = SHA-256 of the file. LangChain `SQLRecordManager` + `index()` skip unchanged chunks |
| Citations you can trust | Sources are labelled S1, S2… in the prompt. Returned IDs are validated and unknown IDs are removed |
| Follow-ups, languages | Deterministic follow-up rewrite (previous question + current one). Answers in English, Hindi or Telugu, with an "Explain simply" mode |
| Caching and rate limits | Figure descriptions and OCR cached by image hash. Embeddings cached with `CacheBackedEmbeddings`. Gemini client retries 429/5xx. Optional delay between vision calls |
| Safety | PDF magic-byte check, size and page limits, sanitized filenames, path-checked artifact endpoint, no local paths or keys in responses, textbook text marked as untrusted in prompts |

---

## 2. Architecture

```
                 INGESTION (once per book, background task)
 PDF upload ─► validate (magic bytes, size, pages, SHA-256 → book_id, duplicate check)
           ─► PyMuPDF per page:
                text blocks → cleaned paragraphs (+ printed page label, chapter, section)
                find_tables() → CSV + Markdown
                images + vector drawings → merged regions → PNG crops
                no text layer → "scanned" → page render
           ─► Gemini vision (cached): figure descriptions, OCR of scanned pages
           ─► SourceRecords: text | image | table | page
           ─► embeddings → Chroma (persistent) via SQLRecordManager.index()

                 QUESTION ANSWERING (per question)
 question ─► follow-up rewrite (no LLM)
          ─► dense (Chroma) + sparse (BM25), filtered by book_id ─► RRF fusion
          ─► + figure/table/page search ─► optional rerank ─► neighbour chunks ─► size budget
          ─► Pandas computation for table maths (fixed operations only)
          ─► Gemini prompt: sources S1..Sn + ORIGINAL images + computed facts C1..Cn
          ─► validate [S#]/[C#] citations ─► answer + citations + figures/tables
```

### Source record contract

Every indexed record (see `ingestion/records.py`) carries: `record_id`, `book_id`, `filename`, `content_type` (text/image/table/page), `searchable_text`, `page_number` (1-based PDF index), `page_end`, `printed_page_label`, `chapter`, `section`, `caption`, `bbox`, `artifact_path`, `table_path`, `chunk_index`. Table data is stored separately as CSV under `data/books/<book_id>/tables/`.

### Technology stack

The spec's stack was adapted to the stack used in the reference experiments (`extract.py`, `chunk_experiment.py`, `retrieval_experiment.py`, `rag_document_updates.py`, `evaluation_experiment.py`, `utils.py`, `app.py`):

| Component | Spec | Used here | Note |
|---|---|---|---|
| Parsing, OCR, crops | Docling + PyMuPDF | **PyMuPDF** (+ Gemini vision for OCR) | Reference stack. Docling needs PyTorch and Hugging Face model downloads, so it is not used |
| Chunking | section-aware | `RecursiveCharacterTextSplitter` with the section regex from `chunk_experiment.py` | |
| Vector store | Qdrant | **Chroma** (persistent, `database/chroma`) | Reference stack |
| Hybrid search | optional | `BM25Retriever` + `EnsembleRetriever` | Reference stack |
| Dedupe / updates | file hash | file hash + `SQLRecordManager` + `index()` | Reference strategy 3 |
| LLM / vision | Gemini | `ChatGoogleGenerativeAI` (`langchain-google-genai`) | Configurable model IDs |
| Embeddings | MiniLM (local) | Gemini `gemini-embedding-001` by default, MiniLM via `EMBEDDING_PROVIDER=local` | Both supported |
| Backend / UI | FastAPI + Streamlit | FastAPI + Uvicorn, Streamlit | |
| Evaluation | pytest + RAGAS | pytest + **DeepEval** + own Recall@k, citation accuracy, latency | Reference stack |

### Project structure

```
EduRAG/
├── app.py                  # Streamlit UI (talks to the backend over HTTP)
├── main.py                 # FastAPI application
├── config.py               # settings from .env (models, chunking, retrieval, limits)
├── ingestion/
│   ├── loader.py           # upload validation, hashing, safe filenames
│   ├── extraction.py       # PyMuPDF: text, labels, chapters, figures, tables, scanned pages
│   ├── captioning.py       # Gemini vision: figure descriptions + OCR, disk cache
│   ├── chunking.py         # chunking with page/section provenance → SourceRecords
│   ├── records.py          # the source record contract
│   ├── registry.py         # books.json: status, progress, warnings
│   └── pipeline.py         # orchestrates ingestion stages
├── rag/
│   ├── models.py           # Gemini chat/embedding factories, embedding cache
│   ├── vectorstore.py      # Chroma + SQLRecordManager, book filters
│   ├── retrieval.py        # hybrid retrieval, follow-up rewrite, reranker hook
│   ├── tables.py           # fixed Pandas computation path
│   ├── generation.py       # multimodal prompt, citation validation
│   └── service.py          # EduRAGService used by API and evaluation
├── data/                   # uploaded PDFs, page renders, figure crops, table CSVs (git-ignored)
├── database/               # Chroma, record manager DB, caches (git-ignored)
├── evaluation/             # evaluate.py, synthetic labelled set, NCERT template
├── tests/                  # mock-based unit/integration/API tests + live Gemini tests
├── .env.example  .gitignore  pyproject.toml  uv.lock  README.md
```

---

## 3. Setup (macOS, Apple Silicon, VS Code)

```bash
# 1. Install uv (if you don't have it)
brew install uv            # or: curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Get the code and enter the folder
cd EduRAG

# 3. Install Python 3.12 and all dependencies from uv.lock
uv python install 3.12
uv sync                    # main app + pytest
# optional extras:
uv sync --extra eval                 # DeepEval metrics
uv sync --extra local-embeddings     # MiniLM embeddings / cross-encoder reranker (installs PyTorch)

# 4. Configure credentials
cp .env.example .env
# then edit .env: either GOOGLE_API_KEY=...  (Gemini Developer API)
# or Vertex AI:   GOOGLE_GENAI_USE_VERTEXAI=true, GOOGLE_CLOUD_PROJECT=..., GOOGLE_CLOUD_LOCATION=...
#                 and run: gcloud auth application-default login
```

In VS Code, select the interpreter at `EduRAG/.venv/bin/python` (Command Palette → "Python: Select Interpreter").

Model IDs change over time. If a model in `.env` is not available to your account, change `CHAT_MODEL`, `VISION_MODEL` or `EMBEDDING_MODEL` (the chat and vision models must accept images).

**Changing the embedding model** creates a new Chroma collection (vectors from different models are never mixed), so re-process your books afterwards with the "Re-process" button.

**Using MiniLM** (`EMBEDDING_PROVIDER=local`): `all-MiniLM-L6-v2` reads at most 256 tokens, so also set `CHUNK_SIZE_TOKENS=250` and `CHUNK_OVERLAP_TOKENS=40`.

---

## 4. Run

Two terminals, both inside `EduRAG/`:

```bash
# Terminal 1: backend
uv run uvicorn main:app --port 8000

# Terminal 2: UI
uv run streamlit run app.py
```

Open http://localhost:8501, upload a PDF from the sidebar, wait for the progress bar to reach "ready", pick the book(s) under "Search in", and ask a question.

API docs (Swagger) are at http://localhost:8000/docs.

### API summary

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | models in use, whether credentials are configured |
| POST | `/books` | multipart upload (`file`, optional `title`, `subject`, `grade`); returns book + status |
| GET | `/books`, `/books/{id}` | list books / status, counts, warnings, unreadable pages |
| POST | `/books/{id}/reindex` | process again (after a failure or model change) |
| DELETE | `/books/{id}` | remove vectors, record-manager keys and all artifacts |
| POST | `/chat` | `{question, book_ids, history, language, simple}` → answer, citations, visuals, computed facts |
| GET | `/artifacts/{id}/{pages|figures|tables}/{name}` | page images, figure crops, table CSVs |

```bash
curl -F "file=@jesc105.pdf" -F "title=Life Processes" -F subject=Science -F grade=10 localhost:8000/books
curl localhost:8000/books
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
     -d '{"question": "What is the role of saliva?", "book_ids": ["<book_id>"]}'
```

---

## 5. Tests

```bash
uv run pytest                      # 46 mock-based tests, no API key needed
RUN_LIVE_TESTS=1 uv run pytest -m live -v    # 3 live tests against real Gemini (costs a few calls)
```

The mock tests build **synthetic** PDFs (`tests/fixtures/make_pdfs.py`) with invented facts ("zorblat", "quorn valve", "Velmora"), so a test can only pass if the answer came from the uploaded file. They contain paragraphs, a vector diagram whose label exists only in the drawing, a raster image, a ruled table and an image-only (scanned) page. Gemini is replaced by scripted fakes (`tests/fakes.py`) and embeddings by `DeterministicFakeEmbedding`.

What the mock tests cover: upload validation, printed page labels vs PDF indices, chapter/section detection, figure cropping (vector + raster), table structure, scanned-page detection, chunk provenance, record contract round-trip, Chroma indexing, duplicate upload, re-index without duplicates, deletion, book isolation, cross-book retrieval, persistence across a process restart, table computations, follow-up rewrite, citation validation, images actually attached to the prompt, API endpoints, path traversal on artifacts, secrets not exposed, the evaluation script and the reranker hook.

---

## 6. Evaluation

```bash
# Upload the synthetic books first (generate them with:)
uv run python tests/fixtures/make_pdfs.py data/synthetic
# ...upload data/synthetic/*.pdf in the UI, then:
uv run python evaluation/evaluate.py --dataset evaluation/dataset.synthetic.json
uv run python evaluation/evaluate.py --dataset evaluation/dataset.synthetic.json --deepeval
```

For NCERT: download a chapter (for example Class 10 Science "Life Processes") from https://ncert.nic.in/textbook.php, upload it, copy `evaluation/ncert_life_processes.template.json`, fill every `FILL_ME` with the real answer and PDF page, and run `evaluate.py` on your copy. Questions that still contain `FILL_ME` are skipped, so nothing is ever scored against invented labels.

Reported per question type (text, image, table, cross, scanned, out_of_scope): Recall@k, citation accuracy, keyword answer correctness, correct decline, median latency and, with `--deepeval`, Faithfulness, Answer Relevancy and Contextual Recall (Gemini judge, as in the reference `evaluation_experiment.py`). Results go to `evaluation/results/`.

### Example questions

* Text: "What is the role of saliva in digestion?"
* Visual: "In the figure of the human heart, which chamber receives oxygenated blood from the lungs?"
* Table: "Which entry in the table has the highest value?" / "Arrange the rows by <column>."
* Cross-chapter (two books selected): "Compare how plants and humans transport water."
* Follow-up: "What is the nephron?" then "Explain it more simply."
* Out of scope: "Who won the 2011 Cricket World Cup?" → declined.

---

## 7. Verification report (what was actually tested)

Tested in a Linux sandbox with Python 3.12 and the locked dependencies:

* `uv run pytest`: **46 passed, 3 skipped** (the 3 live Gemini tests).
* Backend (`uvicorn main:app`) and UI (`streamlit run app.py`) started together. Upload with live progress, book list, chat, sources panel, figure display, table display and scanned-page display were checked in a headless browser. The models were mocked for this check.

**Not tested here:** real Gemini calls (no credentials in the sandbox), real NCERT PDFs (the sandbox could not reach ncert.nic.in), MiniLM / cross-encoder (could not download from Hugging Face), and running on macOS itself (the lockfile includes macOS arm64 wheels for every native package, but it was not run on a Mac). Run `RUN_LIVE_TESTS=1 uv run pytest -m live` and the evaluation with your NCERT chapter to get real numbers. No evaluation scores are claimed in this README.

---

## 8. Known limitations

* **Figure detection is heuristic.** Regions come from embedded images and vector drawings merged within 20 pt. Decorative boxes may become figures, and two figures placed very close together may merge into one. The page render is always kept as a fallback.
* **Tables:** `find_tables()` works well on ruled tables. Tables without lines, or tables printed as images, are not detected as tables. They remain searchable through the page text or the figure description.
* **Equations** keep whatever Unicode the PDF text layer has. Equations drawn as images are covered only by the figure description.
* **Printed page labels** come from the PDF's page labels or a lone number in the top/bottom margin. NCERT PDFs that draw page numbers as images (the 81×81 badges skipped in the reference `extract.py`) will show only the PDF page index.
* **Chapters** come from the PDF outline, a "Chapter N" heading, or the largest heading on page 1.
* **OCR quality** of scanned pages depends on Gemini vision. Pages it marks as unreadable are listed in the book status.
* **Token counts** are estimated as characters ÷ 4.
* **Follow-up rewrite** is rule-based (pronouns or short questions get the previous question prepended). It never calls an LLM.
* **Table maths** supports max, min, total, average, count and ordering on one column. When a question is ambiguous between several numeric columns, no computation is done and the LLM answers from the table text.
* **BM25** is rebuilt in memory per set of selected books (cached until the index changes). This is fine for textbooks, but very large libraries would need a server-side keyword index.
* **Background processing** runs inside the API process. If the server restarts mid-ingestion, the book is marked failed with a "Re-process" hint.
* Single-user local app: no authentication.

## 9. Troubleshooting

* *"Gemini credentials are not configured"*: create `.env` from `.env.example` and restart the backend.
* *429 / quota errors during ingestion*: set `VISION_REQUEST_INTERVAL=4` (seconds) and click "Re-process". Cached descriptions are reused.
* *Book failed with an embedding error*: check `EMBEDDING_MODEL` is available for your key or project.
* *Cannot reach the backend*: start `uvicorn` first and check `BACKEND_URL` in `.env`.
