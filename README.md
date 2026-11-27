# Enterprise RAG Chatbot (POC)

A fully local AI assistant that answers natural-language questions about enterprise performance data:
**Excel spreadsheets** (store sales, workforce, sales pipeline) and **business documents** (policies,
incentive plans, quarterly reviews, memos) in PDF, Word and Markdown.

It combines **retrieval-augmented generation** for questions answered by documents with **text-to-SQL**
for questions that need calculations over the full spreadsheet data, chooses between them with an LLM
router, remembers the conversation for follow-ups, and checks its own numbers before answering.

Everything runs on your machine: **Qwen 2.5 7B** and **nomic-embed-text** through Ollama, **ChromaDB**,
**SQLite**, **LangChain** and **Streamlit**. No data leaves the computer.

```
You:        Which 5 stores had the highest sales from January to August 2014?
Assistant:  Charleston Fashions Direct $644,792.94, Huntington $573,705.38, ...      [SQL over monthly_store_sales]
You:        give me quarter wise split for the first one
            (interpreted as: "What was the quarter-wise sales split for Charleston Fashions Direct?")
Assistant:  2014-Q1 $238,391.84 · 2014-Q2 $235,182.58 · 2014-Q3 $171,218.52
You:        Which district is it in, and who manages that district?
Assistant:  Charleston Fashions Direct is in FD - District #2, managed by Tina Lassila.   [retail_performance.xlsx > Stores]
```

---

## Results

Measured on the included evaluation sets (`evaluation/`), Qwen 2.5 7B on an RTX 5050 Laptop GPU (8 GB):

| Metric | Result |
|---|---|
| Answer accuracy, 57 questions in 8 categories | **51/57 (89%)**, up from 79% for the first working version |
| Retrieval hit rate (right document in the context) | **35/36 (97%)** |
| Follow-up questions resolved correctly (12 multi-turn conversations) | **11–12/12** |
| Latency | **3.1 s mean**, 5.9 s p95 |

| Category | Correct | What it tests |
|---|---|---|
| Single fact | 13–14/14 | Look up one fact in one document |
| Version | 4–5/5 | FY2013 vs FY2014 incentive plan with different tiers: pick the right version |
| Near-duplicate | 9/9 | Q1 vs Q2 vs Q3 reviews, 2013 vs 2014 reports: pick the right period |
| Cross-document | 4/4 | Policy threshold in one document, the number that triggers it in another |
| Distractor | 4/4 | Training guides full of "sales", "targets", "markdown" must not crowd out the answer |
| Unanswerable | 5/5 | Say "I don't have that information" instead of inventing an answer |
| Analytical (SQL) | 10–11/14 | Totals, rankings, counts over the full data |
| Hybrid | 0/2 | Policy rule applied to computed data (the hardest category for a 7B model) |

Honest caveats: 57 questions is a small set and repeated runs vary by about ±2 questions, and the prompts
were improved while looking at failures from this same set. The remaining failures are mostly SQL
written by a 7B model (see [Limitations](#limitations)).

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion (python -m src.ingest)"]
        X[Excel workbooks] --> S[(SQLite<br/>full data, read-only)]
        X --> RC[Row-group chunks<br/>+ column names + schema chunk]
        D[PDF / Word / Markdown] --> SB[Small-to-big chunks<br/>600-char children of 2000-char parents]
        RC --> E[nomic-embed-text]
        SB --> E
        E --> C[(ChromaDB)]
    end

    subgraph Query["Answering a question"]
        Q[Question + chat history] --> F{Refers back?<br/>'that one', 'his'...}
        F -- yes --> RW[Rewrite as standalone question]
        F -- no --> R
        RW --> R{Router<br/>Qwen 2.5}
        R -- SEMANTIC --> H[Hybrid retrieval<br/>vector + BM25, rank fusion]
        H --> A1[Qwen answers from the chunks<br/>with citations]
        R -- ANALYTICAL --> V[Value linking<br/>'altoona' -> 'Altoona Fashions Direct']
        V --> G[Qwen writes SQL]
        G --> VAL{Checks: read-only, GROUP BY,<br/>empty result, plausible numbers}
        VAL -- fail --> G
        VAL -- ok --> A2[Qwen explains the exact result<br/>+ supporting documents]
        VAL -- still impossible --> FB[Fall back to written reports<br/>quote, don't calculate]
    end
    C -.-> H
    S -.-> G
```

### Why two answer paths
Vector search only ever shows the model a handful of chunks, so it cannot add up 1,400 rows or rank 100
stores. Questions that need a **calculation** go to **text-to-SQL over the full data**; questions whose
answer is **written** in a document (rules, reasons, reviews, definitions) go to **retrieval**.
An LLM router decides, with a keyword rule as fallback.

### Ingestion
| Data | How it's chunked | Why |
|---|---|---|
| **Spreadsheets** | Every sheet is copied to SQLite. For retrieval, rows are grouped by entity (one store's months, one business unit's year) and every value is written with its column name, plus one schema chunk per sheet. | A row like `0.62 \| 310000` means nothing without its headers; grouping keeps an entity together. |
| **Documents** | Small-to-big: ~600-character children are embedded and searched; the model receives the ~2000-character parent. Every chunk gets a `[File \| Title \| Page]` header. Word tables are read too. | Small chunks match precisely, large ones give enough context to answer. In experiments this raised hard-question hit rate from 17/20 to 19/20. |

Ingestion is incremental: file hashes are stored in `data/manifest.json`, so only new or changed files
are re-embedded.

### Retrieval
- **Hybrid search:** dense vector search (MMR) + BM25 keyword search, merged with weighted Reciprocal
  Rank Fusion (0.75 / 0.25). BM25 catches exact names and codes; equal weights hurt paraphrased questions.
- **nomic task prefixes:** documents are embedded with `search_document:` and queries with
  `search_query:`, as the model was trained. Leaving them out measurably hurt ranking.

### Text-to-SQL safeguards
A 7B model writes plausible-looking but wrong SQL surprisingly often. Each safeguard below was added
after a specific failure:

| Safeguard | Failure it prevents |
|---|---|
| Read-only database, SELECT-only, keyword blocklist | Any write to the data |
| **Metric definitions + column notes** in the prompt (a small semantic layer) | Wrong formula for turnover, `factored_revenue` used as pipeline value |
| **Value linking**: exact and partial matches of real database values in the question | Guessing names: `'Altoona Fashions'` instead of `'Altoona Fashions Direct'` |
| **Precomputed `quarter` column** | The model grouping months into quarters wrongly (it picked one month per quarter) |
| **GROUP BY check** | SQLite silently returning one arbitrary row for an un-aggregated column |
| **Retry on error or empty result** | A guessed filter returning nothing |
| **Plausibility check** (`PLAUSIBLE_RANGES`) | Impossible results like a 1,550% turnover: retried, then answered from written reports instead |

### Conversation memory
Follow-ups are rewritten into standalone questions before routing and retrieval
("quarter wise split for **the first one**" → "...for **Charleston Fashions Direct**"). The rewrite only
runs when the question refers back (*it, that, his, her, those, the first one*, or a very short question),
replaces only the referring words, and never changes the metric the user named. This took follow-up
accuracy from 8/12 to 11–12/12. The app shows the rewritten question as *"Interpreted as: ..."*.

---

## The data

| Source | Contents |
|---|---|
| **Microsoft Power BI sample workbooks** (downloaded automatically) | Retail Analysis: 104 stores, 9 districts with managers, sales this year vs last year (Jan–Aug 2014). Human Resources: 30 business units with VPs, monthly headcount, hires and separations (2011–2014). Opportunity Tracking: 487 B2B opportunities. |
| **27 generated documents** for a fictional company, *Meridian Retail Group* | Quarterly reviews, incentive plans (two versions), retention and watchlist policies, workforce reports, memos, meeting notes, a KPI glossary, plus deliberate distractors. **Every figure is computed from the workbooks**, so documents and SQL agree. |

The workbooks keep their rows inside an embedded Power Pivot model that pandas can't read;
`src/prepare_data.py` decodes it with `pbixray` and flattens it into plain sheets (validated against the
workbooks' own pivot totals).

> **Attribution:** sample data © obviEnce LLC (www.obvience.com), provided by Microsoft "as-is" for
> demonstration from [microsoft/powerbi-desktop-samples](https://github.com/microsoft/powerbi-desktop-samples).
> Because of those terms the workbooks are **not** redistributed in this repository; they're downloaded
> from Microsoft at setup. Meridian Retail Group and its documents are fictional.

---

## Setup

### Requirements
- **Python 3.12+** (developed on 3.13)
- **[Ollama](https://ollama.com/download)**
- A GPU with **≥ 6 GB VRAM** is recommended (Qwen 2.5 7B uses ~5 GB). It runs on CPU too, just slower.
  On a smaller machine, set `LLM_MODEL=qwen2.5:3b-instruct`.
- ~6 GB disk for the models

### 1. Get the models
```bash
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text
```

### 2. Install
```bash
git clone https://github.com/asteroy1012/Enterprise-RAG-Chatbot-POC.git
cd Enterprise-RAG-Chatbot-POC
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS / Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### 3. Build the data and the index (once, ~2 minutes)
```bash
python -m src.prepare_data     # downloads the Microsoft workbooks (~24 MB) and flattens them into data/raw
python -m src.generate_docs    # writes the 27 Meridian Retail Group documents into data/raw
python -m src.ingest           # chunks + embeds into Chroma, copies every sheet into SQLite
```

### 4. Chat
```bash
streamlit run app.py
```
Opens at http://127.0.0.1:8501. The server listens on this computer only (`.streamlit/config.toml`).
There's also a terminal chat: `python -m src.chain`.

In the app, each answer shows its route and timings, the generated SQL with its result table, and the
sources. The sidebar has example questions, a routing override for testing, **Re-run ingestion** and
**Clear chat**.

### 5. Evaluate
```bash
python -m evaluation.run_eval          # 57 questions: accuracy, retrieval, routing, latency by category
python -m evaluation.run_followups     # 12 multi-turn conversations: are follow-ups rewritten correctly?
python -m evaluation.run_eval --rescore evaluation/results.json   # re-apply scoring without the LLM
```

All steps are also in VS Code's **Run and Debug** panel (`.vscode/launch.json`).

---

## Use your own data
Drop `.xlsx`, `.csv`, `.pdf`, `.docx`, `.md` or `.txt` files into `data/raw/` and run
`python -m src.ingest` (or click **Re-run ingestion**). Then, in `src/config.py`:
- `SHEET_GROUP_KEYS`: the column(s) that identify one entity in each sheet, so its rows stay together
- `COLUMN_NOTES`, `PLAUSIBLE_RANGES`, and `METRIC_DEFINITIONS` in `src/prompts.py`: describe your columns
  and metrics so the SQL model uses them correctly

## Configuration
Key settings in `src/config.py` (models can also be set through environment variables):

| Setting | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `qwen2.5:7b-instruct` | Router, rewrite and answers |
| `SQL_MODEL` | same as `LLM_MODEL` | Writes SQL. `qwen2.5-coder:7b` scored ~3 questions higher but was 3.7x slower on an 8 GB GPU because the two models swap |
| `EMBED_MODEL` | `nomic-embed-text` | Embeddings (changing it requires `python -m src.ingest --rebuild`) |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | `127.0.0.1`, not `localhost`: on Windows, `localhost` tries IPv6 first and added ~2 s to every call |
| `PARENT_CHUNK_SIZE` / `CHILD_CHUNK_SIZE` | 2000 / 600 | Small-to-big chunk sizes |
| `TOP_K`, `DENSE_WEIGHT`, `BM25_WEIGHT` | 6, 0.75, 0.25 | Retrieval depth and fusion weights |
| `HISTORY_TURNS` | 3 | Conversation turns used to resolve follow-ups |

## Project layout
| Path | What it does |
|---|---|
| `app.py` | Streamlit chat UI |
| `src/config.py` | All settings, column notes, plausibility ranges |
| `src/prepare_data.py` | Downloads and flattens the Microsoft workbooks |
| `src/generate_docs.py` | Generates the document corpus from the data |
| `src/ingest.py` | Load, chunk (rows / small-to-big), embed, store; incremental |
| `src/vectorstore.py` | Embeddings with nomic prefixes, Chroma |
| `src/retriever.py` | Hybrid retrieval (MMR + BM25, rank fusion), child → parent mapping |
| `src/router.py` | Semantic vs analytical routing |
| `src/sql_tool.py` | Text-to-SQL: value linking, validation, retries, plausibility check |
| `src/chain.py` | The pipeline: rewrite → route → retrieve / SQL → answer, with fallbacks |
| `src/prompts.py` | All prompts and the metric definitions |
| `evaluation/` | Question sets, evaluation scripts |

## What was tried and measured
- **Gemini instead of a local LLM:** better reasoning on multi-entity comparisons, but frequent 503 / 429
  errors and slower answers; dropped in favour of a reliable local model.
- **Smaller chunks (1000 characters):** worse than 2000 on paraphrased questions; small-to-big gave the
  precision of small chunks without losing context.
- **Code-specialised SQL model:** a small accuracy gain that wasn't worth 3.7x slower SQL answers on 8 GB.
- **More prompt tuning on the same 7B model:** stopped helping measurably; the remaining gains came from
  changing the data (quarter column) and adding checks in code.

## Limitations
- **SQL from a 7B model** still fails on some questions: ranking by the wrong revenue column, filtering
  per month instead of per store, multi-step policy-plus-data questions. The checks catch *impossible*
  numbers, not every plausible-but-wrong one.
- **Comparison follow-ups** ("was that better than Q2?") are the least reliable kind of follow-up.
- **The answer step sees the rewritten question, not earlier answers**, so "explain that more simply"
  triggers a new search instead of rephrasing.
- Chat history lives in the browser session and is lost on refresh.
- Evaluated on a small corpus (30 files, ~590 chunks); scaling beyond that hasn't been measured.
