"""Central configuration. Override model names with environment variables if needed."""
import os
from pathlib import Path

# ---- Paths ----
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                # put your Excel / PDF / DOCX / MD files here
CHROMA_DIR = DATA_DIR / "chroma"          # persisted vector database
SQLITE_PATH = DATA_DIR / "warehouse.db"   # SQLite copy of every spreadsheet (analytical path)
MANIFEST_PATH = DATA_DIR / "manifest.json"  # file hashes for incremental ingestion

# ---- Models (served by Ollama) ----
# 127.0.0.1, not "localhost": on Windows, localhost tries IPv6 (::1) first and Ollama only listens on
# IPv4, so every new connection waited ~2s for the fallback (measured: 2.6s vs 0.015s).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")   # use qwen2.5:3b on a weak machine
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
# Model that writes SQL on the analytical path. Tested 2026-11-27 on the 57-question eval:
# qwen2.5-coder:7b scored 12/16 on SQL questions vs 11/16 for the instruct model (within run-to-run
# noise), but on an 8 GB GPU the two can't stay loaded together, so swapping made SQL answers ~3.7x
# slower (22.4s vs 6.0s). Same model as LLM_MODEL by default; consider a coder model on a 12 GB+ GPU.
SQL_MODEL = os.getenv("SQL_MODEL", LLM_MODEL)
TEMPERATURE = 0.1      # low = factual, repeatable answers
NUM_CTX = 8192         # LLM context window in tokens (Ollama's default is smaller)

# ---- Vector store ----
COLLECTION = "enterprise_docs"

# ---- Chunking ----
# Spreadsheets: rows are grouped by these columns (one chunk = one entity),
# otherwise into fixed blocks of ROWS_PER_CHUNK rows. Keep groups under ~15 rows:
# nomic-embed-text in Ollama reads at most 2048 tokens per chunk.
SHEET_GROUP_KEYS = {
    "Monthly_Store_Sales": ["store_number"],               # one store, Jan-Aug (8 rows)
    "District_Category_Sales": ["district", "category"],   # one district's category, Jan-Aug
    "Monthly_Workforce": ["business_unit", "year"],        # one business unit's year (12 rows)
}
ROWS_PER_CHUNK = 5
SKIP_SHEETS = {"About"}  # attribution/info sheets: not data, not worth embedding or querying

# Unstructured documents (PDF / DOCX / MD / TXT): small-to-big.
# Small "child" chunks are embedded and searched (precise matching); the LLM receives the
# larger "parent" chunk around the best children (enough context to answer). In the rag_test
# experiments this lifted hard-question hit@3 from 17/20 to 19/20.
PARENT_CHUNK_SIZE = 2000
PARENT_CHUNK_OVERLAP = 200
CHILD_CHUNK_SIZE = 600
CHILD_CHUNK_OVERLAP = 80

# ---- Retrieval ----
TOP_K = 6              # chunks sent to the LLM (document parents count once each)
FETCH_K = 20           # candidates fetched from each retriever before fusion
MMR_LAMBDA = 0.7       # 1.0 = pure relevance, 0.0 = pure diversity
DENSE_WEIGHT = 0.75    # weight of vector search in rank fusion
BM25_WEIGHT = 0.25     # keyword search as a tie-breaker: equal weights hurt paraphrased questions in rag_test
RRF_K = 60             # standard Reciprocal Rank Fusion constant

# ---- Conversation memory ----
# Follow-ups ("what about Q2?") are rewritten into standalone questions using the last N turns
# (one turn = user question + assistant answer). Older turns are ignored.
HISTORY_TURNS = 3

# ---- Sanity check on SQL results ----
# (pattern matched against a result column's name, min, max). The first matching pattern wins.
# A value outside its range means the query is wrong (e.g. turnover 1,325% from summing separations
# across business units but averaging headcount per unit), so the query is retried and, if still
# implausible, the answer falls back to the documents instead of showing a wrong number.
# Patterns match whole words of the column name (W wraps them), so "sepaRATIOns" isn't a ratio.
_W = r"(?<![a-z]){}(?![a-z])"
PLAUSIBLE_RANGES = [
    (_W.format("turnover"), 0, 150),                   # % per year; the highest real unit is ~81%
    (_W.format(r"bad.?hires?") + r".*" + _W.format("(rate|pct|percent)"), 0, 100),
    (_W.format("(margin|markdown)") + r".*" + _W.format("(pct|percent|rate|share)"), -100, 100),
    (_W.format(r"(win_)?probability"), 0, 100),
    (_W.format("(vs_ly|growth|change)"), -100, 1000),  # % change vs last year
    (_W.format("(pct|percent|rate|share|ratio)"), -100, 1000),
    (_W.format("(sales|revenue|headcount|hires|separations|units|count|value)"), 0, None),  # never negative
]

# ---- Analytical (text-to-SQL) path ----
# Column descriptions shown to the SQL model next to the schema (a small "data dictionary").
# Column names alone are ambiguous: opportunity_size sounds like money but is a text band.
COLUMN_NOTES = {
    "opportunities.opportunity_size": "text band Small/Medium/Large, NOT money. Deal size in money = product_revenue",
    "opportunities.product_revenue": "deal value in $. Use for pipeline value, deal size, largest/smallest opportunity",
    "opportunities.factored_revenue": "product_revenue x win_probability. Use ONLY for forecast / factored revenue",
    "monthly_store_sales.month": "retail data covers 2014-01 to 2014-08 only",
    "monthly_store_sales.sales_vs_ly_pct": "ONE store's change for ONE month. For a period, recompute from "
                                           "SUM(sales_ty) / SUM(sales_ly) per store; never filter on this column",
    "district_category_sales.month": "retail data covers 2014-01 to 2014-08 only",
    "monthly_workforce.month": "workforce covers full years 2011-01 to 2014-12",
    "monthly_workforce.active_headcount": "employees at month end; average it over months, never sum it over months",
}
SQL_MAX_ROWS = 200     # rows fetched from a query
SQL_ROWS_TO_LLM = 50   # rows shown to the LLM when writing the answer
