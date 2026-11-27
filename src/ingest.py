"""Ingestion pipeline: load -> chunk -> embed -> store.

  Spreadsheets (.xlsx / .xlsm / .csv)
    - Every sheet is copied into SQLite (data/warehouse.db) for the analytical path.
    - Structure-aware chunking: rows grouped by entity (SHEET_GROUP_KEYS) or in fixed
      blocks, every value written with its column name so each chunk is self-contained.
    - One extra "schema" chunk per sheet describing its columns.
  Documents (.pdf / .docx / .md / .txt)
    - Small-to-big: ~600-char child chunks are embedded and searched, each linked to the
      ~2000-char parent chunk the LLM actually receives. Every chunk gets a
      [File | Title | Page] header. Word tables are read along with paragraphs.

Incremental: file hashes are stored in data/manifest.json, so only new or changed
files are re-embedded. Use --rebuild to start from scratch.

Run:  python -m src.ingest            (incremental)
      python -m src.ingest --rebuild  (delete index + database and re-ingest everything)
"""
import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Callable

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config
from src.vectorstore import get_vectorstore, stored_embed_model

TABULAR_EXT = {".xlsx", ".xlsm", ".csv"}
DOCUMENT_EXT = {".pdf", ".docx", ".md", ".txt"}
SUPPORTED_EXT = TABULAR_EXT | DOCUMENT_EXT
BATCH_SIZE = 64


# ---------------------------------------------------------------- helpers
def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_table_name(name: str) -> str:
    table = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower() or "sheet"
    return f"t_{table}" if table[0].isdigit() else table


def fmt_value(value) -> str:
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def to_meta_value(value):
    """Chroma metadata only accepts str / int / float / bool."""
    if hasattr(value, "item"):  # numpy scalar -> python scalar
        value = value.item()
    return value if isinstance(value, (str, int, float, bool)) else str(value)


def describe_column(series: pd.Series) -> str:
    values = series.dropna()
    if len(values) and pd.api.types.is_numeric_dtype(values):
        return f"number, range {fmt_value(values.min())} to {fmt_value(values.max())}"
    unique = values.astype(str).unique()
    if len(unique) <= 12:
        return "text, values: " + ", ".join(sorted(unique))
    return "text, e.g. " + ", ".join(unique[:3])


# ---------------------------------------------------------------- spreadsheets
def sheet_to_docs(df: pd.DataFrame, source: str, sheet: str, table: str) -> list[Document]:
    docs = []

    # 1) Schema chunk: answers "what data do we have?" and helps the SQL generator
    schema_lines = "\n".join(f"- {col}: {describe_column(df[col])}" for col in df.columns)
    docs.append(Document(
        page_content=(f"[File: {source} | Sheet: {sheet} | Schema]\n"
                      f"Spreadsheet '{source}', sheet '{sheet}' (SQL table '{table}') has {len(df)} rows.\n"
                      f"Columns:\n{schema_lines}"),
        metadata={"source": source, "sheet": sheet, "table": table, "type": "schema"},
    ))

    # 2) Row chunks with header injection ("column: value | column: value")
    df = df.reset_index(drop=True)
    excel_rows = df.index + 2  # +1 for 1-based rows, +1 for the header row
    text_df = df.astype(object).where(df.notna(), "")
    text_df["_excel_row"] = excel_rows

    keys = [k for k in config.SHEET_GROUP_KEYS.get(sheet, []) if k in df.columns]
    if keys:
        groups = [g for _, g in text_df.groupby(keys, sort=False, dropna=False)]
    else:
        groups = [text_df.iloc[i:i + config.ROWS_PER_CHUNK]
                  for i in range(0, len(text_df), config.ROWS_PER_CHUNK)]

    for group in groups:
        start, end = int(group["_excel_row"].min()), int(group["_excel_row"].max())
        lines = []
        for _, row in group.drop(columns="_excel_row").iterrows():
            lines.append(" | ".join(f"{col}: {fmt_value(val)}" for col, val in row.items() if val != ""))
        metadata = {"source": source, "sheet": sheet, "table": table, "type": "rows",
                    "row_start": start, "row_end": end}
        for key in keys:  # e.g. emp_id / year, usable for filtering
            metadata[key] = to_meta_value(group[key].iloc[0])
        docs.append(Document(
            page_content=f"[File: {source} | Sheet: {sheet} | Excel rows {start}-{end}]\n" + "\n".join(lines),
            metadata=metadata,
        ))
    return docs


def load_tabular(path: Path, conn: sqlite3.Connection) -> list[Document]:
    if path.suffix.lower() == ".csv":
        sheets = {path.stem: pd.read_csv(path)}
    else:
        sheets = pd.read_excel(path, sheet_name=None)

    docs = []
    for sheet, df in sheets.items():
        if sheet in config.SKIP_SHEETS:
            continue
        df = df.dropna(how="all")
        df.columns = [str(c).strip() for c in df.columns]
        if df.empty:
            continue
        table = to_table_name(sheet)
        df.to_sql(table, conn, if_exists="replace", index=False)
        docs.extend(sheet_to_docs(df, path.name, sheet, table))
    return docs


# ---------------------------------------------------------------- documents
def read_pages(path: Path) -> list[tuple[int | None, str]]:
    ext = path.suffix.lower()
    if ext in {".md", ".txt"}:
        return [(None, path.read_text(encoding="utf-8", errors="ignore"))]
    if ext == ".pdf":
        from pypdf import PdfReader
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(PdfReader(str(path)).pages)]
    if ext == ".docx":
        return [(None, read_docx(path))]
    raise ValueError(f"Unsupported file type: {path}")


def read_docx(path: Path) -> str:
    """Paragraphs AND tables, in document order (doc.paragraphs alone silently skips tables)."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(str(path))
    parts = []
    for block in d.element.body.iterchildren():
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = Paragraph(block, d).text
            if text.strip():
                parts.append(text)
        elif tag == "tbl":
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in Table(block, d).rows]
            parts.append("\n".join(rows))
    return "\n\n".join(parts)


def document_title(path: Path, first_text: str) -> str:
    """First non-empty line (the heading in our docs), else the file name."""
    for line in first_text.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line[:120]
    return path.stem


SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""]  # headings > paragraphs > lines > sentences


def load_document(path: Path) -> list[Document]:
    """Small-to-big: split into ~2000-char parents, then each parent into ~600-char children.
    Only children are stored and searched; each carries its parent's text so the retriever can
    hand the LLM the full parent. Children are cut from inside one parent, so the mapping is exact."""
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=config.PARENT_CHUNK_SIZE,
                                                     chunk_overlap=config.PARENT_CHUNK_OVERLAP,
                                                     separators=SEPARATORS)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHILD_CHUNK_SIZE,
                                                    chunk_overlap=config.CHILD_CHUNK_OVERLAP,
                                                    separators=SEPARATORS)
    pages = [(page, text) for page, text in read_pages(path) if text.strip()]
    if not pages:
        return []
    title = document_title(path, pages[0][1])
    docs = []
    for page, text in pages:
        # Contextual header on every chunk: which file, which document, which page.
        header = f"[File: {path.name} | {title}" + (f" | Page {page}" if page else "") + "]"
        for p, parent in enumerate(parent_splitter.split_text(text)):
            parent_id = f"{path.name}::p{page or 0}.{p}"
            parent_text = f"{header}\n{parent.strip()}"
            for child in child_splitter.split_text(parent):
                metadata = {"source": path.name, "type": "text", "title": title,
                            "parent_id": parent_id, "parent_text": parent_text}
                if page:
                    metadata["page"] = page
                docs.append(Document(page_content=f"{header}\n{child.strip()}", metadata=metadata))
    return docs


# ---------------------------------------------------------------- pipeline
def delete_source(vs, source: str) -> None:
    ids = vs.get(where={"source": source})["ids"]
    if ids:
        vs.delete(ids=ids)


def run_ingestion(rebuild: bool = False, log: Callable[[str], None] = print) -> dict:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if rebuild:
        shutil.rmtree(config.CHROMA_DIR, ignore_errors=True)
        config.SQLITE_PATH.unlink(missing_ok=True)
        config.MANIFEST_PATH.unlink(missing_ok=True)
        log("Rebuild: deleted vector index, SQLite database and manifest.")

    vs = get_vectorstore()
    stored = stored_embed_model(vs)
    if stored and stored != config.EMBED_MODEL:
        raise RuntimeError(f"Index was built with '{stored}' but EMBED_MODEL is '{config.EMBED_MODEL}'. "
                           "Vectors from different models can't be compared: run with --rebuild.")

    manifest = json.loads(config.MANIFEST_PATH.read_text()) if config.MANIFEST_PATH.exists() else {}
    files = sorted(p for p in config.RAW_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXT)
    current = {p.name: file_hash(p) for p in files}
    removed = [name for name in manifest if name not in current]
    changed = [p for p in files if manifest.get(p.name) != current[p.name]]

    for name in removed:
        delete_source(vs, name)
        log(f"Removed chunks for deleted file {name}")

    total_chunks = 0
    conn = sqlite3.connect(config.SQLITE_PATH)
    try:
        for path in changed:
            started = time.perf_counter()
            delete_source(vs, path.name)
            if path.suffix.lower() in TABULAR_EXT:
                docs = load_tabular(path, conn)
                conn.commit()
            else:
                docs = load_document(path)
            ids = [f"{path.name}::{i}" for i in range(len(docs))]
            for doc, doc_id in zip(docs, ids):
                doc.metadata["chunk_id"] = doc_id
            for b in range(0, len(docs), BATCH_SIZE):
                vs.add_documents(docs[b:b + BATCH_SIZE], ids=ids[b:b + BATCH_SIZE])
            total_chunks += len(docs)
            log(f"Ingested {path.name}: {len(docs)} chunks in {time.perf_counter() - started:.1f}s")
    finally:
        conn.close()

    config.MANIFEST_PATH.write_text(json.dumps(current, indent=2))
    skipped = len(files) - len(changed)
    if skipped:
        log(f"Skipped {skipped} unchanged file(s).")
    if not files:
        log(f"No files found in {config.RAW_DIR}. Run `python -m src.prepare_data` and "
            "`python -m src.generate_docs` first.")
    return {"files": len(files), "changed": len(changed), "removed": len(removed), "chunks_added": total_chunks}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest files from data/raw into the vector DB and SQLite.")
    parser.add_argument("--rebuild", action="store_true", help="delete existing index and re-ingest everything")
    args = parser.parse_args()
    summary = run_ingestion(rebuild=args.rebuild)
    print(f"Done: {summary}")


if __name__ == "__main__":
    main()
