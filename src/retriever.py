"""Hybrid retriever: dense vector search (MMR) + BM25 keyword search, merged with
weighted Reciprocal Rank Fusion (RRF). Document chunks are small-to-big: small children
are searched, and each hit is returned as its larger parent chunk (see ingest.load_document).

Why hybrid: embeddings capture meaning ("underperformed" ~ "missed target") but are
weak on exact tokens like EMP-0042 or product codes. BM25 is the opposite.
RRF merges the two ranked lists using rank positions only, so the two different
score scales never need to be compared.
"""
import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src import config

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")  # keeps "emp-0042" as one token


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class HybridRetriever:
    def __init__(self, vectorstore):
        self.vs = vectorstore
        data = vectorstore.get(include=["documents", "metadatas"])
        self.docs = [Document(page_content=text, metadata=meta or {})
                     for text, meta in zip(data["documents"], data["metadatas"])]
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs]) if self.docs else None

    @property
    def size(self) -> int:
        return len(self.docs)

    @staticmethod
    def _key(doc: Document) -> str:
        return doc.metadata.get("chunk_id") or doc.page_content[:200]

    def _dense(self, query: str, n: int) -> list[Document]:
        n = min(n, self.size)
        return self.vs.max_marginal_relevance_search(
            query, k=n, fetch_k=min(n * 3, self.size), lambda_mult=config.MMR_LAMBDA)

    def _sparse(self, query: str, n: int) -> list[Document]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [self.docs[i] for i in ranked if scores[i] > 0]

    def invoke(self, query: str, k: int = config.TOP_K, doc_types: set[str] | None = None) -> list[Document]:
        """Return the top-k fused chunks. doc_types filters by metadata 'type' (rows / schema / text)."""
        if not self.docs:
            return []
        fused: dict[str, float] = {}
        by_key: dict[str, Document] = {}
        for weight, ranked in ((config.DENSE_WEIGHT, self._dense(query, config.FETCH_K)),
                               (config.BM25_WEIGHT, self._sparse(query, config.FETCH_K))):
            for rank, doc in enumerate(ranked):
                key = self._key(doc)
                by_key.setdefault(key, doc)
                fused[key] = fused.get(key, 0.0) + weight / (config.RRF_K + rank + 1)

        results, seen_parents = [], set()
        for key in sorted(fused, key=fused.get, reverse=True):
            doc = by_key[key]
            if doc_types and doc.metadata.get("type") not in doc_types:
                continue
            meta = {k_: v for k_, v in doc.metadata.items() if k_ != "parent_text"}
            meta["score"] = round(fused[key], 4)
            content = doc.page_content
            # Small-to-big: a document child was matched -> return its parent instead.
            # The best-ranked child decides the parent's position; later siblings are skipped.
            parent_id = doc.metadata.get("parent_id")
            if parent_id:
                if parent_id in seen_parents:
                    continue
                seen_parents.add(parent_id)
                content = doc.metadata.get("parent_text", content)
                meta["matched_child"] = doc.page_content.split("\n", 1)[-1][:200]
            results.append(Document(page_content=content, metadata=meta))
            if len(results) == k:
                break
        return results
