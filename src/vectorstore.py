"""Embedding model + Chroma vector store.

Embedding strategy:
  - Local bi-encoder served by Ollama (nomic-embed-text by default).
  - Asymmetric retrieval prefixes: documents and queries get different prefixes,
    which is how nomic / bge models were trained.
  - Cosine similarity; the model name is stored on the collection so we never mix
    vectors from two different models.
"""
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from src import config


def _prefixes_for(model: str) -> tuple[str, str]:
    """Return (document_prefix, query_prefix) recommended for the embedding model."""
    name = model.lower()
    if "nomic" in name:
        return "search_document: ", "search_query: "
    if "bge" in name:
        return "", "Represent this sentence for searching relevant passages: "
    return "", ""


class PrefixedEmbeddings(Embeddings):
    """Wraps OllamaEmbeddings and adds the model's document/query prefixes."""

    def __init__(self, model: str = config.EMBED_MODEL, base_url: str = config.OLLAMA_BASE_URL):
        self.model = model
        self._inner = OllamaEmbeddings(model=model, base_url=base_url)
        self.doc_prefix, self.query_prefix = _prefixes_for(model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed_documents([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(self.query_prefix + text)


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=PrefixedEmbeddings(),
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine", "embed_model": config.EMBED_MODEL},
    )


def stored_embed_model(vs: Chroma) -> str | None:
    """Embedding model the collection was created with (None for a brand-new collection)."""
    return (vs._collection.metadata or {}).get("embed_model")
