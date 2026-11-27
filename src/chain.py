"""The RAG pipeline: condense -> route -> (retrieve | text-to-SQL) -> grounded answer.

Run an interactive terminal chat:  python -m src.chain
"""
import re
import time

from langchain_core.documents import Document
from langchain_ollama import ChatOllama

from src import config, prompts
from src.retriever import HybridRetriever
from src.router import route as route_question
from src.sql_tool import generate_and_run, get_schema, rows_to_markdown
from src.vectorstore import get_vectorstore


# Words that point back into the conversation. A question with none of them (and of normal length)
# names its own subject, so it is NOT rewritten: rewriting it let the model drag the old topic in
# ("parental leave policy?" became a question about the previous store).
REFERENCE_RE = re.compile(
    r"\b(it|its|it's|that|this|those|these|they|them|their|he|him|his|she|her|there|same|former|latter|"
    r"first one|second one|last one|top one|that one|this one|the one|previous|above|also|else|"
    r"what about|how about|and)\b", re.I)


def needs_context(question: str) -> bool:
    """True if a follow-up refers back ('that one', 'his district') or is too short to stand alone
    ('And in 2013?', 'Q4?')."""
    return bool(REFERENCE_RE.search(question)) or len(re.findall(r"\w+", question)) <= 4


def citation(meta: dict) -> str:
    source = meta.get("source", "unknown")
    if meta.get("type") == "rows":
        return f"{source} > {meta.get('sheet')}, rows {meta.get('row_start')}-{meta.get('row_end')}"
    if meta.get("type") == "schema":
        return f"{source} > {meta.get('sheet')} (schema)"
    return f"{source}, page {meta['page']}" if meta.get("page") else source


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(f"[{citation(d.metadata)}]\n{d.page_content}" for d in docs)


def source_list(docs: list[Document]) -> list[dict]:
    return [{"citation": citation(d.metadata), "score": d.metadata.get("score"), "content": d.page_content}
            for d in docs]


class RAGPipeline:
    def __init__(self):
        common = {"model": config.LLM_MODEL, "base_url": config.OLLAMA_BASE_URL}
        self.llm = ChatOllama(**common, temperature=config.TEMPERATURE, num_ctx=config.NUM_CTX)
        self.sql_llm = ChatOllama(model=config.SQL_MODEL, base_url=config.OLLAMA_BASE_URL,
                                  temperature=0, num_ctx=config.NUM_CTX)
        # Same num_ctx everywhere: a different context size makes Ollama reload the model.
        self.router_llm = ChatOllama(**common, temperature=0, num_ctx=config.NUM_CTX, num_predict=8)
        self.condense_llm = ChatOllama(**common, temperature=0, num_ctx=config.NUM_CTX, num_predict=120)
        self.vs = get_vectorstore()
        self.retriever = HybridRetriever(self.vs)
        self._schema: str | None = None

    @property
    def schema(self) -> str:
        if self._schema is None:
            self._schema = get_schema() if config.SQLITE_PATH.exists() else ""
        return self._schema

    def condense(self, question: str, history: list[dict]) -> str:
        reply = self.condense_llm.invoke(prompts.condense_messages(question, history))
        return reply.content.strip().strip('"') or question

    def answer(self, question: str, history: list[dict] | None = None, force_route: str | None = None) -> dict:
        timings: dict[str, float] = {}

        def lap(name: str, started: float) -> None:
            timings[name] = round(time.perf_counter() - started, 2)

        # 1) Make follow-ups standalone ("quarter sales for that one" -> "... for Charleston Fashions Direct?").
        #    Only when the question refers back; a self-contained question goes through unchanged.
        standalone = question
        if history and needs_context(question):
            t = time.perf_counter()
            standalone = self.condense(question, history)
            lap("condense", t)

        # 2) Route
        t = time.perf_counter()
        if force_route:
            chosen, method = force_route, "forced"
        else:
            chosen, method = route_question(standalone, self.router_llm)
            lap("routing", t)

        result = {"question": question, "standalone_question": standalone, "route": chosen,
                  "route_method": method, "sql": None, "columns": [], "rows": [], "sql_error": None,
                  "sql_warnings": [], "sources": [], "timings": timings}

        # 3a) Analytical path: text-to-SQL over the full data
        if chosen == "analytical" and self.schema:
            t = time.perf_counter()
            sql_result = generate_and_run(standalone, self.sql_llm, self.schema)
            lap("sql", t)
            result.update(sql=sql_result["sql"], columns=sql_result["columns"], rows=sql_result["rows"],
                          sql_error=sql_result["error"], sql_warnings=sql_result.get("warnings", []))
            if sql_result.get("warnings"):
                # Still impossible after a retry: don't present a wrong number. The documents may state the
                # figure (e.g. the annual report's turnover), so answer from them instead.
                result["route"] = "semantic (SQL result implausible, fell back)"
            elif not sql_result["error"]:
                t = time.perf_counter()
                support = self.retriever.invoke(standalone, k=3, doc_types={"text"})
                lap("retrieval", t)
                t = time.perf_counter()
                table = rows_to_markdown(sql_result["columns"], sql_result["rows"])
                reply = self.llm.invoke(prompts.analytical_messages(
                    standalone, sql_result["sql"], table, format_context(support)))
                lap("generation", t)
                result.update(answer=reply.content, sources=source_list(support))
                timings["total"] = round(sum(timings.values()), 2)
                return result
            else:
                result["route"] = "semantic (SQL failed, fell back)"

        # 3b) Semantic path: hybrid retrieval + grounded generation.
        #     After an analytical fallback, search written documents only: the question needs a calculated
        #     figure, and given a few spreadsheet-row chunks the model does its own (wrong) arithmetic on
        #     them; a report that states the figure is the only safe source.
        fell_back = "fell back" in result["route"]
        t = time.perf_counter()
        docs = self.retriever.invoke(standalone, doc_types={"text"} if fell_back else None)
        lap("retrieval", t)
        if not docs:
            result["answer"] = "The knowledge base is empty. Run `python -m src.ingest` first."
            return result
        t = time.perf_counter()
        ask = standalone
        if fell_back:   # the calculation failed: quote what a report states, don't compute a new number
            ask += ("\n(The data calculation for this failed. Answer only with a figure that a document states "
                    "for exactly this subject, quoted as written and cited. Do not calculate anything. If no "
                    "document states it, say you don't have that information.)")
        reply = self.llm.invoke(prompts.semantic_messages(ask, format_context(docs)))
        lap("generation", t)
        result.update(answer=reply.content, sources=source_list(docs))
        timings["total"] = round(sum(timings.values()), 2)
        return result


def main() -> None:
    pipeline = RAGPipeline()
    print(f"Loaded {pipeline.retriever.size} chunks. LLM: {config.LLM_MODEL}. Type 'exit' to quit.\n")
    history: list[dict] = []
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        result = pipeline.answer(question, history)
        print(f"\nAssistant ({result['route']}): {result['answer']}")
        if result["sql"]:
            print(f"\n  SQL: {result['sql']}")
        for s in result["sources"]:
            print(f"  - {s['citation']} (score {s['score']})")
        print(f"  timings: {result['timings']}\n")
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": result["answer"]}]


if __name__ == "__main__":
    main()
