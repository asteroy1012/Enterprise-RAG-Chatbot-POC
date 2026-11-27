"""Streamlit chat UI.   Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from src import config
from src.chain import RAGPipeline
from src.ingest import run_ingestion

st.set_page_config(page_title="Enterprise RAG Chatbot", page_icon="📊", layout="wide")

EXAMPLES = [
    "Why did retail sales drop so much in July and August 2014?",
    "What bonus does a District Manager get for 2% growth under the current plan?",
    "Which 5 stores had the highest sales from January to August 2014?",
    "Which business units had the highest turnover in 2014?",
    "What is the total factored pipeline by region?",
    "Which districts fall below the bonus threshold under the FY2014 incentive plan?",
]
ROUTES = {"Auto (router decides)": None, "Force semantic (vector search)": "semantic",
          "Force analytical (SQL)": "analytical"}


@st.cache_resource(show_spinner="Loading models and index...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


def render_details(r: dict) -> None:
    timing = " · ".join(f"{k} {v:.2f}s" for k, v in r["timings"].items())
    st.caption(f"Route: **{r['route']}** ({r['route_method']}) · {timing}")
    if r.get("standalone_question") and r["standalone_question"] != r["question"]:
        st.caption(f"Interpreted as: _{r['standalone_question']}_")
    if r.get("sql_warnings"):
        st.warning("The SQL result failed the sanity check (" + "; ".join(r["sql_warnings"]) +
                   "), so this answer comes from the documents instead.")
    if r.get("sql"):
        failed = r.get("sql_error") or r.get("sql_warnings")
        with st.expander("Generated SQL" + (" (failed)" if failed else "")):
            st.code(r["sql"], language="sql")
            if r.get("sql_error"):
                st.error(r["sql_error"])
            elif r.get("rows"):
                st.dataframe(pd.DataFrame(r["rows"], columns=r["columns"]), hide_index=True)
    if r.get("sources"):
        with st.expander(f"Sources ({len(r['sources'])})"):
            for s in r["sources"]:
                st.markdown(f"**{s['citation']}** · fusion score `{s['score']}`")
                st.text(s["content"])


# ---------------- sidebar
with st.sidebar:
    st.header("Settings")
    st.caption(f"LLM: `{config.LLM_MODEL}`  \nSQL: `{config.SQL_MODEL}`  \nEmbeddings: `{config.EMBED_MODEL}`  \n"
               f"Memory: last {config.HISTORY_TURNS} turns")
    force_route = ROUTES[st.radio("Routing", list(ROUTES))]
    if st.button("Re-run ingestion"):
        with st.spinner("Ingesting new or changed files..."):
            summary = run_ingestion(log=lambda _msg: None)
        st.cache_resource.clear()
        st.success(f"Changed files: {summary['changed']}, chunks added: {summary['chunks_added']}")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    st.subheader("Try asking")
    for example in EXAMPLES:
        if st.button(example, key=example):
            st.session_state.pending = example

# ---------------- main
st.title("📊 Enterprise Performance Assistant")
st.caption("Ask about the spreadsheets and documents in `data/raw`. Answers are grounded in retrieved data, with sources.")

try:
    pipeline = load_pipeline()
except Exception as exc:
    st.error(f"Could not start the pipeline: {exc}\n\nIs Ollama running and are the models pulled?")
    st.stop()

if pipeline.retriever.size == 0:
    st.warning("The index is empty. Run `python -m src.prepare_data`, `python -m src.generate_docs` and `python -m src.ingest`, "
               "or click **Re-run ingestion** in the sidebar.")

messages = st.session_state.setdefault("messages", [])
question = st.chat_input("Ask about performance data...") or st.session_state.pop("pending", None)
if question:
    messages.append({"role": "user", "content": question})

# Render the conversation, answering any user turn that has no answer yet. Streamlit restarts the
# script when new input arrives, so a question sent while the previous one was still being answered
# would otherwise lose that answer (and leave a gap in the conversation memory).
i = 0
while i < len(messages):
    m = messages[i]
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("result"):
            render_details(m["result"])
    unanswered = m["role"] == "user" and (i + 1 == len(messages) or messages[i + 1]["role"] != "assistant")
    if unanswered:
        history = [{"role": x["role"], "content": x["content"]} for x in messages[:i]]
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = pipeline.answer(m["content"], history=history, force_route=force_route)
                except Exception as exc:
                    st.error(f"Error: {exc}\n\nIs Ollama running?")
                    st.stop()
            st.markdown(result["answer"])
            render_details(result)
        messages.insert(i + 1, {"role": "assistant", "content": result["answer"], "result": result})
        i += 1
    i += 1
