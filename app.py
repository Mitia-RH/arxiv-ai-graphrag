"""Streamlit interface: GraphRAG chat, insights and graph. Run with: streamlit run app.py"""
import logging

import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

import requests 
from src.llm.llm_client import capture_thinking, is_available, warm_up

import config
from src.database.analytics import compute_analytics
from src.database.neo4j_client import Neo4jClient
from src.database.repository import (
    get_community_summary,
    get_graph_stats,
    get_paper_neighborhood,
    get_papers_per_month,
    get_top_pagerank,
)
from src.database.schema import create_schema
from src.ingestion import pipeline
from src.llm import graph_rag
from src.llm.llm_client import is_available
from src.ui.graph_view import build_neighborhood_graph

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
st.set_page_config(page_title="ArXiv AI GraphRAG", page_icon="🕸️")

AUTHOR_COLOR = "#f0ad4e"
PAPER_COLOR = "#4c78a8"


@st.cache_resource
def get_client() -> Neo4jClient:
    client = Neo4jClient()
    create_schema(client)
    return client

STEP_LABELS = {
    "Classify the question": "Choosing the search strategy",
    "Prepare a search": "Preparing the search terms",
    "Generate read-only Cypher": "Writing the Cypher query",
    "You are a scientific research assistant": "Writing the answer",
}


def step_label(task: str) -> str:
    """Turn a prompt's first line into a readable step name."""
    return next((label for prefix, label in STEP_LABELS.items() if task.startswith(prefix)), task)

def show_assistant_details(msg: dict) -> None:
    st.caption(f"Route: {msg.get('route', 'unknown')}")
    steps = msg.get("thinking") or []
    if steps:
        with st.expander(f"🧠 Reasoning ({len(steps)} steps)"):
            for i, step in enumerate(steps, start=1):
                if i > 1:
                    st.divider()
                st.markdown(f"**{i}. {step_label(step['task'])}**")
                st.text(step["thinking"])
    with st.expander("🔎 Cypher query and raw data"):
        st.code(msg["cypher"], language="cypher")
        st.json(msg["rows"])


def answer_question(question: str, show_thinking: bool = False) -> dict:
    """Ask GraphRAG and return a chat message; failures become a visible warning."""
    thoughts: list[dict] = []
    try:
        with capture_thinking(show_thinking) as thoughts:
            res = graph_rag.ask(client, question)
    except requests.Timeout:
        res = {"answer": "", "cypher": "", "rows": [], "route": "error",
               "error": "Ollama took too long to answer. Check `ollama ps`, then try again."}
    except Exception as error:  # For example, Ollama is unavailable.
        res = {"answer": "", "cypher": "", "rows": [], "route": "error", "error": str(error)}
    return {
        "role": "assistant",
        "content": res["answer"] or f"⚠️ {res['error'] or 'No answer was generated.'}",
        "cypher": res["cypher"],
        "rows": res["rows"],
        "route": res["route"],
        "thinking": thoughts,
    }


def render_paper_graph(nodes: list[dict], edges: list[dict]) -> None:
    network = Network(height="650px", width="100%", directed=True, cdn_resources="in_line")
    for node in nodes:
        network.add_node(
            node["id"],
            label=node["label"],
            title=node["kind"].title(),
            shape="dot",
            color=AUTHOR_COLOR if node["kind"] == "author" else PAPER_COLOR,
        )
    for edge in edges:
        network.add_edge(edge["from"], edge["to"], label=edge["label"], arrows="to")
    components.html(network.generate_html(), height=680, scrolling=True)


try:
    client = get_client()
except Exception as error:
    st.error(f"Neo4j is unavailable: {error}\n\nHave you run `docker compose up -d`?")
    st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Neo4j database")
    stats = get_graph_stats(client)
    st.metric("Papers (cs.AI)", stats["papers"])
    st.metric("Cited papers (references)", stats["stubs"])
    st.metric("Authors", stats["authors"])
    st.metric("Citations", stats["citations"])

    st.header("Local LLM")
    show_thinking = st.toggle(
        "Record model reasoning (slower)",
        help="Qwen3 thinks before each step. The reasoning is hidden in a collapsed "
             "'Reasoning' section under each answer.",
    )
    st.write(f"Model: `{config.OLLAMA_THINK_MODEL if show_thinking else config.OLLAMA_MODEL}`")

    ollama_up = is_available()
    st.write("Ollama is running" if ollama_up else "Ollama is unreachable")
    if ollama_up and not st.session_state.get("models_warm"):
        with st.spinner("Loading models into memory..."):
            st.session_state["models_warm"] = warm_up()

    st.header("Ingestion")
    count_col, offset_col = st.columns(2)
    nb = count_col.number_input("Number of papers", 5, 500, 20, step=5)
    offset = offset_col.number_input("Offset", min_value=0, value=0, step=50)
    if st.button("Ingest new papers"):
        try:
            with st.spinner("Fetching and enriching papers (this may take a few minutes)..."):
                pipeline.run(int(nb), offset=int(offset))
        except Exception as error:
            st.error(f"Ingestion failed: {error}")
        else:
            st.rerun()

top_papers = get_top_pagerank(client, 10)
chat_tab, insights_tab, graph_tab = st.tabs(["Chat", "Insights", "Graph"])

# ---------- Chat ----------
with chat_tab:
    st.title("🕸️ ArXiv AI — GraphRAG")
    messages_box = st.container(height=550)
    question = st.chat_input("e.g. Which papers discuss LLM agents?") 
    st.caption("Ask a question about AI research (answers are based on the Neo4j graph).")
    with messages_box:
        history = st.session_state.setdefault("history", [])
        for msg in history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg["role"] == "assistant":
                    show_assistant_details(msg)

        if question:
            history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    msg = answer_question(question, show_thinking)
                st.write(msg["content"])
                show_assistant_details(msg)
            history.append(msg)

# ---------- Insights ----------
with insights_tab:
    st.header("Insights")
    communities = get_community_summary(client)

    if not top_papers or not communities:
        st.info("Graph analytics have not been computed yet.")
        if st.button("Compute analytics", key="compute_analytics"):
            try:
                compute_analytics(client)
            except RuntimeError as error:
                st.error(f"Could not compute analytics: {error}")
            else:
                st.success("Analytics computed.")
                st.rerun()
    else:
        st.subheader("Top 10 papers by PageRank")
        st.dataframe(top_papers, hide_index=True, use_container_width=True)
        st.subheader("Community summary")
        st.dataframe(communities, hide_index=True, use_container_width=True)

    st.subheader("Papers per month")
    monthly_counts = get_papers_per_month(client)
    if monthly_counts:
        st.bar_chart(monthly_counts, x="month", y="paper_count")
    else:
        st.info("No publication-date data is available.")

# ---------- Graph ----------
with graph_tab:
    st.header("Paper neighbourhood")
    titles = {paper["arxiv_id"]: paper["title"] for paper in top_papers}
    selected_id = st.selectbox(
        "Top papers by PageRank",
        options=[None, *titles],
        format_func=lambda arxiv_id: "Select a paper" if arxiv_id is None else titles[arxiv_id],
    )
    arxiv_id = st.text_input("Or enter an arXiv ID").strip() or selected_id

    if arxiv_id is None:
        st.info("Select a top paper or enter an arXiv ID to explore its neighbourhood.")
    elif (neighborhood := get_paper_neighborhood(client, arxiv_id)) is None:
        st.warning(f"No paper found with arXiv ID `{arxiv_id}`.")
    else:
        nodes, edges = build_neighborhood_graph(
            neighborhood["paper"],
            neighborhood["authors"],
            neighborhood["cited"],
            neighborhood["citing"],
            max_nodes=50,
        )
        render_paper_graph(nodes, edges)