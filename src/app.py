import json
import streamlit as st

from qdrant_client import QdrantClient

from src.vector_store import load_vector_index
from src.agent import run_research_agent

from src.config import (
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION_NAME
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Agentic Research Assistant",
    page_icon="🔬",
    layout="wide"
)


# --------------------------------------------------
# BACKEND INITIALIZATION
# --------------------------------------------------
@st.cache_resource
def initialize_backend():

    index, _ = load_vector_index()

    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=60
    )

    total_chunks, papers = get_research_library(client)

    return index, client, total_chunks, papers


# --------------------------------------------------
# DATABASE INFORMATION
# --------------------------------------------------

def get_research_library(client):

    count_result = client.count(
        collection_name=QDRANT_COLLECTION_NAME,
        exact=True
    )

    total_chunks = count_result.count

    papers = set()
    offset = None

    while True:

        points, next_offset = client.scroll(
            collection_name=QDRANT_COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        for point in points:

            payload = point.payload or {}

            file_name = payload.get("file_name")

            # Fallback: inspect LlamaIndex node payload
            if not file_name and payload.get("_node_content"):

                try:
                    node_data = json.loads(
                        payload["_node_content"]
                    )

                    metadata = node_data.get("metadata", {})
                    file_name = metadata.get("file_name")

                except (TypeError, ValueError):
                    pass

            if file_name:
                papers.add(file_name)

        if next_offset is None:
            break

        offset = next_offset

    return total_chunks, sorted(papers)


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🤖 Agentic Research Assistant")

st.write(
    "An AI-powered research assistant using Agentic RAG "
    "to retrieve, analyze, and answer questions from research papers."
)

st.divider()


# --------------------------------------------------
# LOAD RESEARCH DATABASE
# --------------------------------------------------

try:

    with st.spinner("Connecting to your research library..."):

        index, client, total_chunks, papers = initialize_backend()

    st.sidebar.success("Qdrant Cloud connected")

except Exception as error:

    st.error(f"Could not connect to the research database: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("📚 Research Library")

st.sidebar.metric("Research papers", len(papers))
st.sidebar.metric("Indexed chunks", total_chunks)

st.sidebar.divider()

st.sidebar.subheader("Search settings")

selected_papers = st.sidebar.multiselect(
    "Choose research papers",
    options=papers,
    help="Leave empty to search the entire research library."
)

top_k = st.sidebar.slider(
    "Retrieved passages",
    min_value=1,
    max_value=10,
    value=2
)

st.sidebar.divider()

st.sidebar.caption(
    "Powered by LlamaIndex, Qdrant Cloud and Ollama."
)


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# DISPLAY PREVIOUS MESSAGES
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            for source in message.get("sources", []):

                with st.expander(
                    f"[{source['source_id']}] "
                    f"{source['file_name']} — "
                    f"PDF page {source['pdf_page']}"
                ):

                    st.write("Retrieved evidence:")
                    st.write(source["excerpt"])

                    if source.get("score") is not None:

                        st.caption(
                            f"Similarity score: "
                            f"{source['score']:.4f}"
                        )

            validation = message.get("citation_validation")

            if validation:

                if validation["citation_ids_valid"]:

                    st.caption("Citation IDs passed validation.")

                else:

                    st.warning(
                        "The generated answer contains citation "
                        "IDs that were not in the retrieved sources."
                    )


# --------------------------------------------------
# USER QUESTION
# --------------------------------------------------

question = st.chat_input(
    "Ask a scientific question about your research papers..."
)


# --------------------------------------------------
# GENERATE ANSWER
# --------------------------------------------------

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    try:

        with st.spinner(
            "Searching research papers and generating your answer..."
        ):

            result = run_research_agent(
            index=index,
            question=question,
            selected_papers=selected_papers or None,
            top_k=top_k
        )

        answer = result["answer"]

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": result["sources"],
            "citation_validation": result["citation_validation"]
        })

    except Exception as error:

        st.session_state.messages.append({
            "role": "assistant",
            "content": f"An error occurred: {error}",
            "sources": [],
            "citation_validation": None
        })

    st.rerun()