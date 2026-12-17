import time
import re

from llama_index.core import Settings, PromptTemplate
from llama_index.llms.ollama import Ollama

from .config import (
    OLLAMA_BASE_URL,
    LLM_MODEL,
    REQUEST_TIMEOUT,
    CONTEXT_WINDOW
)

from .retriever import create_retriever


def configure_llm():
    """Configure the local Ollama language model."""

    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=REQUEST_TIMEOUT,
        context_window=CONTEXT_WINDOW,
        keep_alive="30m",
        additional_kwargs={"num_predict": 250}
    )

    Settings.llm = llm
    return llm
RESEARCH_PROMPT = PromptTemplate(
    """
You are an evidence-based scientific research assistant.

Answer the research question using ONLY the supplied research passages.

STRICT EVIDENCE RULES:

1. Every scientific claim must have a source citation.
2. Use citations in the format [S1], [S2], etc.
3. Use only the source labels supplied with the passages.
4. Never invent experimental results, numbers, authors, or references.
5. Do not attribute a finding to a paper unless its passage supports it.
6. Clearly distinguish experimental findings from general explanations.
7. If the passages do not contain enough evidence, say so.
8. Do not make claims about a specific material unless the evidence supports it.
9. Give a clear, organized scientific answer.
10. Do not create a bibliography or references that were not supplied.

RESEARCH EVIDENCE:
---------------------
{context_str}
---------------------

RESEARCH QUESTION:
{query_str}

Write the scientific answer with inline source citations.
"""
)


def answer_research_question(
    index,
    question,
    selected_papers=None,
    top_k=3
):
    """Retrieve research passages and generate a cited answer."""

    if not question or not question.strip():
        raise ValueError("Please provide a research question.")

    llm = configure_llm()

    retriever = create_retriever(
        index=index,
        selected_papers=selected_papers,
        top_k=top_k
    )

    start_retrieval = time.time()
    retrieved_nodes = retriever.retrieve(question)
    retrieval_time = time.time() - start_retrieval
    print(f"Retrieval time: {retrieval_time:.2f} seconds")

    if not retrieved_nodes:
        return {
            "question": question,
            "answer": (
                "I could not find relevant evidence in the "
                "available research papers."
            ),
            "sources": [],
            "citation_validation": None
        }

    source_context = []
    sources = []

    for i, node in enumerate(retrieved_nodes, start=1):

        source_id = f"S{i}"

        paper = node.metadata.get("file_name", "Unknown")
        page = node.metadata.get("page_label", "Unknown")
        passage = node.text[:800]

        source_context.append(
            f"[{source_id}]\n"
            f"Paper: {paper}\n"
            f"PDF page: {page}\n"
            f"Evidence:\n{passage}"
        )

        sources.append({
            "source_id": source_id,
            "file_name": paper,
            "pdf_page": page,
            "score": node.score,
            "excerpt": passage
        })

    context = "\n\n".join(source_context)
    start_generation = time.time()

    response = llm.predict(
        RESEARCH_PROMPT,
        context_str=context,
        query_str=question
    )
    generation_time = time.time() - start_generation
    print(f"Generation time: {generation_time:.2f} seconds")
    answer = str(response)

    citation_validation = validate_citations(answer, sources)

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "citation_validation": citation_validation
    }


def validate_citations(answer, sources):
    """Check whether cited source IDs exist in the retrieved sources."""

    cited_ids = set(re.findall(r"\[(S\d+)\]", answer))

    available_ids = {
        source["source_id"]
        for source in sources
    }

    valid_ids = cited_ids.intersection(available_ids)
    invalid_ids = cited_ids.difference(available_ids)

    return {
        "cited_sources": sorted(cited_ids),
        "valid_sources": sorted(valid_ids),
        "invalid_sources": sorted(invalid_ids),
        "citation_ids_valid": len(invalid_ids) == 0,
        "uncited_sources": sorted(available_ids - cited_ids)
    }