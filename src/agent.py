
import json

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from .config import (
    LLM_MODEL,
    OLLAMA_BASE_URL,
    CONTEXT_WINDOW
)

from .generator import answer_research_question


def create_research_agent(
    index,
    selected_papers=None,
    top_k=3
):
    """Create an AI research agent with access to the RAG library."""

    @tool
    def search_research_papers(query: str) -> str:
        """Search indexed research papers and retrieve scientific evidence."""

        result = answer_research_question(
            index=index,
            question=query,
            selected_papers=selected_papers,
            top_k=top_k
        )

        return json.dumps(result, ensure_ascii=False)

    model = ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        num_ctx=CONTEXT_WINDOW
    )

    system_prompt = """
You are an autonomous scientific research assistant.

Your job is to help users explore and understand their
indexed research-paper library.

TOOL RULES:

1. Use search_research_papers whenever the user asks
   about research papers or scientific evidence in the library.

2. Search using the user's natural-language question.
   Never require a paper title.

3. Search before answering questions that require
   evidence from the research library.

4. Use the retrieved evidence to answer accurately.

5. Preserve citations such as [S1], [S2], etc.

6. Never invent papers, authors, findings, or citations.

7. If evidence is insufficient, explain the limitation.

8. Answer simple conversational questions directly.

9. Understand follow-up questions using conversation context.
"""

    return create_agent(
        model=model,
        tools=[search_research_papers],
        system_prompt=system_prompt
    )



def run_research_agent(
    index,
    question,
    selected_papers=None,
    top_k=3
):
    """Run the research agent and return structured RAG results."""

    agent = create_research_agent(
        index=index,
        selected_papers=selected_papers,
        top_k=top_k
    )

    try:
        result = agent.invoke({
            "messages": [
                {"role": "user", "content": question}
            ]
        })

        messages = result.get("messages", [])

        for message in reversed(messages):
            if getattr(message, "type", None) == "tool":
                content = message.content

                if isinstance(content, str):
                    return json.loads(content)

    except Exception as error:
        print(f"Agent execution issue: {error}")

    print("Using direct RAG fallback.")

    return answer_research_question(
        index=index,
        question=question,
        selected_papers=selected_papers,
        top_k=top_k
    )
