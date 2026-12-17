
from llama_index.core.vector_stores import (
    MetadataFilters,
    MetadataFilter,
    FilterOperator
)

from .config import DEFAULT_TOP_K


def create_retriever(
    index,
    selected_papers=None,
    top_k=DEFAULT_TOP_K
):
    """
    Create a semantic retriever.

    Supports searching the complete research library
    or filtering by selected research papers.
    """

    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10.")

    if selected_papers:

        filters = MetadataFilters(
            filters=[
                MetadataFilter(
                    key="file_name",
                    value=paper,
                    operator=FilterOperator.EQ
                )
                for paper in selected_papers
            ],
            condition="or"
        )

        return index.as_retriever(
            similarity_top_k=top_k,
            filters=filters
        )

    return index.as_retriever(
        similarity_top_k=top_k
    )
