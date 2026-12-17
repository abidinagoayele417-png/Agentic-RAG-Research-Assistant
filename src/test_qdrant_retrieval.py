from src.vector_store import load_vector_index
from src.retriever import create_retriever

print("Connecting to Qdrant Cloud...")

index, collection = load_vector_index()

print("Qdrant connected!")
print("Collection points:", collection.points_count)

retriever = create_retriever(index=index, top_k=3)

question = "What is nanotechnology and how is it used in materials science?"

print("\nResearch question:", question)
print("\nSearching research papers...\n")

results = retriever.retrieve(question)

for i, result in enumerate(results, start=1):
    print(f"\n========== RESULT {i} ==========")
    print("Paper:", result.metadata.get("file_name"))
    print("Page:", result.metadata.get("page_label"))
    print("Similarity:", result.score)
    print("Content:")
    print(result.text[:700])

print("\nQDRANT RETRIEVAL TEST COMPLETED!")