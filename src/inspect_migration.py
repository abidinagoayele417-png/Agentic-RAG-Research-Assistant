
import json
import os

import chromadb
from dotenv import load_dotenv
from qdrant_client import QdrantClient

from src.config import CHROMA_DB_DIR, COLLECTION_NAME

load_dotenv()

# 1. Read sample records from ChromaDB
chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DB_DIR)
)
collection = chroma_client.get_collection(COLLECTION_NAME)

data = collection.get(
    limit=3,
    include=["documents", "metadatas", "embeddings"]
)

print("========== ORIGINAL CHROMA RECORDS ==========")

for i in range(len(data["ids"])):
    document = data["documents"][i]
    metadata = data["metadatas"][i]
    embedding = data["embeddings"][i]

    print(f"\nRecord {i + 1}")
    print("ID:", data["ids"][i])
    print("Document length:", len(document or ""))
    print("Embedding dimensions:", len(embedding))
    print("Document preview:", (document or "")[:150])

    node_content = metadata.get("_node_content")

    if node_content:
        node = json.loads(node_content)
        print("Node type:", node.get("class_name"))
        print("Node text length:", len(node.get("text", "")))
        print("Node metadata keys:", list(node.get("metadata", {}).keys()))

# 2. Verify the Qdrant destination
qdrant_client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY")
)

info = qdrant_client.get_collection("research_papers_768")

print("\n========== QDRANT DESTINATION ==========")
print("Collection: research_papers_768")
print("Points currently stored:", info.points_count)
print("Vector size:", info.config.params.vectors.size)
print("Status:", info.status)
