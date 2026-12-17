
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

load_dotenv()

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY")
)

collection_name = "research_papers_768"

if collection_name not in [
    c.name for c in client.get_collections().collections
]:
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=768,
            distance=models.Distance.COSINE
        )
    )
    print("New 768-dimensional collection created!")
else:
    print("Collection already exists.")

info = client.get_collection(collection_name)
print("Collection:", collection_name)
print("Points:", info.points_count)
print("Status:", info.status)
