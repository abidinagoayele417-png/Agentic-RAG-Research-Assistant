
import os
import chromadb

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from llama_index.core.schema import TextNode
from llama_index.vector_stores.qdrant import QdrantVectorStore

from src.config import CHROMA_DB_DIR, COLLECTION_NAME

load_dotenv()

QDRANT_COLLECTION = "research_papers_768"
BATCH_SIZE = 10
EXPECTED_TOTAL = 2350
EXPECTED_DIMENSION = 768

# 1. Connect to ChromaDB
print("Connecting to ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DB_DIR)
)
chroma_collection = chroma_client.get_collection(
    COLLECTION_NAME
)

data = chroma_collection.get(
    include=["documents", "metadatas", "embeddings"]
)

ids = data["ids"]
documents = data["documents"]
metadatas = data["metadatas"]
embeddings = data["embeddings"]

if len(ids) != EXPECTED_TOTAL:
    raise ValueError(f"Expected {EXPECTED_TOTAL} chunks, found {len(ids)}")

print("Original chunks:", len(ids))

# 2. Connect to Qdrant with a longer timeout
print("\nConnecting to Qdrant Cloud...")

qdrant_client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    timeout=180
)

info = qdrant_client.get_collection(QDRANT_COLLECTION)

if info.config.params.vectors.size != EXPECTED_DIMENSION:
    raise ValueError("Qdrant vector dimension is incorrect.")

# 3. Find IDs already uploaded
print("\nChecking existing Qdrant points...")

existing_ids = set()
offset = None

while True:
    points, next_offset = qdrant_client.scroll(
        collection_name=QDRANT_COLLECTION,
        limit=500,
        offset=offset,
        with_payload=False,
        with_vectors=False
    )

    existing_ids.update(str(point.id) for point in points)

    if next_offset is None:
        break

    offset = next_offset

print("Already uploaded:", len(existing_ids))

# 4. Prepare only missing records
vector_store = QdrantVectorStore(
    client=qdrant_client,
    collection_name=QDRANT_COLLECTION
)

pending_nodes = []

for i in range(len(ids)):
    if ids[i] in existing_ids:
        continue

    if not documents[i] or not documents[i].strip():
        raise ValueError(f"Empty document at record {i}")

    if len(embeddings[i]) != EXPECTED_DIMENSION:
        raise ValueError(f"Invalid embedding at record {i}")

    metadata = dict(metadatas[i] or {})
    metadata.pop("_node_content", None)
    metadata.pop("_node_type", None)

    node = TextNode(
        id_=ids[i],
        text=documents[i],
        metadata=metadata,
        embedding=embeddings[i].tolist()
    )

    pending_nodes.append(node)

print("Remaining to upload:", len(pending_nodes))

# 5. Upload in small batches
for start in range(0, len(pending_nodes), BATCH_SIZE):
    batch = pending_nodes[start:start + BATCH_SIZE]

    vector_store.add(batch)

    uploaded_now = min(start + len(batch), len(pending_nodes))
    print(
        f"Processed {uploaded_now}/{len(pending_nodes)} "
        f"remaining chunks"
    )

# 6. Verify final count
print("\n========== FINAL VERIFICATION ==========")

result = qdrant_client.count(
    collection_name=QDRANT_COLLECTION,
    exact=True
)

print("Original Chroma chunks:", len(ids))
print("Qdrant points:", result.count)

if result.count == EXPECTED_TOTAL:
    print("\nSUCCESS! All 2,350 chunks are in Qdrant Cloud.")
else:
    print("\nMigration incomplete. Existing data has been preserved.")
