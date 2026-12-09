import json
from pathlib import Path
from qdrant_client import QdrantClient, models

DATA_PATH = Path("data/processed/embeddings/chunks_with_embeddings.jsonl")
DB_PATH = "data/qdrant"
COLLECTION = "egyptian_laws"

records = [
    json.loads(line)
    for line in DATA_PATH.open(encoding="utf-8")
    if line.strip()
]

client = QdrantClient(path=DB_PATH)

if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)

client.create_collection(
    collection_name=COLLECTION,
    vectors_config=models.VectorParams(
        size=768,
        distance=models.Distance.COSINE,
    ),
)

points = []
for i, item in enumerate(records):
    payload = {k: v for k, v in item.items() if k != "embedding"}
    points.append(
        models.PointStruct(
            id=i,
            vector=item["embedding"],
            payload=payload,
        )
    )

client.upload_points(
    collection_name=COLLECTION,
    points=points,
    batch_size=32,
)

print("Vector indexing completed.")
print("Indexed chunks:", client.count(COLLECTION).count)
print("Collection:", COLLECTION)

client.close()
