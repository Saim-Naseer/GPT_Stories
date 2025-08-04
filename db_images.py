import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer


load_dotenv()

# Initialize Qdrant client and embedder (ensure env vars are set)
qdrant = QdrantClient(
    url=os.getenv("QDRANT_URL", "http://localhost:6333"),
    api_key=os.getenv("QDRANT_API_KEY", None)
)
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "stories")
embedder = SentenceTransformer(os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"))

def batch_generate2(pos_prompts, neg_prompts, top_k=5):
    """
    For each positive/negative prompt pair, query Qdrant to find
    the closest pre-generated image chunk and return its URL.

    Args:
      pos_prompts: List[str] of positive prompts
      neg_prompts: List[str] of negative prompts
      top_k: int number of nearest neighbors to retrieve (default 1)

    Returns:
      List[str] of image URLs matching each prompt pair
    """
    urls = []
    for pos, neg in zip(pos_prompts, neg_prompts):
        # 1) Embed the combined prompt
        text = f"{pos} {neg}"
        vector = embedder.encode(text).tolist()

        # 2) Search Qdrant
        hits = qdrant.search(
            collection_name=COLLECTION_NAME,
            query_vector={
                "name": "embeddings",   # the vector field you defined
                "vector": vector        # your float list from embedder.encode()
            },
            limit=top_k,
            with_payload=True
        )


        # 3) Extract URL(s) from payload of top hit(s)
        if not hits:
            urls.append(None)
        else:
            inserted = False
            for hit in hits:
                payload = hit.payload or {}
                if not inserted and payload.get("url") not in urls:
                    urls.append(payload.get("url"))
                    inserted=True
    return urls
