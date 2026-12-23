import numpy as np

from .db import milvus_client, COLLECTION


def search(
    q: np.ndarray,
    k: int = 1,
    similarity_threshold: float = .8
):
    milvus_client.load_collection(COLLECTION)
    return milvus_client.search(
        COLLECTION, [q], limit=k,
        output_fields=["title", "url", "text"],
        search_params={
            "metric_type": "COSINE",
            "params": {
                "radius": similarity_threshold,
            }
        }
    )[0]
