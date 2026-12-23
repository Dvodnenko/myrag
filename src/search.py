import numpy as np

from .db import milvus_client, COLLECTION


def search(q: np.ndarray, k: int = 1):
    milvus_client.load_collection(COLLECTION)
    return milvus_client.search(
        COLLECTION, [q], limit=k,
        output_fields=["title", "url"]
    )[0]
