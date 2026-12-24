import numpy as np

from .db import milvus_client, COLLECTION, engine, text


def search(
    q: np.ndarray,
    k: int = 1,
    similarity_threshold: float = .8
):
    milvus_client.load_collection(COLLECTION)
    records = milvus_client.search(
        COLLECTION, [q], limit=k,
        output_fields=["article_id"],
        search_params={
            "metric_type": "COSINE",
            "params": {
                "radius": similarity_threshold,
            }
        }
    )[0]
    ids = [r["article_id"] for r in records]

    stmt = text("SELECT article, url FROM articles WHERE id = ANY(:ids)")
    with engine.begin() as conn:
        result = conn.execute(stmt, {"ids": ids})
        rows = result.fetchall()

    return [r[0] for r in rows], [r[1] for r in rows]
