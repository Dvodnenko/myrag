from .articles import request_articles
from .db import milvus_client, COLLECTION
from .embeddings import embed


def mock_data():
    tags = ("rag", "sql", )
    articles = []
    for tag in tags:
        articles += request_articles(tag, 10)

    data = []
    for article in articles:
        data.append({
            "id": article["id"],
            "vector": list(embed(article["text"]))[0],
            "title": article["title"],
            "url": article["url"],
            "text": article["text"],
        })

    milvus_client.insert(COLLECTION, data)


# mock_data()
