from .articles import request_articles
from .db import milvus_client, COLLECTION, engine, text
from .embeddings import embed, split


def mock_data():
    tags = ("rag", "sql", )
    articles = []
    for tag in tags:
        articles += request_articles(tag, 10)

    milvus_data = []
    postgres_data = []

    for article in articles:
        for chunk_index, section in split(article["text"]).items():
            milvus_data.append({
                "vector": list(embed(section))[0],
                "article_id": article["id"],
                "chunk_index": chunk_index,
                "section": section,
            })
        postgres_data.append({
            "id": article["id"],
            "article": article["text"],
            "url": article["url"],
        })

    milvus_client.insert(COLLECTION, milvus_data)
    with engine.begin() as conn:
        conn.execute(
            text("INSERT INTO articles (id, article, url) VALUES (:id, :article, :url)"),
            postgres_data
        )


mock_data()
