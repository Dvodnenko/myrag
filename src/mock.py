import asyncio

from .articles import fetch_articles
from .db import milvus_client, COLLECTION, engine, text
from .embeddings import embed, split


def mock_data():
    tags = ("rag", "sql", "python", "fastapi", "redis", "ml",
            "git", "github", "postgres")
    articles = asyncio.run(fetch_articles(tags, 10))

    milvus_data = []
    postgres_data = []

    for article in articles:
        for chunk_index, section in split(article["body_markdown"]).items():
            milvus_data.append({
                "vector": list(embed(section))[0],
                "article_id": article["id"],
                "chunk_index": chunk_index,
                "section": section,
            })
        postgres_data.append({
            "id": article["id"],
            "article": article["body_markdown"],
            "url": article["url"],
        })

    milvus_client.insert(COLLECTION, milvus_data)
    
    stmt = text("""
        INSERT INTO articles (id, article, url) VALUES (:id, :article, :url)
        ON CONFLICT (id) DO UPDATE SET article = :article, url = :url;
    """)
    with engine.begin() as conn:
        conn.execute(stmt, postgres_data)


mock_data()
