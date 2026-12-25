import asyncio

import httpx


async def fetch_tag(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    tag: str,
    per_page: int,
) -> list[dict]:
    async with semaphore:
        response = await client.get(
            "https://dev.to/api/articles",
            params={"tag": tag, "per_page": per_page},
        )
        response.raise_for_status()
        return response.json()

async def fetch_full_article(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    id: int,
):
    async with semaphore:
        response = await client.get(f"https://dev.to/api/articles/{id}")
        response.raise_for_status()
        return response.json()


async def fetch_articles(tags: list[str], per_page: int = 10):
    semaphore = asyncio.Semaphore(5)

    async with httpx.AsyncClient(timeout=10.0) as client:
        articles = [fetch_tag(client, semaphore, tag, per_page) for tag in tags]
        articles = await asyncio.gather(*articles)

    ids = set()
    for tag in articles:
        for a in tag:
            ids.add(a["id"])

    async with httpx.AsyncClient(timeout=10.0) as client:
        full_articles = [fetch_full_article(client, semaphore, id) for id in ids]
        full_articles = await asyncio.gather(*full_articles)

    return full_articles
