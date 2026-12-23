import requests


def request_articles(tag: str, per_page: int):
    response = requests.get(
        "https://dev.to/api/articles",
        params={"tag": tag, "per_page": per_page}
    )
    response.raise_for_status()
    articles = response.json()

    for a in articles:
        detail_resp = requests.get(f"https://dev.to/api/articles/{a["id"]}")
        detail_resp.raise_for_status()
        article = detail_resp.json()

        markdown_body = article.get("body_markdown", "")
        if not markdown_body.strip():
            continue

        a["text"] = markdown_body

    return articles
