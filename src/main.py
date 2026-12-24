from .mock import mock_data
from .embeddings import embed
from .search import search
from .llm import ask_llm
from .db import init_postgres


def main():
    init_postgres()

    # mock_data()

    q = "how do i find rows with certain tags in postgres?"

    embedded_q = list(embed(q))[0]
    similar = search(embedded_q, k=1, similarity_threshold=.5)

    context = "\n\n".join(s["text"] for s in similar)

    response = ask_llm(q, context)
    print(response)


if __name__ == "__main__":
    main()
