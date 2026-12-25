from .embeddings import embed
from .search import search
from .llm import ask_llm
from .db import init_postgres


def main():
    init_postgres()

    q = "how can i add hybrid search to my RAG in Python?"

    embedded_q = list(embed(q))[0]
    similar = search(embedded_q, k=5, similarity_threshold=.5)

    context = "\n\n".join(similar[0])

    response = ask_llm(q, context)
    print(response, end="\n\n")

    print("resources used:")
    for url in similar[1]:
        print(url)


if __name__ == "__main__":
    main()
