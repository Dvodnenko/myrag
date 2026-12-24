from .embeddings import embed
from .search import search
from .llm import ask_llm
from .db import init_postgres


def main():
    init_postgres()

    q = "how do i test my rag?"

    embedded_q = list(embed(q))[0]
    similar = search(embedded_q, k=1, similarity_threshold=.5)

    context = "\n\n".join(similar[0])

    response = ask_llm(q, context)
    print(response, end="\n\n")

    print("resources used:")
    for url in similar[1]:
        print(url)


if __name__ == "__main__":
    main()
