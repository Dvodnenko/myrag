from .mock import mock_data
from .embeddings import embed
from .search import search


def main():
    # mock_data()

    q = input("ask:")

    embedded_q = list(embed(q))[0]
    similar = search(embedded_q, k=2)

    for a in similar:
        print("{}: {}".format(a["title"], a["url"]))


if __name__ == "__main__":
    main()
