from fastembed import TextEmbedding


embedding_model = TextEmbedding()


def embed(texts: str | list[str]):
    return embedding_model.embed(texts)
