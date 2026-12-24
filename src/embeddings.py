from fastembed import TextEmbedding


embedding_model = TextEmbedding()


def embed(texts: str | list[str]):
    return embedding_model.embed(texts)


def split(
    article_text: str,
    segment_length_threshold: int = 500
) -> dict[int, str]:
    segments = article_text.split("\n\n##")

    for segment in segments:
        if len(segment) > segment_length_threshold:
            segment = segment.split("\n\n###")

    return {i: s for i, s in enumerate(segments)}
