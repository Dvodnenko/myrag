OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
top_k = 3


def song_into_text(song: dict):
    format_ = """title - "{title}", artist - "{artist}", album - "{album}", year - {year}.
genres are {genre}, mood is {mood}, tempo {tempo_bpm}, energy {energy}, danceability {danceability}.
instrument: {instruments}, vocals - {vocals}, themes: {themes}, language - {language}, similar artists - {similar_artists}.
description: {description}
    """
    return format_.format_map(song)
