import json

import requests
import numpy as np

from .db import client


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


def embed(texts: list[str]):
    r = requests.post(f"{OLLAMA}/api/embed", json={
        "model": EMBED_MODEL, "input": texts
    })
    return np.array(r.json()["embeddings"])


def insert(all_songs, songs):
    data = [
        {"id": id_, "vector": songs[id_-1],
         "title": all_songs[f"song_0{"0" if id_ < 10 else ""}{id_}"]["title"]}
        for id_ in range(1, 31)
    ]
    client.insert("songs", data)


def search(query: np.ndarray, k: int = 3):
    top_k_results = client.search(
        "songs",
        [query],
        limit=k,
        output_fields=["title"]
    )[0]
    return [obj["title"] for obj in top_k_results]


if not client.has_collection("songs"):
    with open("src/data/songs.json") as file:
        all_songs = json.load(file)
    texts = [song_into_text(song) for song in all_songs.values()]

    songs_matrix = embed(texts)
    insert(all_songs, songs_matrix)


client.load_collection("songs")

while True:
    user_request = input("Describe a song you wanna find: ")
    embeded_request = embed([user_request])[0]

    top_k_results = search(embeded_request, top_k)
    print(", ".join(top_k_results))
    print()
