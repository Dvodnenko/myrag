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


with open("src/data/songs.json") as file:
    all_songs = json.load(file)
texts = [song_into_text(song) for song in all_songs.values()]

songs_matrix = embed(texts)


def insert(songs):
    data = [
        {"id": id_, "vector": songs[id_-1]}
        for id_ in range(1, 31)
    ]
    client.insert("songs", data)

insert(songs_matrix)


while True:
    user_request = input("Describe a song you wanna find: ")
    embeded_request = embed([user_request])[0]

    scores = songs_matrix @ embeded_request / (
        np.linalg.norm(songs_matrix, axis=1) * np.linalg.norm(embeded_request))
    best = np.argsort(scores)[::-1][:top_k]
    titles = []
    for id_ in best:
        id_ += 1
        str_id = id_ if id_ >= 10 else f"0{id_}"
        song = all_songs[f"song_0{str_id}"]
        titles.append(song["title"])
    print(", ".join(titles), end="\n\n")
