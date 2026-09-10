import numpy as np

from .milvus_manager import MilvusManager
from .agents import WHAgent


db = MilvusManager()
agent = WHAgent(db)
theta = np.zeros(8) + 1/(2*np.sqrt(2))

while True:
    song = agent.select_song(theta)
    song_vector = db.get_vector_by_id(song["id"])
    print(f"{song["title"]} by {song["artist"]}, cosine = {song["score"]}")
    feedback = float(input("rate song: "))
    theta_new = agent.update(theta, song_vector, feedback)
    print(theta)
    print(theta_new)
    print()
    theta = theta_new