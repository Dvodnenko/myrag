import numpy as np

from .milvus_manager import MilvusManager


class Agent:
    def __init__(
        self,
        db_instance: MilvusManager,
        step_size: float = .08
    ):
        self.db_instance = db_instance
        self.step_size = step_size

    def select_song(self, user: np.ndarray) -> dict:
        song = self.db_instance.search_similar(
            user,
            top_k=1,
        )[0]
        return song

    def update(
        self,
        user: np.ndarray, # user's preferences vector
        song: np.ndarray, # song's vector
        feedback: float,  # numeric feedback for recommendation
    ) -> np.ndarray:
        """return user's updated & normalized preferences vector"""
        theta = user + self.step_size*(feedback - user.dot(song))*song
        theta /= np.linalg.norm(theta) # L2 normalization
        return theta

db = MilvusManager()
agent = Agent(db)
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
