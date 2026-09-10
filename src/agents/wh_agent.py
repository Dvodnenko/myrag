import numpy as np

from ..milvus_manager import MilvusManager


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
