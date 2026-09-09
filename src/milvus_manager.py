from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from pymilvus import MilvusClient, DataType


class MilvusManager:
    def __init__(self, uri: str = "./song_recs.db", collection_name: str = "songs"):
        """
        uri: for Milvus Lite, this is just a local file path (created if it
             doesn't exist yet, e.g. "./song_recs.db"). To point at a real
             Milvus server later, use "http://<host>:19530" instead --
             nothing else in this class needs to change.
        """
        self.uri = uri
        self.collection_name = collection_name
        self.client = MilvusClient(uri=uri)

    # ------------------------------------------------------------------
    # Collection setup
    # ------------------------------------------------------------------

    def create_collection(
        self,
        dim: int,
        scalar_varchar_fields: Sequence[str] = ("genre", "artist", "mood"),
        drop_existing: bool = False,
    ) -> None:
        """
        Creates the songs collection with:
          - id: auto/primary key (int64)
          - vector: FLOAT_VECTOR of size `dim` (your scaled+normalized
            audio-feature vector, e.g. 8 dims from the v1 feature set)
          - one VARCHAR scalar field per entry in scalar_varchar_fields
            (default genre/artist/mood), usable for filtering
          - title: VARCHAR, just for human-readable inspection of results

        dim must match FeatureScaler(...).dim from feature_scaler.py, i.e.
        the number of raw audio features you decided to include.
        """
        if drop_existing and self.client.has_collection(self.collection_name):
            self.client.drop_collection(self.collection_name)

        if self.client.has_collection(self.collection_name):
            raise RuntimeError(
                f"Collection '{self.collection_name}' already exists. "
                f"Pass drop_existing=True if you want to recreate it."
            )

        schema = self.client.create_schema(auto_id=True, enable_dynamic_field=False)
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field(
            field_name="title", datatype=DataType.VARCHAR, max_length=512
        )
        for field in scalar_varchar_fields:
            schema.add_field(
                field_name=field, datatype=DataType.VARCHAR, max_length=256
            )

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type="FLAT",
            metric_type="COSINE",
        )

        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )

    def collection_exists(self) -> bool:
        return self.client.has_collection(self.collection_name)

    def count(self) -> int:
        stats = self.client.get_collection_stats(self.collection_name)
        return int(stats["row_count"])

    # ------------------------------------------------------------------
    # Insertion
    # ------------------------------------------------------------------

    def insert_songs(self, songs: Sequence[dict]) -> list[int]:
        """
        songs: list of dicts, each shaped like:
            {
                "vector": np.ndarray or list[float]  # already scaled + unit-normalized
                "title": "Song Name",
                "genre": "rock",
                "artist": "Some Band",
                "mood": "energetic",
            }
        Any scalar field you declared in create_collection() must be present
        (Milvus will error on a missing required field).

        Returns the list of auto-generated ids for the inserted rows.
        """
        rows = []
        for song in songs:
            row = dict(song)
            vec = row["vector"]
            if isinstance(vec, np.ndarray):
                row["vector"] = vec.astype(float).tolist()
            rows.append(row)

        result = self.client.insert(collection_name=self.collection_name, data=rows)
        return result["ids"]

    def delete_by_ids(self, ids: Sequence[int]) -> None:
        self.client.delete(collection_name=self.collection_name, ids=list(ids))

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search_similar(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        filter_expr: Optional[str] = None,
        exclude_ids: Optional[Sequence[int]] = None,
        output_fields: Sequence[str] = ("title", "genre", "artist", "mood"),
    ) -> list[dict]:
        """
        Core retrieval call: given a user preference vector (theta) or a
        seed song vector, return the top_k most similar songs.

        filter_expr: optional Milvus scalar filter, e.g. "genre == 'rock'"
            or "genre in ['rock', 'metal']" -- applied server-side, in the
            same query as the vector search (this is the "filter/boost via
            scalar field" approach discussed, rather than post-filtering
            in Python).
        exclude_ids: song ids to exclude from results, e.g. songs the user
            has already heard a lot (per the "downweight heavy rotation"
            suggestion) or the seed song itself.

        Returns a list of dicts: [{"id":..., "score":..., "title":..., ...}, ...]
        sorted by similarity, most similar first. `score` here is cosine
        similarity in [-1, 1] (higher = more similar).
        """
        vec = query_vector
        if isinstance(vec, np.ndarray):
            vec = vec.astype(float).tolist()

        combined_expr = filter_expr
        if exclude_ids:
            id_list_str = ", ".join(str(i) for i in exclude_ids)
            exclude_expr = f"id not in [{id_list_str}]"
            combined_expr = (
                f"({filter_expr}) and ({exclude_expr})" if filter_expr else exclude_expr
            )

        self.client.load_collection(self.collection_name)

        results = self.client.search(
            collection_name=self.collection_name,
            data=[vec],
            limit=top_k,
            filter=combined_expr,
            output_fields=list(output_fields),
        )

        # results is a list (one per query vector); we sent one query vector.
        hits = results[0]
        return [
            {
                "id": hit["id"],
                "score": hit["distance"],  # cosine similarity, higher = more similar
                **hit["entity"],
            }
            for hit in hits
        ]

    def get_vector_by_id(self, song_id: int) -> np.ndarray:
        """Fetch a stored song's vector back out, e.g. to inspect or reuse as a seed."""
        result = self.client.get(
            collection_name=self.collection_name,
            ids=[song_id],
            output_fields=["vector"],
        )
        if not result:
            raise KeyError(f"No song with id={song_id}")
        return np.array(result[0]["vector"])
