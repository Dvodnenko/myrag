import numpy as np

from .feature_scaler import FeatureScaler
from .milvus_manager import MilvusManager

FEATURE_ORDER = [
    "energy",
    "valence",
    "danceability",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "tempo",
    "loudness",
]

# A tiny fake catalog. Replace with real data pulled from your friend's API
# / Spotify's audio-features endpoint / a public dataset.
RAW_CATALOG = [
    {"title": "Neon Pulse", "genre": "electronic", "artist": "Arc Lights", "mood": "energetic",
     "energy": 0.91, "valence": 0.75, "danceability": 0.88, "acousticness": 0.02,
     "instrumentalness": 0.60, "speechiness": 0.05, "tempo": 128, "loudness": -4.5},
    {"title": "Quiet Rooms", "genre": "acoustic", "artist": "Mara Vale", "mood": "calm",
     "energy": 0.18, "valence": 0.40, "danceability": 0.30, "acousticness": 0.92,
     "instrumentalness": 0.05, "speechiness": 0.03, "tempo": 76, "loudness": -14.2},
    {"title": "Concrete Skyline", "genre": "hip-hop", "artist": "Denz", "mood": "confident",
     "energy": 0.70, "valence": 0.55, "danceability": 0.80, "acousticness": 0.10,
     "instrumentalness": 0.00, "speechiness": 0.30, "tempo": 92, "loudness": -6.0},
    {"title": "Midnight Drive", "genre": "electronic", "artist": "Arc Lights", "mood": "moody",
     "energy": 0.65, "valence": 0.30, "danceability": 0.60, "acousticness": 0.05,
     "instrumentalness": 0.70, "speechiness": 0.04, "tempo": 110, "loudness": -7.5},
    {"title": "Slow Bloom", "genre": "acoustic", "artist": "Mara Vale", "mood": "hopeful",
     "energy": 0.30, "valence": 0.65, "danceability": 0.35, "acousticness": 0.85,
     "instrumentalness": 0.10, "speechiness": 0.03, "tempo": 84, "loudness": -11.0},
    {"title": "Riot Room", "genre": "rock", "artist": "The Voltage", "mood": "aggressive",
     "energy": 0.95, "valence": 0.50, "danceability": 0.55, "acousticness": 0.01,
     "instrumentalness": 0.02, "speechiness": 0.06, "tempo": 150, "loudness": -3.0},
    {"title": "Rooftop Static", "genre": "hip-hop", "artist": "Denz", "mood": "reflective",
     "energy": 0.45, "valence": 0.35, "danceability": 0.65, "acousticness": 0.15,
     "instrumentalness": 0.00, "speechiness": 0.25, "tempo": 88, "loudness": -8.0},
    {"title": "Glass Horizon", "genre": "electronic", "artist": "Ionwave", "mood": "dreamy",
     "energy": 0.55, "valence": 0.60, "danceability": 0.50, "acousticness": 0.20,
     "instrumentalness": 0.80, "speechiness": 0.03, "tempo": 100, "loudness": -9.0},
]


def main():
    # --- 1 & 2: fit the scaler on the catalog ---
    scaler = FeatureScaler(feature_order=FEATURE_ORDER)
    scaler.fit(RAW_CATALOG)
    scaler.save("scaler.json")
    print(f"Fitted scaler on {len(RAW_CATALOG)} songs, dim={scaler.dim}")

    # --- 3: transform every song ---
    song_vectors = []
    for song in RAW_CATALOG:
        vec = scaler.transform(song)
        song_vectors.append(vec)
        norm_check = np.linalg.norm(vec)
        assert abs(norm_check - 1.0) < 1e-6, "vector should be unit length"

    print("All song vectors unit-normalized (sanity check passed).")

    # --- 4: push into Milvus (Lite) ---
    manager = MilvusManager(uri="./song_recs.db", collection_name="songs")
    manager.create_collection(dim=scaler.dim, drop_existing=True)

    songs_to_insert = [
        {
            "vector": vec,
            "title": raw["title"],
            "genre": raw["genre"],
            "artist": raw["artist"],
            "mood": raw["mood"],
        }
        for raw, vec in zip(RAW_CATALOG, song_vectors)
    ]
    ids = manager.insert_songs(songs_to_insert)
    print(f"Inserted {len(ids)} songs. Collection count = {manager.count()}")

    # --- 5: fake a user preference vector ---
    # Pretend this user has been leaning towards high-energy electronic
    # tracks: average a couple of relevant song vectors (rough stand-in
    # for what your LMS update rule would converge towards).
    liked_indices = [0, 3]  # Neon Pulse, Midnight Drive
    theta = np.mean([song_vectors[i] for i in liked_indices], axis=0)
    theta = theta / np.linalg.norm(theta)  # keep theta unit-normalized too

    print("\n--- Plain similarity search (no filter) ---")
    results = manager.search_similar(theta, top_k=4)
    for r in results:
        print(f"  {r['score']:.3f}  {r['title']:<18} ({r['genre']}, {r['artist']})")

    # --- 6: filtered search example ---
    print("\n--- Filtered search: only 'electronic' genre ---")
    results = manager.search_similar(
        theta, top_k=4, filter_expr="genre == 'electronic'"
    )
    for r in results:
        print(f"  {r['score']:.3f}  {r['title']:<18} ({r['genre']}, {r['artist']})")

    # --- exclude_ids example: pretend the user already heard song id ids[0] a lot ---
    print("\n--- Search excluding an already-heavy-rotation song ---")
    results = manager.search_similar(theta, top_k=4, exclude_ids=[ids[0]])
    for r in results:
        print(f"  {r['score']:.3f}  {r['title']:<18} ({r['genre']}, {r['artist']})")


if __name__ == "__main__":
    main()
