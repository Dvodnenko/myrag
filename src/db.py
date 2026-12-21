from pymilvus import MilvusClient


DIM = 384

client = MilvusClient("songs.db")

if not client.has_collection("songs"):
    client.create_collection("songs", DIM)
