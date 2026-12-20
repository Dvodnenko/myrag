from pymilvus import MilvusClient


DIM = 768

client = MilvusClient("songs.db")

if client.has_collection("songs"):
    client.drop_collection("songs")

client.create_collection("songs", DIM)
