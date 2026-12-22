from pymilvus import MilvusClient, DataType


DIM = 384
COLLECTION = "songs"

client = MilvusClient("songs.db")

if not client.has_collection(COLLECTION):
    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DIM)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200},
    )

    client.create_collection(COLLECTION, schema=schema, index_params=index_params)
