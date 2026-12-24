from pymilvus import MilvusClient, DataType
from sqlalchemy import create_engine, text

from .config import POSTGRES_URL


DIM = 384
COLLECTION = "articles"

milvus_client = MilvusClient("articles.db")

def init_milvus():
    schema = milvus_client.create_schema(enable_dynamic_field=True)
    schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DIM)

    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200},
    )

    milvus_client.create_collection(COLLECTION, schema=schema, index_params=index_params)

if not milvus_client.has_collection(COLLECTION):
    init_milvus()


engine = create_engine(POSTGRES_URL)

def init_postgres():
    with engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE IF NOT EXISTS articles (id SERIAL PRIMARY KEY, article TEXT, url TEXT)"
        ))
