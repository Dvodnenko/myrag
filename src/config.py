import os

from dotenv import load_dotenv


load_dotenv(override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

POSTGRES_URL = "postgresql+psycopg://{}:{}@{}:{}/{}".format(
    os.getenv("PG_USER"),
    os.getenv("PG_PASSWORD"),
    os.getenv("PG_HOST"),
    os.getenv("PG_PORT"),
    os.getenv("PG_DB"),
)
