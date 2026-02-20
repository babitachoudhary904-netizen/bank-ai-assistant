from langchain_chroma import Chroma
from config import embedding_model

DB_DIR = "chroma_db"

def get_vectorstore():
    return Chroma(
        persist_directory=DB_DIR,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"}  # ensures proper similarity math
    )