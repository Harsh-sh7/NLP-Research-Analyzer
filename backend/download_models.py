"""Download the embedding model and NLTK data. Run at build time so cold starts stay fast:

    python -m backend.download_models
"""
from backend.agent.tools.retrieval import embed_texts
from backend.preprocessing import download_nltk_data

if __name__ == "__main__":
    download_nltk_data()
    print(f"Embedding model ready ({embed_texts(['ready']).shape[1]} dimensions)")
