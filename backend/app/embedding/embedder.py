from typing import List
from sentence_transformers import SentenceTransformer
from app.config.config import settings
from app.cache.redis_cache import RedisCache

class Embedder:
    _instance = None

    def __init__(self):
        # Initialize caching layer (Redis with transparent local fallback)
        self.cache = RedisCache()

    @classmethod
    def get_model(cls) -> SentenceTransformer:
        if cls._instance is None:
            # Lazily load and cache the SentenceTransformer model
            cls._instance = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
        return cls._instance

    def embed_text(self, text: str) -> List[float]:
        """
        Generates embedding vector for a single text chunk.
        Queries the cache layer first to avoid duplicate computation.
        """
        cached = self.cache.get_embedding(text)
        if cached is not None:
            return cached

        model = self.get_model()
        embedding = model.encode(text, convert_to_numpy=True).tolist()
        self.cache.set_embedding(text, embedding)
        return embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embedding vectors for a list of text strings in batch.
        Uses cached values where available, and processes uncached texts in a single batch.
        """
        if not texts:
            return []

        results = [None] * len(texts)
        uncached_indices = []
        uncached_texts = []

        # Step 1: Scan cache for pre-computed embeddings
        for i, text in enumerate(texts):
            cached = self.cache.get_embedding(text)
            if cached is not None:
                results[i] = cached
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        # Step 2: Batch compute any embeddings not found in cache
        if uncached_texts:
            model = self.get_model()
            embeddings = model.encode(uncached_texts, convert_to_numpy=True).tolist()
            
            # Step 3: Map computed embeddings back and save to cache
            for idx, embedding in zip(uncached_indices, embeddings):
                results[idx] = embedding
                self.cache.set_embedding(texts[idx], embedding)

        return results
