import redis
import hashlib
import json
from typing import Optional, List
from app.config.config import settings

class RedisCache:
    def __init__(self):
        self.enabled = False
        self.redis_client = None
        self.local_cache = {}  # Fallback dictionary for local development

        if settings.REDIS_URL and settings.REDIS_URL.lower() != "none":
            try:
                self.redis_client = redis.from_url(settings.REDIS_URL, decode_responses=True)
                # Test connection via ping
                self.redis_client.ping()
                self.enabled = True
                print("Redis caching connector initialized successfully.")
            except Exception as e:
                print(f"[Warning] Redis connection failed at {settings.REDIS_URL}: {e}. Using local memory cache.")
        else:
            print("Redis cache is set to None. Running with local in-memory dict cache.")

    def _hash_key(self, prefix: str, key_content: str) -> str:
        """Generates a structured MD5 key name to avoid collision and reduce key length."""
        md5_hash = hashlib.md5(key_content.encode("utf-8")).hexdigest()
        return f"talentscreen:{prefix}:{md5_hash}"

    def get_embedding(self, text: str) -> Optional[List[float]]:
        """Retrieves cached vector embedding if present."""
        key = self._hash_key("embed", text)
        if self.enabled:
            try:
                val = self.redis_client.get(key)
                if val:
                    return json.loads(val)
            except Exception as e:
                print(f"Error reading embedding cache: {e}")
        return self.local_cache.get(key)

    def set_embedding(self, text: str, embedding: List[float], expire: int = 86400):
        """Caches vector embedding. Default expiry is 24 hours."""
        key = self._hash_key("embed", text)
        if self.enabled:
            try:
                self.redis_client.setex(key, expire, json.dumps(embedding))
            except Exception as e:
                print(f"Error writing embedding cache: {e}")
        self.local_cache[key] = embedding

    def get_response(self, context_and_query: str) -> Optional[str]:
        """Retrieves cached LLM answer response if present."""
        key = self._hash_key("llm", context_and_query)
        if self.enabled:
            try:
                return self.redis_client.get(key)
            except Exception as e:
                print(f"Error reading response cache: {e}")
        return self.local_cache.get(key)

    def set_response(self, context_and_query: str, response: str, expire: int = 3600):
        """Caches LLM response. Default expiry is 1 hour."""
        key = self._hash_key("llm", context_and_query)
        if self.enabled:
            try:
                self.redis_client.setex(key, expire, response)
            except Exception as e:
                print(f"Error writing response cache: {e}")
        self.local_cache[key] = response
