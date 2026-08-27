import time

from src.cache import TTLCache


def test_cache_set_and_get():
    cache = TTLCache(ttl_seconds=10)
    key = cache.make_key("model-a", "hello")
    cache.set(key, "world")
    assert cache.get(key) == "world"


def test_cache_expires():
    cache = TTLCache(ttl_seconds=-1)
    key = cache.make_key("model-a", "hello")
    cache.set(key, "world")
    assert cache.get(key) is None


def test_cache_miss_returns_none():
    cache = TTLCache(ttl_seconds=10)
    assert cache.get("nonexistent-key") is None
