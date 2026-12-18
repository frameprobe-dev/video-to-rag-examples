"""A local word-hashing embedding, so the examples run with no model key and no download.

It is a bag of words hashed into a fixed number of buckets, then normalised. Retrieval with it
is keyword overlap, nothing more. It exists so you can see the whole pipeline work end to end
before you pay for anything. Swap it for a real embedding model before you judge result quality.
"""
from __future__ import annotations

import hashlib
import math
import re

DIMENSIONS = 512
_WORD = re.compile(r"[a-z0-9']+")


def hash_vector(text: str, dimensions: int = DIMENSIONS) -> list[float]:
    vector = [0.0] * dimensions
    for word in _WORD.findall(text.lower()):
        digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
        vector[int.from_bytes(digest, "big") % dimensions] += 1.0
    norm = math.sqrt(sum(v * v for v in vector))
    # An empty or symbol-only text gets a zero vector. Cosine similarity against it is 0, not NaN.
    return [v / norm for v in vector] if norm else vector
