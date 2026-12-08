import numpy as np

DIMENSIONS = 1536
NUM_VECTORS = 10_000
NUM_CLUSTERS = 2_000
NOISE = 1.0
SEED = 0


def _centers(rng):
    return rng.normal(size=(NUM_CLUSTERS, DIMENSIONS))


def sample_vectors():
    """10,000 vectors grouped around 2,000 cluster centers"""
    rng = np.random.default_rng(SEED)
    centers = _centers(rng)
    picks = rng.integers(0, NUM_CLUSTERS, NUM_VECTORS)
    noise = NOISE * rng.normal(size=(NUM_VECTORS, DIMENSIONS))
    return (centers[picks] + noise).astype(np.float32)


def query_vectors(count: int = 50):
    """New vectors drawn from the same clusters, used as queries"""
    rng = np.random.default_rng(SEED)
    centers = _centers(rng)
    query_rng = np.random.default_rng(SEED + 1)
    picks = query_rng.integers(0, NUM_CLUSTERS, count)
    noise = NOISE * query_rng.normal(size=(count, DIMENSIONS))
    return (centers[picks] + noise).astype(np.float32)
