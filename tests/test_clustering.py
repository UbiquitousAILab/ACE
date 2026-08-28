import numpy as np
from ace.clustering import louvain_clustering, preprocess


def test_preprocess_is_symmetric_and_nonnegative():
    similarity = np.array([[0, .9, .1], [.9, 0, .2], [.1, .2, 0]], dtype=float)
    graph, info = preprocess(similarity, mode="option_a", baseline=.15)
    assert np.allclose(graph, graph.T)
    assert np.all(graph >= 0)
    assert info["baseline_used"] == .15


def test_louvain_recovers_two_blocks():
    similarity = np.array([
        [0, .9, .05, .05], [.9, 0, .05, .05],
        [.05, .05, 0, .9], [.05, .05, .9, 0],
    ], dtype=float)
    clusters, modularity, _ = louvain_clustering(
        similarity, mode="option_a", baseline=.1, seed=0
    )
    assert {frozenset(c) for c in clusters} == {frozenset({0, 1}), frozenset({2, 3})}
    assert modularity > 0
