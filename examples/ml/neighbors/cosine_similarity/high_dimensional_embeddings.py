import numpy as np

from examples.ml.plot_utils import plot_topk_scores
from library.ml.neighbors.vector_search import CosineSearch

np.random.seed(42)
vectors = np.random.rand(100,50)
queries = np.random.rand(2,50)

cs = CosineSearch(normalize=True)
cs.fit(vectors)

top_ids, top_scores = cs.search(queries, k=5, return_scores=True)
print("Top IDs:\n", top_ids)
print("Top Scores:\n", top_scores)

plot_topk_scores(top_scores, top_ids, query_idx=0, title="Top-5 Cosine Similarities (Query 0)")

plot_topk_scores(top_scores, top_ids, query_idx=1, title="Top-5 Cosine Similarities (Query 1)")