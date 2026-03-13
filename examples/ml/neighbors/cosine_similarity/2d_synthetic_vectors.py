import numpy as np

from examples.ml.plot_utils import plot_cosine_2d
from library.ml.neighbors.vector_search import CosineSearch

np.random.seed(42)
vectors = np.random.rand(20,2)
queries = np.random.rand(3,2)

cs = CosineSearch(normalize=True)
cs.fit(vectors)

top_ids, top_scores = cs.search(queries, k=3, return_scores=True)
print("Top IDs:\n", top_ids)
print("Top Scores:\n", top_scores)

plot_cosine_2d(vectors, queries, top_ids, title="Cosine Search 2D Synthetic")