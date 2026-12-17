"""Optional feedback experiment. Strictly out-of-fold associations between prior queries and URLs."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse
from scipy.linalg import solve
from retrieval import rank, scale


class Feedback:
    def __init__(self, past, ids, n):
        self.vec = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32
        )
        self.bank = self.vec.fit_transform(past)
        a, b = zip(*[(i, j) for i, docs in enumerate(ids) for j in docs])
        self.labels = sparse.csr_matrix(
            (np.ones(len(a), dtype="f"), (a, b)), shape=(len(past), n)
        )

        # Regularized multi-output linear regression in dual space.
        gram = (self.bank @ self.bank.T).toarray()
        gram.flat[:: len(gram) + 1] += 0.15
        self.coef = solve(gram, self.labels.toarray(), assume_a="pos")

    def predict(self, incoming):
        sim = (self.vec.transform(incoming) @ self.bank.T).toarray()
        top = np.argsort(-sim, axis=1)[:, :40]
        result = []
        for x, t, ridge in zip(sim, top, sim @ self.coef):
            rel = self.labels[t].toarray()
            v = x[t]
            best = (v[:, None] * rel).max(axis=0)
            vote = (v**4) @ rel
            result.append(
                np.column_stack(
                    [best, rank(best), scale(vote), rank(vote), ridge, rank(ridge)]
                )
            )
        return np.array(result, dtype="f")


def feedback_features(qs, gold, folds, pool, n):
    features = np.zeros((len(qs), n, 6), dtype="f")
    # For ranker training, cross-fit a second time *within* the training pool.
    for f in [*np.unique(folds[pool]), -1]:
        train = np.flatnonzero(pool & (folds != f) & np.array([bool(g) for g in gold]))
        ids = np.flatnonzero((folds == f) if f >= 0 else ~pool)
        memory = Feedback([qs[i]["query"] for i in train], [gold[i] for i in train], n)
        features[ids] = memory.predict([qs[i]["query"] for i in ids])
    return features
