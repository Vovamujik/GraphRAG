"""Generate signal matrices. Labels are confined to split construction and evaluation/training."""

import json
import time
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from retrieval import INDEX, ROOT, Retriever

RESULTS = ROOT / "results"
CACHE = ROOT / ".cache"
TOP = 80


def load_data():
    qs = json.loads((ROOT / "data/MultiHopRAG.json").read_text())
    docs = json.loads((ROOT / "data/corpus.json").read_text())
    ids = {d["url"]: i for i, d in enumerate(docs)}
    gold = [sorted(set(ids[e["url"]] for e in q["evidence_list"])) for q in qs]
    assert len(ids) == len(docs) == 609 and len(qs) == 2556
    return qs, docs, gold


def split(qs, gold):
    # Empty evidence sets are independent null cases. Protect repeated non-empty URL sets.
    types = [q["question_type"] for q in qs]
    keys = [str(g) if g else f"null{i}" for i, g in enumerate(gold)]
    folds = np.full(len(qs), -1)
    for k, (_, test) in enumerate(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=31415).split(
            keys, types, keys
        )
    ):
        folds[test] = k
    assert min(folds) == 0
    return folds


def score_matrix(signals):
    return np.column_stack(list(signals.values())).astype("f")


def collect():
    start = time.monotonic()
    qs, docs, gold = load_data()
    folds = split(qs, gold)
    RESULTS.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    (RESULTS / "folds.json").write_text(json.dumps(folds.tolist()))
    print("fold counts", np.bincount(folds))
    engine = Retriever()
    print("index loaded in", time.monotonic() - start)
    vectors = np.load(INDEX / "dense_queries.npy")
    x, qx, sparse_x = [], [], []
    selected = np.lib.format.open_memmap(
        CACHE / "selections.npy", mode="w+", dtype="i", shape=(len(qs), len(docs), 10)
    )
    for i, (q, vector) in enumerate(zip(qs, vectors, strict=True)):
        sig, gate, passage = engine.features(q["query"], vector)
        x.append(score_matrix(sig))
        sparse_x.append(score_matrix(engine.features(q["query"], None)[0]))
        qx.append(gate)
        selected[i] = engine.selections(passage)
        if i % 250 == 0:
            print(i, "elapsed", round(time.monotonic() - start, 1), flush=True)
    np.save(CACHE / "features.npy", np.array(x))
    np.save(CACHE / "gate.npy", np.array(qx))
    np.save(CACHE / "sparse.npy", np.array(sparse_x))
    (CACHE / "columns.json").write_text(json.dumps(list(sig)))
    print("finished", time.monotonic() - start)


if __name__ == "__main__":
    collect()
