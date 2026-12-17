"""Hit and reciprocal rank with a literal fact match in each whole article or extract."""

import sqlite3

import numpy as np
from evaluate import (
    CACHE,
    RESULTS,
    INDEX,
    Packer,
    fact_hits,
    load_data,
    split,
    write_csv,
)


def run():
    qs, docs, gold = load_data()
    folds = split(qs, gold)
    pred = dict(np.load(RESULTS / "predictions.npz"))
    selected = np.load(CACHE / "selections.npy", mmap_mode="r")
    with sqlite3.connect(INDEX / "graph.sqlite") as db:
        records = db.execute("SELECT article,text FROM passage ORDER BY id").fetchall()
    p = Packer(docs, [t for _, t in records], np.array([a for a, _ in records]))
    whole = [d["body"].replace(" ", "").replace("\n", "") for d in docs]
    result = []
    for mode in ["bm", "dense", "final", "rank", "feedback"]:
        for depth in [4, 8, None]:
            observations = []
            for i in np.flatnonzero(folds == 0):
                if not gold[i]:
                    continue
                facts = [e["fact"] for e in qs[i]["evidence_list"]]
                found = 0
                for rank, article in enumerate(pred[mode][i], start=1):
                    text = (
                        p.pack([article], selected[i], depth)
                        if depth
                        else whole[article]
                    )
                    if any(fact_hits(text, facts)):
                        found = rank
                        break
                observations.append(
                    (0 < found <= 4, found > 0, 1 / found if found else 0)
                )
            hit4, hit10, mrr10 = np.mean(observations, axis=0)
            result.append(
                dict(
                    method=mode,
                    depth=depth or "full",
                    hit4=hit4,
                    hit10=hit10,
                    mrr10=mrr10,
                )
            )
    write_csv("fact_metrics.csv", result)


if __name__ == "__main__":
    run()
