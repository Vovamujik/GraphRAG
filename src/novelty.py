"""Diagnostic micro-recall on seen vs new URLs in the held-out control fold."""

import numpy as np
from evaluate import load_data, split, RESULTS, write_csv


def run():
    qs, _, gold = load_data()
    folds = split(qs, gold)
    train_urls = {d for i, g in enumerate(gold) if folds[i] != 0 for d in g}
    pred = dict(np.load(RESULTS / "predictions.npz"))
    rows = []
    for seen in [True, False]:
        refs = [
            (i, d)
            for i in np.flatnonzero(folds == 0)
            for d in gold[i]
            if (d in train_urls) == seen
        ]
        row = dict(
            seen=int(seen),
            references=len(refs),
            distinct_urls=len({d for _, d in refs}),
        )
        for m in ["bm", "dense", "meta_rank", "rank", "feedback"]:
            row[m] = np.mean([d in pred[m][i, :5] for i, d in refs])
        rows.append(row)
    write_csv("novelty.csv", rows)


if __name__ == "__main__":
    run()
