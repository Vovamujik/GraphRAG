"""Replay all held-out questions and measure generation on a fixed subsample."""

import json
import random
from collections import defaultdict

import numpy as np

from demo import Search
from experiment import RESULTS, load_data, split
from generation import answer


def main():
    qs, _, gold = load_data()
    control = np.flatnonzero(split(qs, gold) == 0).tolist()
    groups = defaultdict(list)
    for i in control:
        groups[qs[i]["question_type"]].append(i)
    rng = random.Random(31415)
    sample = {
        i
        for key in sorted(groups)
        for i in rng.sample(groups[key], round(len(groups[key]) / 8))
    }
    engine = Search()
    rows = []
    with np.load(RESULTS / "predictions.npz") as predictions:
        expected = predictions["rank"]
        mask = predictions["null_mask"]
    for n, i in enumerate(control):
        result = engine.query(qs[i]["query"])
        ids = [d["id"] for d in result["results"]]
        row = {
            "qid": i,
            "type": qs[i]["question_type"],
            "ids": ids,
            "reject": result["abstain"],
            "context_tokens": result["tokens"],
            "matches": ids == expected[i, :5].tolist()
            and result["abstain"] == bool(mask[i]),
        }
        if i in sample:
            row["generation"] = answer(result)
            dense = engine.query(qs[i]["query"], mode="dense")
            row["dense_generation"] = answer(dense)
            row["dense_ids"] = [d["id"] for d in dense["results"]]
        rows.append(row)
        if n % 50 == 0:
            print(n, flush=True)
    print("matches", sum(r["matches"] for r in rows), "sample", len(sample))
    (RESULTS / "audit.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
