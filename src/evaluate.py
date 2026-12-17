"""Recompute all metrics from rankings. Gold facts are used only for evaluation."""

import csv
import json
import sqlite3

import numpy as np
from experiment import CACHE, RESULTS, INDEX, load_data, split
from packing import Packer, fact_hits


def write_csv(name, rows):
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def doc_metrics(order, gold, query_ids, reject=None):
    idx = [i for i in query_ids if gold[i]]
    if not idx:
        raise ValueError(
            "Retrieval metrics need a query with evidence. Use null_result for nulls."
        )
    hits = np.array([[j in gold[i] for j in order[i]] for i in idx])
    if reject is not None:
        hits[reject[idx]] = False
    lengths = np.array([len(gold[i]) for i in idx])
    metrics = {}
    for k in (1, 3, 4, 5, 10):
        count = hits[:, :k].sum(1)
        metrics[f"recall{k}"] = count / lengths
        metrics[f"hit{k}"] = count > 0
        metrics[f"all{k}"] = count == lengths
        metrics[f"mrr{k}"] = (hits[:, :k] / np.arange(1, k + 1)).max(axis=1)
    return {key: float(v.mean()) for key, v in metrics.items()}, metrics["recall5"]


def ci(delta, gold, query_ids):
    # Paired cluster bootstrap. Reuse an entire evidence group as a sampling unit.
    keys = [str(gold[i]) for i in query_ids if gold[i]]
    _, group = np.unique(keys, return_inverse=True)
    total = np.bincount(group, weights=delta)
    counts = np.bincount(group)
    draws = np.random.default_rng(42).integers(len(total), size=(5000, len(total)))
    resampled = total[draws].sum(1) / counts[draws].sum(1)
    return [float(delta.mean()), *np.quantile(resampled, [0.025, 0.975]).tolist()]


def null_result(gold, rows, mask):
    null = np.array([not gold[i] for i in rows])
    reject = mask[rows]
    tp, fp, fn, tn = (
        int(v.sum())
        for v in (null & reject, ~null & reject, null & ~reject, ~null & ~reject)
    )
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / max(1, tp + fp),
        recall=tp / (tp + fn),
        f1=2 * tp / (2 * tp + fp + fn),
        accuracy=(tp + tn) / len(null),
    )


def pack_order(order, scores, threshold):
    if threshold is None:
        return order
    keep = max(2, int((scores[: len(order)] >= threshold).sum()))
    return order[:keep]


def evaluate():
    qs, docs, gold = load_data()
    folds = split(qs, gold)
    assert folds.tolist() == json.loads((RESULTS / "folds.json").read_text())
    pred = dict(np.load(RESULTS / "predictions.npz"))
    scores = dict(np.load(RESULTS / "scores.npz"))
    mask = pred.pop("null_mask")
    probs = pred.pop("null_probs")
    for x in pred.values():
        assert x.shape == (len(qs), 10) and all(len(set(row)) == 10 for row in x)
    control = np.flatnonzero(folds == 0)
    subsets = {"control": control, "oof": np.arange(len(qs))}
    rows, summary = [], {}
    meta = json.loads((INDEX / "dense_meta.json").read_text())
    for name, qids in subsets.items():
        by_type = {
            kind: [i for i in qids if qs[i]["question_type"] == kind + "_query"]
            for kind in ["comparison", "temporal", "inference", "null"]
        }
        data = summary[name] = dict(
            n=len(qids),
            types={t: len(v) for t, v in by_type.items()},
            null=null_result(gold, qids, mask),
            ci={},
            methods={},
            encoder_mean=float(np.mean(np.array(meta["query_token_counts"])[qids])),
        )
        recalls = {}
        for m, order in pred.items():
            for kind, idx in {"all": qids, **by_type}.items():
                if kind == "null":
                    continue
                metrics, r5 = doc_metrics(order, gold, idx)
                rows.append(dict(split=name, method=m, type=kind, n=len(r5), **metrics))
                if kind == "all":
                    data["methods"][m] = metrics
                    recalls[m] = r5
        for a, b in [
            ("rank", "flat_rank"),
            ("rank", "meta_rank"),
            ("rank", "sparse_rank"),
            ("rank", "bm"),
            ("rank", "dense"),
            ("feedback", "rank"),
            ("feedback", "bm"),
            ("metadata", "hybrid"),
            ("final", "metadata"),
        ]:
            data["ci"][a + "-" + b] = ci(recalls[a] - recalls[b], gold, qids)
        data["after_gate"] = {
            m: doc_metrics(pred[m], gold, qids, mask)[0] for m in ["rank", "feedback"]
        }
    write_csv("metrics.csv", rows)
    train_pairs = {
        (e["url"], e["fact"])
        for i, q in enumerate(qs)
        if folds[i] != 0
        for e in q["evidence_list"]
    }
    test_pairs = [
        (e["url"], e["fact"]) for i in control for e in qs[i]["evidence_list"]
    ]
    summary["overlap"] = dict(
        refs=len(test_pairs), seen=sum(v in train_pairs for v in test_pairs)
    )
    compact = []
    for i, q in enumerate(qs):
        compact.append(
            dict(
                qid=i,
                fold=folds[i],
                type=q["question_type"],
                gold=" ".join(map(str, gold[i])),
                reject=int(mask[i]),
                p_null=round(float(probs[i]), 6),
                **{m: " ".join(map(str, x[i])) for m, x in pred.items()},
            )
        )
    write_csv("rankings.csv", compact)
    with sqlite3.connect(INDEX / "graph.sqlite") as db:
        records = db.execute("SELECT article,text FROM passage ORDER BY id").fetchall()
    packer = Packer(docs, [t for _, t in records], np.array([a for a, _ in records]))
    selected = np.load(CACHE / "selections.npy", mmap_mode="r")
    facts = [[e["fact"] for e in q["evidence_list"]] for q in qs]
    budgets = []

    def measure(m, k, depth, cut=None, gate=True):
        tokens, recall, fr, exact, any_fact, ndocs = [], [], [], [], [], []
        for i in control:
            order = pack_order(pred[m][i, :k], scores[m][i] if cut else None, cut)
            if gate and mask[i]:
                order = []
            text = (
                packer.pack(order, selected[i], depth) if depth else packer.full(order)
            )
            tokens.append(packer.tokens(text))
            ndocs.append(len(order))
            if facts[i]:
                hits = fact_hits(text, facts[i])
                fr.append(sum(hits) / len(hits))
                exact.append(all(hits))
                any_fact.append(any(hits))
                recall.append(len(set(order) & set(gold[i])) / len(gold[i]))
        budgets.append(
            dict(
                method=m,
                k=k,
                depth=depth or "full",
                cut=cut or 0,
                gate=int(gate),
                tokens=float(np.mean(tokens)),
                p95=float(np.percentile(tokens, 95)),
                docs=float(np.mean(ndocs)),
                recall=float(np.mean(recall)),
                fact_recall=float(np.mean(fr)),
                fact_hit=float(np.mean(any_fact)),
                fact_all=float(np.mean(exact)),
            )
        )

    for m in ["bm", "dense", "hybrid", "final", "rank", "feedback"]:
        for depth in [1, 2, 4, 8]:
            measure(m, 5, depth)
        if m in ["rank", "feedback"]:
            for k in (2, 3, 10):
                for depth in (1, 2, 4, 8):
                    measure(m, k, depth)
            for cut in (0.10, 0.30):
                for depth in (1, 2, 4, 8):
                    measure(m, 5, depth, cut)
            measure(m, 5, 4, gate=False)
        if m in ["bm", "dense", "rank", "feedback"]:
            measure(m, 5, None, gate=True)
    for r in budgets:
        for axis in ["fact_recall", "recall"]:
            r["pareto_" + axis] = int(
                not any(
                    other["tokens"] <= r["tokens"]
                    and other[axis] >= r[axis]
                    and (other["tokens"] < r["tokens"] or other[axis] > r[axis])
                    for other in budgets
                )
            )
    write_csv("pareto.csv", budgets)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        "Control and grouped cross-validation metrics saved.",
        len(budgets),
        "packing settings.",
    )


if __name__ == "__main__":
    evaluate()
