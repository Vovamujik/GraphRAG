"""Small discriminative models. Raw text, user-provided type and article IDs are not rank features."""

import json
import numpy as np
from catboost import CatBoostClassifier
from history import feedback_features
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiment import TOP, CACHE, RESULTS, INDEX, load_data

METHODS = ["bm", "dense", "lex", "hybrid", "metadata", "final", "tuned"]
MODEL_OPTS = dict(
    iterations=200,
    depth=6,
    learning_rate=0.13,
    l2_leaf_reg=2,
    random_seed=42,
    thread_count=5,
    allow_writing_files=False,
    verbose=False,
)


def gate_train(data, labels, train, val):
    scale = StandardScaler().fit(data[train])
    model = LogisticRegression(C=1.5, max_iter=500).fit(
        scale.transform(data[train]), labels[train]
    )
    probabilities = model.predict_proba(scale.transform(data))[:, 1]
    # Choose the null threshold by F1 on validation, independently of control.
    thresholds = np.arange(0.05, 0.96, 0.01)
    threshold = max(
        thresholds, key=lambda t: f1_score(labels[val], probabilities[val] >= t)
    )
    spec = dict(
        mean=scale.mean_.tolist(),
        std=scale.scale_.tolist(),
        coef=model.coef_[0].tolist(),
        bias=float(model.intercept_[0]),
        threshold=float(threshold),
    )
    return spec, probabilities


def null_score(spec, features):
    z = ((features - spec["mean"]) / spec["std"]) @ spec["coef"] + spec["bias"]
    return float(1 / (1 + np.exp(-z)))


def candidates(x, columns, key="final"):
    return np.argsort(-x[..., columns.index(key)], axis=-1, kind="stable")[..., :TOP]


def report(pred, gold, ids):
    ids = [i for i in ids if gold[i]]
    hits = np.array([[j in gold[i] for j in pred[i, :10]] for i in ids])
    sizes = np.array([len(gold[i]) for i in ids])
    return dict(
        r5=round(float((hits[:, :5].sum(1) / sizes).mean()), 4),
        r10=round(float((hits.sum(1) / sizes).mean()), 4),
        all5=round(float((hits[:, :5].sum(1) == sizes).mean()), 4),
        mrr=round(float((hits / np.arange(1, 11)).max(axis=1).mean()), 4),
    )


def train(phase="dev"):
    qs, docs, gold = load_data()
    folds = np.array(json.loads((RESULTS / "folds.json").read_text()))
    x = np.load(CACHE / "features.npy", mmap_mode="r")
    sparse = np.load(CACHE / "sparse.npy", mmap_mode="r")
    qx = np.load(CACHE / "gate.npy")
    columns = json.loads((CACHE / "columns.json").read_text())
    labels = np.zeros(x.shape[:2], dtype=bool)
    for i, ids in enumerate(gold):
        labels[i, ids] = True
    isnull = ~labels.any(axis=1)
    orders = {
        name: (-x[:, :, columns.index(name)]).argsort(axis=1, kind="stable")[:, :10]
        for name in METHODS
    }
    orders["sparse_graph"] = (-sparse[:, :, columns.index("final")]).argsort(
        axis=1, kind="stable"
    )[:, :10]
    scored = {}
    for name in ["rank", "flat_rank", "meta_rank", "feedback", "sparse_rank"]:
        scored[name] = np.zeros((len(qs), 10))
        orders[name] = np.zeros_like(orders["bm"])
    null_probs = np.zeros(len(x))
    null_mask = np.zeros(len(x), dtype=bool)
    for k in [1] if phase == "dev" else range(5):
        test = np.flatnonzero(folds == k)
        # Lock fold 0 until choices have been made on fold 1.
        pool = (folds != k) & ((folds != 0) if phase == "dev" else True)
        valid = folds == (k + 1) % 5
        spec, probs = gate_train(qx, isnull, pool & ~valid, valid)
        null_probs[test] = probs[test]
        null_mask[test] = probs[test] >= spec["threshold"]
        print(
            "fold",
            k,
            "threshold",
            round(spec["threshold"], 2),
            "F1",
            round(f1_score(isnull[test], null_mask[test]), 4),
            flush=True,
        )
        for label, criteria in [
            ("flat_rank", "hybrid"),
            ("meta_rank", "metadata"),
            ("sparse_rank", "final"),
            ("rank", "metadata"),
            ("feedback", "metadata"),
        ]:
            # The flat control excludes all typed edges, source/date features and walk-dependent residual.
            flat = {
                "bm",
                "body",
                "title",
                "best",
                "big",
                "coverage",
                "dense",
                "dnorm",
                "lex",
                "hybrid",
                "nwords",
                "sentence",
                "combo",
            }
            cols = [
                i
                for i, c in enumerate(columns)
                if label in {"rank", "feedback", "sparse_rank"}
                or c.split("_")[0] in flat
                or (
                    label == "meta_rank"
                    and c
                    in {
                        "date",
                        "source",
                        "mentions",
                        "publishers",
                        "days",
                        "metadata",
                        "local",
                    }
                )
            ]
            cols = [i for i in cols if columns[i] != "tuned"]
            base = sparse if label == "sparse_rank" else x
            cand = candidates(base, columns, criteria)
            row = np.arange(len(x))[:, None]
            features = base[row, cand][:, :, cols]
            if label == "feedback":
                extra = feedback_features(qs, gold, folds, pool, len(docs))
                features = np.concatenate([features, extra[row, cand]], axis=-1)
            dim = features.shape[-1]
            y = labels[row, cand]
            train_ids = pool & ~isnull
            clf = CatBoostClassifier(**MODEL_OPTS)
            clf.fit(features[train_ids].reshape(-1, dim), y[train_ids].ravel())
            pred = clf.predict_proba(features[test].reshape(-1, dim))[:, 1].reshape(
                len(test), TOP
            )
            orders[label][test] = np.take_along_axis(
                cand[test], np.argsort(-pred, axis=1)[:, :10], axis=1
            )
            scored[label][test] = np.sort(pred, axis=1)[:, ::-1][:, :10]
            if k == 0 and label == "sparse_rank":
                clf.save_model(str(INDEX / "sparse_rank.cbm"))
            if k == 0 and label == "feedback":
                clf.save_model(str(INDEX / "feedback.cbm"))
                logs = [(qs[i]["query"], gold[i]) for i in np.flatnonzero(train_ids)]
                (INDEX / "training_history.json").write_text(json.dumps(logs))
            if k == 0 and label == "rank":
                clf.save_model(str(INDEX / "rank.cbm"))
                (INDEX / "model.json").write_text(
                    json.dumps(
                        dict(gate=spec, columns=[columns[i] for i in cols], fold=k),
                        indent=2,
                    )
                )
                (RESULTS / "importance.json").write_text(
                    json.dumps(
                        dict(
                            sorted(
                                zip(
                                    [columns[i] for i in cols], clf.feature_importances_
                                ),
                                key=lambda item: -item[1],
                            )
                        ),
                        indent=2,
                    )
                )
        if k in [0, 1]:
            for key, order in orders.items():
                print(key, report(order, gold, test), flush=True)
    if phase == "final":
        np.savez(RESULTS / "scores.npz", **scored)
        np.savez(
            RESULTS / "predictions.npz",
            **orders,
            null_probs=null_probs,
            null_mask=null_mask,
        )
        for key, order in orders.items():
            print("OOF", key, report(order, gold, range(len(qs))))
    else:
        np.savez(
            CACHE / "dev.npz", **orders, null_probs=null_probs, null_mask=null_mask
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    train("final" if parser.parse_args().final else "dev")
