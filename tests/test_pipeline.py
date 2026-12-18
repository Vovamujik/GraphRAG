"""Regression checks against the shipped index and held-out predictions."""

import json
import sqlite3
from collections import Counter

import numpy as np
import pytest

from demo import make_app
from evaluate import doc_metrics, null_result
from experiment import INDEX, RESULTS, load_data, split
from packing import Packer
from retrieval import rank


@pytest.fixture(scope="module")
def dataset():
    qs, docs, gold = load_data()
    folds = json.loads((RESULTS / "folds.json").read_text())
    return qs, docs, gold, folds


def test_grouped_split_and_history(dataset):
    qs, docs, gold, folds = dataset
    assert len({d["url"] for d in docs}) == 609
    assert len({q["query"] for q in qs}) == 2556
    assert Counter(q["question_type"] for q in qs) == {
        "comparison_query": 856,
        "temporal_query": 583,
        "inference_query": 816,
        "null_query": 301,
    }
    assert set(folds) == set(range(5)) and split(qs, gold).tolist() == folds
    groups, expected = {}, {}
    for q, ids, fold in zip(qs, gold, folds, strict=True):
        assert bool(ids) == (q["question_type"] != "null_query")
        if ids:
            assert groups.setdefault(tuple(ids), fold) == fold
            if fold != 0:
                expected[q["query"]] = ids
    history = json.loads((INDEX / "training_history.json").read_text())
    assert len(history) == len(expected) and dict(history) == expected
    assert all(groups[tuple(ids)] != 0 for _, ids in history)


def test_graph_integrity(dataset):
    _, docs, _, _ = dataset
    meta = json.loads((INDEX / "graph_meta.json").read_text())
    with sqlite3.connect(
        (INDEX / "graph.sqlite").as_uri() + "?mode=ro", uri=True
    ) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        assert db.execute("SELECT id, url FROM article ORDER BY id").fetchall() == [
            (i, d["url"]) for i, d in enumerate(docs)
        ]
        assert (
            db.execute("SELECT COUNT(DISTINCT article) FROM passage").fetchone()[0]
            == 609
        )
        edges = dict(
            db.execute("SELECT relation, COUNT(*) FROM edges GROUP BY relation")
        )
        assert edges == {
            "published_by": 609,
            "published_on": 609,
            "contains": meta["passage"],
            "mentions": meta["mention"],
        }
        assert sum(edges.values()) == meta["edges"]
        assert (
            db.execute("SELECT COUNT(DISTINCT canonical) FROM entity").fetchone()[0]
            == meta["entity"]
        )


def test_retrieval_ignores_null_and_penalizes_false_rejections():
    gold = [[1, 5], [], [4, 9]]
    order = np.tile(np.arange(10), (3, 1))
    ids = np.arange(3)
    m, recalls = doc_metrics(order, gold, ids)
    assert recalls.tolist() == [0.5, 0.5]
    assert m["hit3"] == 0.5 and m["all5"] == 0 and m["all10"] == 1
    assert m["mrr5"] == pytest.approx((1 / 2 + 1 / 5) / 2)
    reject = np.array([True, True, False])
    assert doc_metrics(order, gold, ids, reject)[0]["recall5"] == 0.25
    null = null_result(gold, ids, reject)
    assert (null["tp"], null["fp"], null["fn"], null["tn"]) == (1, 1, 0, 1)
    assert null["f1"] == pytest.approx(2 / 3)


def test_equal_scores_share_ranks():
    assert rank(np.array([0.0, 0.7, 0.7, 0.2, 0.0])).tolist() == [4, 1, 1, 3, 4]
    assert rank(np.zeros(4)).tolist() == [1, 1, 1, 1]


@pytest.fixture(scope="module")
def client():
    app = make_app()
    app.testing = True
    return app.test_client()


@pytest.mark.parametrize("mode", ["final", "rank", "feedback"])
def test_live_matches_control_predictions(client, dataset, mode):
    qs, _, _, folds = dataset
    by_query = {q["query"]: i for i, q in enumerate(qs)}
    examples = client.get("/api/info").get_json()["examples"]
    assert {q["type"] for q in examples} == {q["question_type"] for q in qs}
    with np.load(RESULTS / "predictions.npz") as pred:
        for example in examples:
            i = by_query[example["query"]]
            assert folds[i] == 0 and example["type"] == qs[i]["question_type"]
            payload = {"query": example["query"], "mode": mode, "k": 10}
            response = client.post("/api/search", json=payload)
            assert response.status_code == 200
            result = response.get_json()
            assert result["mode"] == mode
            for key, method in [("results", mode), ("baseline", "bm")]:
                assert [r["id"] for r in result[key]] == pred[method][i].tolist(), (
                    i,
                    method,
                )
            assert (
                result["abstain"]
                == pred["null_mask"][i]
                == (example["type"] == "null_query")
            )
            assert result["null_score"] == pytest.approx(
                pred["null_probs"][i], abs=1e-5
            )
            assert result["tokens"] == Packer.tokens(result["context"])
            assert (result["tokens"] == 0) == result["abstain"]


def test_rejection_skips_generation(client, monkeypatch):
    import generation

    monkeypatch.setattr(
        generation, "model", lambda: pytest.fail("Unexpected model call")
    )
    examples = client.get("/api/info").get_json()["examples"]
    query = next(x["query"] for x in examples if x["type"] == "null_query")
    data = client.post(
        "/api/search", json={"query": query, "generate": True}
    ).get_json()
    assert data["abstain"] and data["generation"]["total_tokens"] == 0
    assert data["generation"]["status"] == "skipped"


def test_optional_generation(client, monkeypatch):
    import generation

    class Stub:
        def create_chat_completion(self, messages, **kwargs):
            assert data["context"] in messages[-1]["content"]
            assert query in messages[-1]["content"]
            return {
                "choices": [
                    {"message": {"content": "Answer [d1]"}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 81,
                    "completion_tokens": 5,
                    "total_tokens": 86,
                },
            }

    query = client.get("/api/info").get_json()["examples"][0]["query"]
    payload = {"query": query, "generate": True}
    monkeypatch.setattr(generation, "available", lambda: False)
    data = client.post("/api/search", json=payload).get_json()
    assert data["results"] and "generation_error" in data
    monkeypatch.setattr(generation, "available", lambda: True)
    monkeypatch.setattr(generation, "model", Stub)
    result = client.post("/api/search", json=payload).get_json()
    assert result["generation"]["total_tokens"] == 86
    assert result["results"] == data["results"]
    assert (
        client.post(
            "/api/search", json={"query": query, "generate": "false"}
        ).status_code
        == 400
    )
