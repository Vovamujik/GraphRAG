"""Local demo. No query cache, gold labels, answers or type used by the search endpoint."""

import argparse
import json
import sys
import time

import numpy as np
from catboost import CatBoostClassifier
from flask import Flask, jsonify, request

import generation
from credentials import ask_key
from dense import Encoder
from experiment import TOP
from gateway import MODEL, Gateway, GatewayError
from history import Feedback
from learning import null_score
from packing import Packer
from retrieval import INDEX, ROOT, Retriever, canonical


class Search:
    def __init__(self):
        self.engine = Retriever()
        self.encoder = Encoder()
        self.packer = Packer(self.engine.docs, self.engine.texts, self.engine.pids)
        self.spec = json.loads((INDEX / "model.json").read_text())
        self.models = {}
        for mode in ["rank", "feedback"]:
            model = CatBoostClassifier()
            model.load_model(str(INDEX / (mode + ".cbm")))
            self.models[mode] = model
        history = json.loads((INDEX / "training_history.json").read_text())
        past, ids = zip(*history)
        self.history = Feedback(past, ids, self.engine.n)

    def subgraph(self, order, query):
        """Project the two-hop contains → mentions paths for a compact drawing."""
        g = self.engine
        shared = g.de[order].getnnz(axis=0)
        clean = " " + canonical(query) + " "
        nodes, edges, tags = {}, [], {}
        for a in map(int, order):
            did = f"d{a}"
            nodes[did] = {"id": did, "label": g.docs[a]["title"], "type": "article"}

            def link(key, label, kind, rel, did=did):
                nodes[key] = {"id": key, "label": str(label), "type": kind}
                edges.append({"source": did, "target": key, "label": rel})

            link("s:" + g.source[a], g.source[a], "source", "published_by")
            link("t:" + g.date[a], g.date[a], "date", "published_on")
            row = g.de[a]

            def weight(e, count):
                match = (" " + g.entities[e][1] + " ") in clean
                return (
                    count
                    * (1 + 2 * match + min(4, shared[e] - 1))
                    * np.log(610 / (g.edf[e] + 0.5))
                )

            top = sorted(zip(row.indices, row.data), key=lambda x: -weight(*x))[:2]
            tags[a] = [g.entities[e][0] for e, _ in top]
            for e, _ in top:
                link(f"e{e}", g.entities[e][0], "entity", "contains → mentions")
        return {"nodes": list(nodes.values()), "edges": edges}, tags

    def query(self, query, k=5, mode="rank"):
        start = time.perf_counter()
        vec = self.encoder.encode([query])[0]
        sig, gate, passages = self.engine.features(query, vec)
        spec = self.spec["gate"]
        prob = null_score(spec, gate)
        reject = prob >= spec["threshold"]
        if mode in ("final", "dense"):
            scores = sig[mode]
        else:
            cand = np.argsort(-sig["metadata"], kind="stable")[:TOP]
            features = np.column_stack([sig[c] for c in self.spec["columns"]]).astype(
                "f"
            )
            if mode == "feedback":
                features = np.column_stack([features, self.history.predict([query])[0]])
            scores = np.full(self.engine.n, -1.0)
            scores[cand] = self.models[mode].predict_proba(
                features[cand], thread_count=2
            )[:, 1]
        order = np.argsort(-scores, kind="stable")[:k]
        base = np.argsort(-sig["bm"], kind="stable")[:k]
        sel = self.engine.selections(passages)
        text = "" if reject else self.packer.pack(order, sel, depth=4)
        graph, tags = self.subgraph(order, query)

        def row(a, score):
            d = self.engine.docs[a]
            return {
                "id": int(a),
                "title": d["title"],
                "url": d["url"],
                "source": d["source"],
                "date": d["published_at"][:10],
                "score": float(score[a]),
                "snippet": self.engine.texts[sel[a, 0]],
                "entities": tags.get(a, []),
            }

        return {
            "query": query,
            "mode": mode,
            "abstain": reject,
            "null_score": prob,
            "threshold": spec["threshold"],
            "context": text,
            "tokens": self.packer.tokens(text),
            "results": [row(a, scores) for a in order],
            "baseline": [row(a, sig["bm"]) for a in base],
            "graph": graph,
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
        }


def make_app(gateway=None):
    app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="/web")
    app.config["MAX_CONTENT_LENGTH"] = 16384
    search = Search()

    @app.get("/")
    def page():
        return app.send_static_file("index.html")

    @app.get("/api/info")
    def info():
        g = json.loads((INDEX / "graph_meta.json").read_text())
        return jsonify(
            generation=generation.available(),
            gateway=MODEL if gateway else None,
            stats={
                "articles": g["article"],
                "entities": g["entity"],
                "passages": g["passage"],
                "edges": g["edges"],
            },
            examples=json.loads((ROOT / "web/examples.json").read_text()),
        )

    @app.post("/api/search")
    def run():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("query"), str):
            return jsonify(error="Передайте текст вопроса."), 400
        q = body["query"].strip()
        k = body.get("k", 5)
        mode = body.get("mode", "rank")
        if (
            not q
            or len(q) > 1500
            or type(k) is not int
            or k not in (3, 5, 10)
            or mode not in ("rank", "feedback", "final")
        ):
            return jsonify(
                error="Проверьте режим, число статей и длину вопроса (до 1500 символов)."
            ), 400
        generate = body.get("generate", False)
        if type(generate) is not bool:
            return jsonify(error="generate должен быть логическим значением."), 400
        provider = body.get("provider", "local")
        if provider not in ("local", "gateway"):
            return jsonify(error="Неизвестный режим генерации."), 400
        if generate and provider == "gateway" and gateway is None:
            return jsonify(error="Запустите start_bonsai.command."), 400
        result = search.query(q, k, mode)
        if generate:
            try:
                if (
                    provider == "local"
                    and not result["abstain"]
                    and not generation.available()
                ):
                    raise RuntimeError("Missing local weights or llama-cpp-python")
                result["generation"] = generation.answer(
                    result, gateway if provider == "gateway" else None
                )
            except GatewayError as exc:
                result["generation_error"] = str(exc)
            except (ImportError, RuntimeError, OSError, ValueError):
                app.logger.exception("Local generation unavailable")
                result["generation_error"] = (
                    "Ответ недоступен. Проверьте установку Qwen или уменьшите топ."
                )
        return jsonify(result)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--gateway", action="store_true")
    args = parser.parse_args()
    gateway = None
    if args.gateway:
        if not sys.stdin.isatty():
            parser.error("Для скрытого ввода ключа запустите команду в терминале.")
        key = ask_key("Запуск демо · запросы по кнопке")
        if not key:
            parser.error("Пустой ключ.")
        gateway = Gateway(key)
        del key
    make_app(gateway).run(host="127.0.0.1", port=args.port, threaded=False)
