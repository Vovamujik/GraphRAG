"""Generate article and query embeddings locally with BGE-small-en-v1.5."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "index"
MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
SHA256 = {
    "onnx/model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}
INSTRUCTION = "Represent this sentence for searching relevant passages: "
WINDOW, OVERLAP = 160, 32
MONTHS = "_ January February March April May June July August September October November December".split()


def fetch_model():
    """Only download if missing. The normal search path never accesses the network."""
    from urllib.request import urlretrieve

    (INDEX / "bge").mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        dest = INDEX / "bge" / Path(name).name
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            urlretrieve(
                f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", tmp
            )
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                raise ValueError(f"SHA256 mismatch for {tmp}")
            tmp.replace(dest)
        elif hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch for {dest}")


class Encoder:
    def __init__(self, threads=4):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.tok = Tokenizer.from_file(str(INDEX / "bge/tokenizer.json"))
        self.session = ort.InferenceSession(
            str(INDEX / "bge/model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.cls = self.tok.token_to_id("[CLS]")
        self.sep = self.tok.token_to_id("[SEP]")

    def query_ids(self, queries):
        return [
            [
                self.cls,
                *self.tok.encode(INSTRUCTION + q, add_special_tokens=False).ids[:510],
                self.sep,
            ]
            for q in queries
        ]

    def encode(self, queries: list[str]) -> np.ndarray:
        """Return float32 unit vectors, one row per query in input order."""
        return self._vectors(self.query_ids(queries))

    def chunks(self, article):
        date = datetime.fromisoformat(article["published_at"]).astimezone(timezone.utc)
        date_text = f"{MONTHS[date.month]} {date.day}, {date.year}"
        prefix = f"{article['source']}. {date_text}. {article['title']}. "
        header = self.tok.encode(prefix, add_special_tokens=False).ids[: 510 - WINDOW]
        body = self.tok.encode(article["body"], add_special_tokens=False).ids
        for start in range(0, max(1, len(body)), WINDOW - OVERLAP):
            yield [self.cls, *header, *body[start : start + WINDOW], self.sep]
            if start + WINDOW >= len(body):
                break

    def _vectors(self, rows, batch_size=24, progress=False):
        result = np.empty((len(rows), 384), dtype=np.float32)
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        t0 = time.perf_counter()
        for start in range(0, len(rows), batch_size):
            ids = order[start : start + batch_size]
            data = np.zeros((len(ids), len(rows[ids[-1]])), dtype=np.int64)
            for i, row in enumerate(ids):
                data[i, : len(rows[row])] = rows[row]
            inputs = dict(
                input_ids=data,
                attention_mask=(data != 0).astype(np.int64),
                token_type_ids=np.zeros_like(data),
            )
            cls = self.session.run(["last_hidden_state"], inputs)[0][:, 0, :]
            result[ids] = cls / np.linalg.norm(cls, axis=1, keepdims=True)
            if progress and start % (batch_size * 40) == 0:
                print(
                    f"{start + len(ids)} / {len(rows)}, {time.perf_counter() - t0:.1f} s",
                    flush=True,
                )
        return result


def build():
    fetch_model()
    encoder = Encoder(threads=6)
    articles = json.loads((ROOT / "data/corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((ROOT / "data/MultiHopRAG.json").read_text(encoding="utf-8"))
    articles_idx, chunks = [], []
    for idx, doc in enumerate(articles):
        for chunk in encoder.chunks(doc):
            articles_idx.append(idx)
            chunks.append(chunk)
    # This cache is only for batch evaluation. Labels and evidence never enter the encoder.
    query_ids = encoder.query_ids([q["query"] for q in queries])
    q_counts = list(map(len, query_ids))
    meta = dict(
        model=MODEL,
        revision=REVISION,
        sha256=SHA256,
        instruction=INSTRUCTION,
        chunks=len(chunks),
        window=WINDOW,
        overlap=OVERLAP,
        documents=len(articles),
        queries=len(query_ids),
        doc_tokens=sum(map(len, chunks)),
        query_tokens=sum(q_counts),
        mean_query_tokens=sum(q_counts) / len(q_counts),
        query_token_counts=q_counts,
        tokenizer="BGE WordPiece, non-pad incl. special tokens",
        dimensions=384,
    )
    print({k: v for k, v in meta.items() if k != "query_token_counts"}, flush=True)
    np.save(INDEX / "dense_ids.npy", np.asarray(articles_idx, dtype=np.int32))
    np.save(INDEX / "dense_docs.npy", encoder._vectors(chunks, progress=True))
    np.save(INDEX / "dense_queries.npy", encoder._vectors(query_ids, progress=True))
    (INDEX / "dense_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    build()
