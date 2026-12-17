"""One BGE embedding per passage.id. Standalone CUDA runner and offline CPU fallback."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
SHA256 = {
    "config.json": "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750",
    "model.safetensors": "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}
MAX_LEN = 256


def cuda_files(folder):
    from urllib.request import urlretrieve

    folder.mkdir(parents=True, exist_ok=True)
    for name, sha in SHA256.items():
        dest = folder / name
        if not dest.exists():
            file = folder / (name + ".part")
            urlretrieve(
                f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", file
            )
            if hashlib.sha256(file.read_bytes()).hexdigest() != sha:
                raise ValueError(f"SHA256 mismatch for {file}")
            file.replace(dest)
        elif hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
            raise ValueError(f"SHA256 mismatch for {dest}")
    return Tokenizer.from_file(str(folder / "tokenizer.json"))


def cuda_encode(rows, folder, batch, meta):
    import torch
    import transformers
    from transformers import AutoModel

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Use --device cpu with the local ONNX model."
        )
    model = AutoModel.from_pretrained(
        str(folder), local_files_only=True, use_safetensors=True
    )
    model = model.to(device="cuda", dtype=torch.float16).eval()
    meta.update(
        device=torch.cuda.get_device_name(),
        precision="float16",
        torch=torch.__version__,
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        batch_size=batch,
        sha256=SHA256,
    )
    order = sorted(range(len(rows)), key=lambda idx: len(rows[idx]))
    output = np.empty((len(rows), 384), dtype=np.float32)
    torch.cuda.synchronize()
    start = perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(rows), batch):
            ids = order[offset : offset + batch]
            matrix = np.zeros((len(ids), len(rows[ids[-1]])), dtype=np.int64)
            for i, idx in enumerate(ids):
                matrix[i, : len(rows[idx])] = rows[idx]
            data = torch.from_numpy(matrix).to("cuda")
            hidden = model(input_ids=data, attention_mask=data.ne(0)).last_hidden_state
            output[ids] = (
                torch.nn.functional.normalize(hidden[:, 0].float(), dim=-1)
                .cpu()
                .numpy()
            )
            if offset % (batch * 40) == 0:
                print(offset + len(ids), "/", len(rows), flush=True)
    meta.update(
        seconds=perf_counter() - start,
        peak_memory_bytes=torch.cuda.max_memory_allocated(),
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--index", type=Path, default=ROOT / "index")
    parser.add_argument("--weights", type=Path, default=ROOT / "index/bge_pt")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    db_path = args.index / "graph.sqlite"
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        data = db.execute("SELECT id, text FROM passage ORDER BY id").fetchall()
    if not data or any(i != pair[0] for i, pair in enumerate(data)):
        raise ValueError("passage.id must be contiguous and zero-based")

    if args.device == "cuda":
        tok = cuda_files(args.weights)
    else:
        from dense import Encoder, fetch_model
        import onnxruntime

        fetch_model()
        encoder = Encoder(threads=6)
        tok = encoder.tok
    cls, sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    rows, truncated = [], 0
    for _, text in data:
        tokens = tok.encode(text, add_special_tokens=False).ids
        truncated += len(tokens) > MAX_LEN - 2
        rows.append([cls, *tokens[: MAX_LEN - 2], sep])
    meta = dict(
        model=MODEL,
        revision=REVISION,
        passages=len(rows),
        dimensions=384,
        max_length=MAX_LEN,
        truncated=truncated,
        doc_tokens=sum(map(len, rows)),
        tokenizer="BGE WordPiece, non-pad incl. special tokens",
        llm_tokens=0,
        pooling="CLS, L2",
        backend=args.device,
        graph_sha256=hashlib.sha256(db_path.read_bytes()).hexdigest(),
    )
    if args.device == "cuda":
        vecs = cuda_encode(rows, args.weights, args.batch, meta)
    else:
        start = perf_counter()
        vecs = encoder._vectors(rows, progress=True)
        meta.update(
            device="CPU",
            precision="float32",
            onnxruntime=onnxruntime.__version__,
            seconds=perf_counter() - start,
            batch_size=24,
        )
    if not np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5):
        raise ValueError("Invalid embeddings")
    meta["passages_per_second"] = len(rows) / meta["seconds"]
    meta["tokens_per_second"] = meta["doc_tokens"] / meta["seconds"]
    np.save(args.index / "dense_sentences.npy", vecs)
    report = json.dumps(meta, indent=2)
    (args.index / "sent_meta.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
