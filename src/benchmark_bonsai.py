"""Paired generation benchmark on the exact questions of the local audit."""

import hashlib
import json
import sys
import time

from credentials import ask_key
from demo import Search
from experiment import RESULTS, ROOT
from gateway import MODEL, Gateway, GatewayError
from generation import OUTPUT, answer

TARGET = RESULTS / "bonsai.json"
CACHE = ROOT / ".cache/bonsai-progress.json"
METHODS = (("rank", "ids", "generation"), ("dense", "dense_ids", "dense_generation"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def prepare():
    questions = json.loads((ROOT / "data/MultiHopRAG.json").read_text())
    sample = [
        r for r in json.loads((RESULTS / "audit.json").read_text()) if "generation" in r
    ]
    if len(sample) != 64 or len({r["qid"] for r in sample}) != 64:
        raise ValueError("Нужна исходная выборка из 64 вопросов")
    engine = Search()
    jobs = []
    for r in sample:
        i = r["qid"]
        for mode, ids, key in METHODS:
            result = engine.query(questions[i]["query"], mode=mode)
            if [d["id"] for d in result["results"]] != r[ids] or result["abstain"] != r[
                "reject"
            ]:
                raise ValueError(f"Изменилась выдача {mode} для вопроса {i}")
            jobs.append(
                (i, key, {k: result[k] for k in ("query", "context", "abstain")})
            )
    return jobs


def load_state(jobs, cache, target):
    fingerprint = hashlib.sha256(
        json.dumps([MODEL, OUTPUT, jobs]).encode()
        + (ROOT / "src/generation.py").read_bytes()
    ).hexdigest()
    state = {"model": MODEL, "fingerprint": fingerprint, "answers": {}}
    for path in (target, cache):
        if path.exists():
            state = json.loads(path.read_text())
            if state["fingerprint"] != fingerprint:
                raise ValueError(
                    f"Другой набор входов. Сохраните {path} под другим именем."
                )
            break
    return state


def run(jobs, gateway, cache=CACHE, target=TARGET):
    state = load_state(jobs, cache, target)
    next_call = 0
    for n, (i, key, result) in enumerate(jobs, 1):
        row = state["answers"].setdefault(str(i), {})
        if key in row:
            continue
        if not result["abstain"]:
            if gateway is None:
                raise GatewayError("Для новых запросов нужен ключ.")
            time.sleep(max(0, next_call - time.monotonic()))
            next_call = time.monotonic() + 3.2
        row[key] = answer(result, gateway)
        save(cache, state)
        print(
            f"{n}/{len(jobs)} · {i} · {key} · {row[key]['total_tokens']} ток.",
            flush=True,
        )
    save(target, state)


if __name__ == "__main__":
    if not sys.stdin.isatty():
        sys.exit("Нужен терминал со скрытым вводом.")
    print("Проверяю совпадение выдачи для обоих методов…", flush=True)
    tasks = prepare()
    status = CACHE.with_name("bonsai-status.txt")
    status.parent.mkdir(exist_ok=True)
    state = load_state(tasks, CACHE, TARGET)
    remaining = sum(
        not result["abstain"] and name not in state["answers"].get(str(i), {})
        for i, name, result in tasks
    )
    print("Осталось вызовов шлюза:", remaining, flush=True)
    gateway = None
    if remaining:
        status.write_text("Ожидание ввода")
        key = ask_key(f"Замер · до {remaining} вызовов по вопросам MultiHopRAG")
        if not key:
            status.write_text("Ввод отменён")
            sys.exit("Ключ не введён.")
        gateway = Gateway(key)
        del key
    try:
        status.write_text("Замер начат")
        run(tasks, gateway)
        status.write_text("Готово")
    except GatewayError as exc:
        status.write_text(str(exc))
        sys.exit(f"{exc} Повторите запуск для продолжения.")
