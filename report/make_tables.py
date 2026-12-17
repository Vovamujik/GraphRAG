"""Generate native TeX tables and TikZ coordinates from measured CSV, no plotting dependency."""

import csv
import math
from pathlib import Path

HERE = Path(__file__).parent.resolve()
DATA = HERE.parent / "results"


def read(name):
    with (DATA / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{100 * float(x):.2f}".replace(".", ",")


def num(x):
    return f"{float(x):,.0f}".replace(",", r"\,")


def save(file, lines):
    (HERE / file).write_text("\n".join(lines) + "\n", encoding="utf8")


def row(items, highlight=False):
    if highlight:
        items = [r"\textcolor{Sea}{\textbf{" + s + "}}" for s in items]
    return " & ".join(items) + r" \\"


metrics = {(r["split"], r["type"], r["method"]): r for r in read("metrics.csv")}
names = {
    "dense": "BGE, векторы",
    "bm": "BM25",
    "hybrid": "Лексика + BGE",
    "metadata": "Гибрид + издание и дата",
    "final": "Граф с фикс. весами",
    "sparse_graph": "Граф без BGE",
    "flat_rank": "Без явных связей",
    "meta_rank": "Только издание и дата¹",
    "sparse_rank": "Граф без BGE",
    "rank": "GraphRAG",
    "feedback": "GraphRAG + история",
}
lines = []
for key in ["dense", "bm", "hybrid", "metadata", "final", "rank", "feedback"]:
    r = metrics["control", "all", key]
    if key == "rank":
        lines.append(r"\midrule")
    lines.append(
        row(
            [names[key]]
            + [pct(r[s]) for s in ("recall5", "recall10", "all5", "hit5", "mrr10")],
            key == "rank",
        )
    )
save("main_rows.tex", lines)
lines = []
for t, name in [
    ("comparison", "Сравнение"),
    ("temporal", "Хронология"),
    ("inference", "Вывод"),
]:
    lines.append(
        row(
            [name, metrics["control", t, "rank"]["n"]]
            + [
                pct(metrics["control", t, m]["recall5"])
                for m in ["bm", "meta_rank", "rank", "feedback"]
            ],
            t == "inference",
        )
    )
save("type_rows.tex", lines)
lines = []
for key in ["dense", "bm", "flat_rank", "meta_rank", "sparse_rank", "rank", "feedback"]:
    r = metrics["control", "all", key]
    other = metrics["oof", "all", key]
    lines.append(
        row(
            [names[key]]
            + [pct(r[s]) for s in ("recall5", "recall10", "all5")]
            + [pct(other[s]) for s in ("recall5", "recall10")],
            key == "rank",
        )
    )
save("compare_rows.tex", lines)
settings = read("pareto.csv")
lines = []
for m, depth, cut, name in [
    ("dense", "4", "0", "BGE"),
    ("bm", "4", "0", "BM25"),
    ("rank", "4", "0", "GraphRAG"),
    ("feedback", "4", "0.1", "С историей, порог 0,10"),
    ("feedback", "4", "0", "С историей"),
    ("feedback", "8", "0", "С историей"),
    ("feedback", "full", "0", "С историей"),
]:
    r = next(
        r
        for r in settings
        if (r["method"], r["depth"], r["cut"], r["k"], r["gate"])
        == (m, depth, cut, "5", "1")
    )
    lines.append(
        row(
            [name, depth if depth != "full" else "вся", num(r["tokens"])]
            + [pct(r[key]) for key in ["recall", "fact_recall", "fact_hit"]],
            name == "GraphRAG",
        )
    )
save("budget_rows.tex", lines)
# Two different frontiers. Logarithmic x, linear y. All settings are observations.
for axis, y0, step in [("fact_recall", 20, 20), ("recall", 60, 10)]:
    w = 15.1
    h = 4.75 if axis == "fact_recall" else 3.55

    def coord(x, y):
        return f"({w * math.log(x / 75) / math.log(14000 / 75):.4f},{h * (y - y0) / (100 - y0):.4f})"

    def pt(r):
        return coord(float(r["tokens"]), 100 * float(r[axis]))

    lines = [
        r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\fontsize{9}{10}\selectfont]"
    ]
    for v in range(y0, 101, step):
        pos = coord(75, v)
        lines.append(
            rf"\draw[Grid] {pos} -- {coord(14000, v)}; \node[left,text=Muted] at {pos} {{{v}}};"
        )
    for x in [100, 200, 500, 1000, 2000, 5000, 10000]:
        p = coord(x, y0)
        lines.append(
            rf"\draw[Grid] {p} -- ++(0,-.08); \node[below,text=Muted] at {p} {{{num(x)}}};"
        )
    frontier = sorted(
        [r for r in settings if int(r["pareto_" + axis])],
        key=lambda r: float(r["tokens"]),
    )
    for r in settings:
        if r in frontier:
            continue
        color = {
            "feedback": "Blue",
            "rank": "Ink",
            "bm": "Amber",
            "dense": "Amber",
        }.get(r["method"], "Stone")
        lines.append(rf"\fill[{color},opacity=.68] {pt(r)} circle (1.7pt);")
    lines.append(
        r"\draw[Sea,line width=1.1pt] " + " -- ".join(pt(r) for r in frontier) + ";"
    )
    for r in frontier:
        lines.append(
            rf"\draw[Sea,fill=white,line width=1.25pt] {pt(r)} circle (2.35pt);"
        )
    labels = (
        [
            (249, "249 / 48,3", -0.45, 0.79),
            (843, "843 / 67,9", -0.32, 0.78),
            (10556, "10 556 / 94,5", -2.15, -0.08),
        ]
        if axis == "fact_recall"
        else [(144, "144 / 91,6", 1.3, -0.74), (421, "421 / 97,1", 1.9, -0.22)]
    )
    for x, title, dx, dy in labels:
        a = min(frontier, key=lambda r: abs(x - float(r["tokens"])))
        lines.append(
            rf"\draw[Sea!65] {pt(a)} -- ++({dx},{dy}) node[fill=white,text=Sea,inner sep=1.5pt,font=\sffamily\bfseries\small] {{{title}}};"
        )
    lines.append(r"\end{tikzpicture}")
    save(axis + ".tex", lines)
