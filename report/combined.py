"""Build the live verification sheet and append the original retrieval study."""

import json
import re
from io import BytesIO
from pathlib import Path
from statistics import mean

from matplotlib import font_manager
from pypdf import PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

root = Path(__file__).resolve().parents[1]
rows = json.loads((root / "results/audit.json").read_text())
questions = json.loads((root / "data/MultiHopRAG.json").read_text())
sample = [r for r in rows if "generation" in r]
assert len(rows) == 512 and all(r["matches"] for r in rows)
assert len(sample) == 64
ink, sea, gray, mist = "#142C42", "#006C61", "#475F71", "#E3F3EB"
for name, weight in [("Body", "normal"), ("Bold", "bold")]:
    path = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight=weight)
    )
    pdfmetrics.registerFont(TTFont(name, path))
buf = BytesIO()
c = Canvas(buf, pagesize=A4)


def line(y, text, size=10, x=42, color=ink, bold=False, right=False):
    font = "Bold" if bold else "Body"
    width = pdfmetrics.stringWidth(text, font, size)
    assert width <= (x - 30 if right else 565 - x), text
    c.setFont(font, size)
    c.setFillColor(HexColor(color))
    (c.drawRightString if right else c.drawString)(x, y, text)


def rule(y):
    c.setStrokeColor(HexColor("#C4D5D8"))
    c.line(42, y, 553, y)


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def fmt(v):
    return f"{v:.1f}".replace(".", ",")


line(791, "MULTIHOPRAG     /     КОНТРОЛЬНЫЙ ПРОГОН", 10, color=sea, bold=True)
line(751, "GraphRAG и локальная генерация", 24, bold=True)
line(724, "На 512 вопросах порядок первых пяти статей и решения фильтра совпали", 11)
line(707, "с сохранёнными предсказаниями. Вопросы кодировались заново.", 11)
rule(686)
line(657, "Что даёт граф", 16, bold=True)
line(635, "Recall@5 до отказа  ·  452 вопроса с подтверждениями", 10, color=gray)
for i, (name, value) in enumerate(
    [
        ("Векторы BGE", 69.17),
        ("BM25", 75.04),
        ("Издание и дата¹", 88.83),
        ("GraphRAG", 88.79),
        ("С историей", 95.48),
    ]
):
    y = 605 - i * 24
    line(y, name)
    c.setFillColor(HexColor(sea if i >= 3 else "#83A1B8"))
    c.rect(168, y - 1, 3.16 * value, 10, fill=1, stroke=0)
    line(y, f"{value:.2f}%".replace(".", ","), 10, 551, bold=True, right=True)
line(
    479,
    "¹ Категории издания и даты добавлены к текстовым и векторным признакам CatBoost.",
    9,
    color=gray,
)
line(
    462,
    "При добавлении связей сущностей разница равна −0,04 п.п. (95% ДИ от −1,34 до +1,32).",
    9,
    color=gray,
)
line(
    445,
    "На этом сплите нет убедительного прироста при k = 5. При k = 10 полнота растёт с 95,87 до 96,64%.",
    9,
    color=gray,
)
rule(425)
line(395, "Сколько стоит короткий ответ", 16, bold=True)
line(
    373,
    "Qwen2.5-0.5B-Instruct Q4_K_M  ·  64 одинаковых вопроса  ·  5 статей по 4 фразы",
    10,
    color=gray,
)
cols = [42, 212, 287, 362, 441, 550]


def table(y, values, bold=False):
    for i, (x, v) in enumerate(zip(cols, values, strict=True)):
        line(y, v, 9.5, x, ink, bold, i > 0)


table(340, ["Метод", "Вызовы", "Вход", "Выход", "Сумма", "Совпадения"], True)
rule(329)
for j, (name, key) in enumerate(
    [("BGE", "dense_generation"), ("GraphRAG", "generation")]
):
    g = [r[key] for r in sample]
    counts = [
        fmt(mean(x[k] for x in g))
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
    ]
    hits = sum(
        norm("Insufficient information." if x["status"] == "skipped" else x["text"])
        == norm(questions[r["qid"]]["answer"])
        for x, r in zip(g, sample)
    )
    if j:
        c.setFillColor(HexColor(mist))
        c.rect(38, 276, 519, 25, fill=1, stroke=0)
    table(
        311 - j * 26,
        [name, str(sum(x["status"] != "skipped" for x in g)), *counts, f"{hits} / 64"],
        bool(j),
    )
line(
    253,
    "Средние взяты из usage модели с учётом нулей при отказе. Вход включает шаблон чата, вопрос",
    9,
)
line(
    238,
    "и контекст. Оба режима используют общий фильтр отказа и одинаковый отбор предложений.",
    9,
)
line(
    223,
    "Из каждого типа случайно взято около 1/8 вопросов (seed 31415). Лимит ответа — 32 токена.",
    9,
)
line(
    199,
    "Совпадение — равенство с эталоном после приведения к нижнему регистру и замены знаков",
    9,
)
line(
    184,
    "пунктуации пробелами. Отказ приведён к Insufficient information. Перефразировки могут терять балл.",
    9,
)
line(
    169,
    "Это проверка небольшой выборки. Модель может ошибиться даже при полной выдаче источников.",
    9,
)
rule(147)
line(122, "Как читать следующие шесть страниц", 12, bold=True, color=sea)
line(
    101,
    "Они описывают эксперимент с выключенной генерацией. Граница Парето построена по размеру",
    9,
)
line(
    86,
    "контекста в cl100k_base. Токены Qwen выше измерены отдельно и с этой осью не суммируются.",
    9,
)
line(
    49,
    "Данные прогона   /   results/audit.json                         Воспроизведение   /   python src/audit.py",
    9,
    color=gray,
)
c.save()
buf.seek(0)
writer = PdfWriter()
writer.append(buf)
writer.append(root / "GraphRAG.pdf")
writer.add_metadata({"/Title": "GraphRAG на MultiHopRAG. Поиск и генерация"})
writer.write(root / "GraphRAG-full.pdf")
