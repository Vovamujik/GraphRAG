"""Corpus-only SQLite graph. Extract entities once, retaining every mention's provenance."""

from collections import Counter
import json
from pathlib import Path
import re
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "index"
DB = INDEX / "graph.sqlite"
TYPES = {
    "PERSON",
    "ORG",
    "GPE",
    "EVENT",
    "FAC",
    "LOC",
    "LAW",
    "PRODUCT",
    "WORK_OF_ART",
    "NORP",
}
SCHEMA = """
CREATE TABLE article(id INTEGER PRIMARY KEY, title TEXT, url TEXT UNIQUE, source TEXT REFERENCES publisher(name),
                     date TEXT REFERENCES day(iso), author TEXT, category TEXT);
CREATE TABLE publisher(name TEXT PRIMARY KEY);
CREATE TABLE day(iso TEXT PRIMARY KEY);
CREATE TABLE passage(id INTEGER PRIMARY KEY, article INTEGER REFERENCES article(id), text TEXT, start INTEGER);
CREATE TABLE entity(id INTEGER PRIMARY KEY, label TEXT, kind TEXT, canonical TEXT UNIQUE);
CREATE TABLE mention(passage INTEGER REFERENCES passage(id), entity INTEGER REFERENCES entity(id),
                     count INTEGER, PRIMARY KEY(passage,entity));
CREATE INDEX by_entity ON mention(entity);
CREATE INDEX by_article ON passage(article);
CREATE VIEW edges AS
 SELECT 'd'||id src, 'published_by' relation, 's:'||source dst FROM article
 UNION ALL SELECT 'd'||id,'published_on','t:'||date FROM article
 UNION ALL SELECT 'd'||article,'contains','p'||id FROM passage
 UNION ALL SELECT 'p'||passage,'mentions','e'||entity FROM mention;
"""


def canonical(s):
    s = re.sub(r"(?i)^the\s+|['’]s$", "", s.strip())
    return re.sub(r"[^\w]+", " ", s.casefold()).strip()


def sentences(body):
    # Keep offsets for faithful adjacent-sentence reconstruction, including punctuation.
    pattern = r"\n+|(?<=[.!?])\s+(?=[A-Z0-9“\"])"
    pos = 0
    for m in re.finditer(pattern, body):
        if body[pos : m.start()].strip():
            yield pos, body[pos : m.start()].strip()
        pos = m.end()
    if body[pos:].strip():
        yield pos, body[pos:].strip()


def build():
    import spacy

    nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "ner"])
    docs = json.loads((ROOT / "data/corpus.json").read_text())
    INDEX.mkdir(exist_ok=True)
    tmp = DB.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript(SCHEMA)
    passages = []
    for i, d in enumerate(docs):
        date = d["published_at"][:10]
        db.execute("INSERT OR IGNORE INTO publisher VALUES (?)", (d["source"],))
        db.execute("INSERT OR IGNORE INTO day VALUES (?)", (date,))
        db.execute(
            "INSERT INTO article VALUES (?,?,?,?,?,?,?)",
            (i, d["title"], d["url"], d["source"], date, d["author"], d["category"]),
        )
        for offset, text in sentences(d["body"]):
            passages.append((len(passages), i, text, offset))
    db.executemany("INSERT INTO passage VALUES (?,?,?,?)", passages)
    ids, names, labels, mentions = {}, [], [], []
    raw_count = word_count = 0
    for pid, sentence in enumerate(nlp.pipe((p[2] for p in passages), batch_size=160)):
        word_count += len(sentence)
        counts = Counter()
        for ent in sentence.ents:
            name = ent.text.strip()
            key = canonical(name)
            if (
                ent.label_ not in TYPES
                or len(key) < 2
                or len(key) > 65
                or key.isnumeric()
            ):
                continue
            if key not in ids:
                ids[key] = len(ids)
                names.append(Counter())
                labels.append(Counter())
            idx = ids[key]
            names[idx][name] += 1
            labels[idx][ent.label_] += 1
            counts[idx] += 1
            raw_count += 1
        mentions.extend((pid, e, n) for e, n in counts.items())
    db.executemany(
        "INSERT INTO entity VALUES (?,?,?,?)",
        (
            (i, names[i].most_common(1)[0][0], labels[i].most_common(1)[0][0], key)
            for key, i in ids.items()
        ),
    )
    db.executemany("INSERT INTO mention VALUES (?,?,?)", mentions)
    stats = {
        name: db.execute("SELECT COUNT(*) FROM " + name).fetchone()[0]
        for name in [
            "article",
            "publisher",
            "day",
            "passage",
            "entity",
            "mention",
            "edges",
        ]
    }
    stats.update(raw_mentions=raw_count, spacy_tokens=word_count, llm_tokens=0)
    assert not db.execute("PRAGMA foreign_key_check").fetchall()
    db.commit()
    db.close()
    tmp.replace(DB)
    (INDEX / "graph_meta.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    build()
