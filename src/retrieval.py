"""Corpus-only retrieval. No evaluation file, answer, type or evidence is read here."""

from collections import Counter
from datetime import datetime
from functools import lru_cache
import json
import re
import sqlite3

import numpy as np
from scipy import sparse
import Stemmer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

from build_graph import DB, ROOT, INDEX, canonical

STEM = Stemmer.Stemmer("english")
STOP = ENGLISH_STOP_WORDS | set(
    """
report reports reporting reported article articles according published publication
information mentions mention suggests suggest describes individual claim claims
news source sources regarding discussed discusses discussion person stated indicates
involving following recent recently different presented single does did said considers
""".split()
)
WORD = re.compile(r"[a-z0-9]+")
MONTH = "January February March April May June July August September October November December".split()
DATE = re.compile(
    r"\b("
    + "|".join(m for m in MONTH)
    + r")\s+(\d{1,2})(?:th|st|rd|nd)?(?:,?\s+(20\d\d))?\b",
    re.I,
)


@lru_cache(maxsize=100000)
def stem(word):
    return STEM.stemWord(word)


def words(s):
    return [
        stem(w)
        for w in WORD.findall(s.lower().replace(",", ""))
        if len(w) > 1 and w not in STOP
    ]


def phrases(s):
    seq = words(s)
    return [a + " " + b for a, b in zip(seq, seq[1:])]


def sat(matrix, b=0.65, k=1.3):
    """BM25 TF saturation and length normalization, returned transposed for fast slicing."""
    x = matrix.tocsr().astype("f")
    lengths = x.sum(axis=1).A1
    adjust = k * (1 - b + b * lengths / lengths.mean())
    x.data *= (1 + k) / (x.data + np.repeat(adjust, np.diff(x.indptr)))
    return x.T.tocsr()


def ids(vec, terms):
    return np.array(
        sorted({vec.vocabulary_[w] for w in terms if w in vec.vocabulary_}), dtype=int
    )


def scale(values):
    return values / max(float(values.max()), 0.00001)


def rank(values):
    # Equal scores share a rank, preventing ID leak through zero-score ties.
    indices = np.argsort(-values)
    ordered = values[indices]
    positions = np.flatnonzero(np.r_[True, ordered[:-1] != ordered[1:]])
    ranks = np.empty(len(values), dtype=int)
    ranks[indices] = np.repeat(positions + 1, np.diff(np.r_[positions, len(values)]))
    return ranks


def pairwise(a, b):
    return sparse.csr_matrix((np.ones(len(a), dtype="f"), (a, b)))


def normalized_rows(x):
    return normalize(x, copy=False).tocsr()


def header(d):
    dt = datetime.fromisoformat(d["published_at"])
    return f"{d['source']} {MONTH[dt.month - 1]} {dt.day}, {dt.year} {d['title']}"


class Retriever:
    def __init__(self):
        self.docs = json.loads((ROOT / "data/corpus.json").read_text())
        self.n = len(self.docs)
        with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as db:
            rows = db.execute("SELECT article,text FROM passage ORDER BY id").fetchall()
            self.pids = np.array([a for a, _ in rows])
            self.texts = [text for _, text in rows]
            self.entities = db.execute(
                "SELECT label,canonical FROM entity ORDER BY id"
            ).fetchall()
            p, e, c = np.array(
                db.execute("SELECT passage,entity,count FROM mention").fetchall()
            ).T
            meta = db.execute("SELECT source,date FROM article ORDER BY id").fetchall()
        self.start = np.flatnonzero(np.r_[True, np.diff(self.pids) != 0])
        self.ends = np.r_[self.start[1:], len(rows)]
        self.source, self.date = map(np.array, zip(*meta))
        # Source and date incidence matrices are the two typed article relations.
        self.sources, si = np.unique(self.source, return_inverse=True)
        self.dates, di = np.unique(self.date, return_inverse=True)
        self.by_source = pairwise(si, np.arange(self.n)).toarray()
        self.by_day = pairwise(di, np.arange(self.n)).toarray()
        self.source_index = si
        self.aliases = {}
        for i, source in enumerate(self.sources):
            for alias in {
                canonical(source),
                canonical(re.split(r" [|:] | - |: ", source)[0]),
            }:
                if alias and alias not in {"news", "business"}:
                    self.aliases.setdefault(alias, []).append(i)
        self.pattern = re.compile(
            r"\b(?:"
            + "|".join(map(re.escape, sorted(self.aliases, key=len, reverse=True)))
            + r")\b"
        )
        # Project article → passage → entity. IDF limits popular hubs.
        self.pe = sparse.csr_matrix(
            (c.astype("f"), (p, e)), shape=(len(rows), len(self.entities))
        )
        doc_pass = pairwise(self.pids, np.arange(len(rows)))
        self.de = (doc_pass @ self.pe).tocsr()
        self.edf = self.de.getnnz(axis=0)
        idf = np.log((self.n + 1) / (self.edf + 0.5)).astype("f")
        self.de.data = np.log1p(self.de.data)
        self.dev = normalized_rows(self.de.multiply(idf * (self.edf > 1)).tocsr())
        self.affinity = (self.dev @ self.dev.T).toarray()
        np.fill_diagonal(self.affinity, 0)
        self.ent_map = {key: i for i, (_, key) in enumerate(self.entities)}
        self.pe = normalized_rows(self.pe.multiply((self.edf > 1) * idf).tocsr())
        self.cv = CountVectorizer(analyzer=words, dtype=np.float32)
        body = self.cv.fit_transform(self.texts)
        tf = (doc_pass @ body).tocsr()
        self.idf = np.log((self.n + 1) / (tf.getnnz(axis=0) + 0.5)).astype("f")
        self.sentence = sat(body, 0.48, 0.65)
        self.body = sat(tf)
        self.binary = tf.T.toarray() > 0  # vocabulary by article
        self.title = sat(self.cv.transform(d["title"] for d in self.docs))
        self.baseline_cv = CountVectorizer(analyzer=words, dtype=np.float32)
        full = self.baseline_cv.fit_transform(
            header(d) + " " + d["body"] for d in self.docs
        )
        self.base = sat(full)
        self.baseline_idf = np.log((self.n + 1) / (full.getnnz(axis=0) + 0.5)).astype(
            "f"
        )
        self.bigram = CountVectorizer(analyzer=phrases, dtype=np.float32)
        two = self.bigram.fit_transform(self.texts)
        self.pair_idf = np.log(
            (self.n + 1) / ((doc_pass @ two).getnnz(axis=0) + 0.5)
        ).astype("f")
        self.twos = sat(two, 0.4, 0.45)
        self.sv = np.load(INDEX / "dense_sentences.npy", mmap_mode="r")
        self.dv = np.load(INDEX / "dense_docs.npy", mmap_mode="r")
        self.dstart = np.flatnonzero(
            np.r_[True, np.diff(np.load(INDEX / "dense_ids.npy")) != 0]
        )
        assert len(self.dstart) == self.n

    def metadata(self, query):
        canonical_q = canonical(query)
        source_hits = list(self.pattern.finditer(canonical_q))
        pubs = Counter(i for m in source_hits for i in set(self.aliases[m[0]]))
        src = (
            np.array([pubs[i] for i in range(len(self.sources))], dtype="f")
            @ self.by_source
        )
        days = set()
        for m in DATE.finditer(query):
            month, day, year = m.groups()
            days.add(
                f"{year or '2023'}-{MONTH.index(month.title()) + 1:02d}-{int(day):02d}"
            )
        days.update(re.findall(r"\b20\d\d-\d\d-\d\d\b", query))
        date = np.isin(self.dates, list(days)).astype("f") @ self.by_day
        clean = self.pattern.sub(" ", canonical(DATE.sub(" ", query)))
        # Lexical support around each publisher, useful for comparison questions.
        local = np.zeros(self.n, dtype="f")
        for j, m in enumerate(source_hits):
            last = (
                source_hits[j + 1].start()
                if j + 1 < len(source_hits)
                else len(canonical_q)
            )
            terms = ids(self.cv, words(canonical_q[m.end() : last]))
            if len(terms):
                matches = (self.idf[terms] @ self.binary[terms]) / max(
                    self.idf[terms].sum(), 0.01
                )
                for i in self.aliases[m[0]]:
                    local = np.maximum(local, self.by_source[i] * matches)
        return src, date, clean, len(source_hits), len(days), local

    def query_entities(self, clean):
        ts = clean.split()
        es = {
            self.ent_map.get(" ".join(ts[i : i + j]))
            for j in range(1, 6)
            for i in range(len(ts) - j + 1)
        }
        keep = [
            e
            for e in es
            if e is not None
            and (len(self.entities[e][1]) > 2 or self.entities[e][0].isupper())
        ]
        if not keep:
            return np.zeros(self.n, dtype="f")
        return self.de[:, keep].toarray() @ np.log(
            (self.n + 1) / (self.edf[keep] + 0.5)
        ).astype("f")

    def features(self, query, embedding):
        src, date, clean, npub, ndays, local = self.metadata(query)
        terms = words(clean)
        wi = ids(self.cv, terms)
        bi = ids(self.bigram, phrases(clean))
        raw = ids(self.baseline_cv, words(query))

        def score(matrix, indices, weights):
            return np.asarray(weights[indices] @ matrix[indices]).ravel()

        bm = score(self.base, raw, self.baseline_idf)
        body = score(self.body, wi, self.idf)
        title = score(self.title, wi, self.idf)
        uni = score(self.sentence, wi, self.idf)
        big = score(self.twos, bi, self.pair_idf)
        passage = uni + 0.85 * big
        best = np.maximum.reduceat(passage, self.start)
        highest = np.maximum.reduceat(big, self.start)
        if embedding is None:
            dense = sentence_max = dnorm = combo = np.zeros(self.n, dtype="f")
            combined = passage
        else:
            dense = np.maximum.reduceat(self.dv @ embedding, self.dstart)
            dnorm = scale(np.maximum(0, dense - np.median(dense)))
            sent_cos = self.sv @ embedding
            sentence_max = np.maximum.reduceat(sent_cos, self.start)
            centered = np.maximum(sent_cos - np.median(sentence_max), 0)
            # Match both the literal claim and its paraphrase. Preserve intact sentences.
            combined = 0.55 * scale(passage) + 0.45 * scale(centered)
            combo = np.maximum.reduceat(combined, self.start)
        present = self.binary[wi]
        coverage = self.idf[wi] @ present / max(self.idf[wi].sum(), 0.01)
        ent = self.query_entities(clean)
        # Query seeds and graph expansion. A route via the same article is excluded.
        lex = (
            0.32 * scale(body)
            + 0.48 * scale(best)
            + 0.12 * scale(title)
            + 0.08 * scale(coverage)
        )
        hybrid = lex if embedding is None else 0.72 * lex + 0.28 * dnorm
        s = (src > 0).astype("f")
        seeds = hybrid + 0.32 * s + 0.65 * date + 0.2 * s * date + 0.10 * scale(ent)
        top = (-seeds).argsort()[:12]
        w = np.exp(7 * (seeds[top] - seeds[top[0]]))
        w /= w.sum()
        # D → P → E → P → D, then the same walk from the best passages only.
        graph = self.affinity[:, top] @ w
        sp = [
            int(self.start[a] + passage[self.start[a] : self.ends[a]].argmax())
            for a in top
        ]
        bridges = (self.dev @ self.pe[sp].T).toarray()
        bridges[top, np.arange(len(top))] = 0
        transfer = bridges @ w
        graph_score = seeds + 0.16 * scale(graph) + 0.12 * scale(transfer)
        # Reward independently covered publishers. Keep same-source alternatives.
        source_winner = np.zeros(self.n, dtype="f")
        src_rank = np.full(self.n, self.n, dtype="f")
        for i in np.unique(self.source_index[s > 0]):
            group = np.flatnonzero(self.source_index == i)
            src_rank[group] = rank(graph_score[group])
            source_winner[group] = 1 / src_rank[group]
        graph_score += 0.42 * source_winner
        tuned = (
            0.44 * dnorm
            + 0.37 * scale(best)
            + 0.18 * scale(body)
            + 0.07 * scale(title)
            + 0.07 * scale(coverage)
            + 0.04 * scale(highest)
            + 0.07 * scale(transfer)
            + 0.11 * local
            + 0.4 * s
            + 0.07 * date
            + 0.27 * s * date
            + 0.33 * source_winner
        )
        metadata = hybrid + 0.32 * s + 0.65 * date + 0.2 * s * date
        for i in np.unique(self.source_index[s > 0]):
            group = np.flatnonzero(self.source_index == i)
            metadata[group] += 0.42 / rank(metadata[group])
        # IDF mass left unexplained by the other high-confidence seeds.
        residual = np.zeros(self.n, dtype="f")
        for excluded in [None, *top[:3]]:
            peers = top[:3] if excluded is None else top[:3][top[:3] != excluded]
            uncovered = self.idf[wi] / (1 + 3 * present[:, peers].sum(axis=1))
            if excluded is None:
                residual[:] = uncovered @ present
            else:
                residual[excluded] = uncovered @ present[:, excluded]
        f = dict(
            bm=bm,
            body=body,
            title=title,
            best=best,
            big=highest,
            coverage=coverage,
            sentence=sentence_max,
            combo=combo,
            dense=dense,
            dnorm=dnorm,
            lex=lex,
            hybrid=hybrid,
            metadata=metadata,
            residual=residual,
            source=s,
            mentions=src,
            date=date,
            local=local,
            entity=ent,
            seed=seeds,
            graph=graph,
            transfer=transfer,
            publisher_rank=src_rank,
            final=graph_score,
            tuned=tuned + 0.04 * scale(residual),
        )
        for key in [
            "bm",
            "body",
            "title",
            "best",
            "big",
            "dense",
            "sentence",
            "combo",
            "hybrid",
            "seed",
            "graph",
            "transfer",
            "final",
        ]:
            f[key + "_rank"] = rank(f[key])
            f[key + "_rel"] = scale(f[key])
        for key, value in dict(publishers=npub, days=ndays, nwords=len(terms)).items():
            f[key] = np.full(self.n, value)
        # Null gate gets support measures only. No question templates or question labels.
        qf = [
            min(npub, 3),
            ndays > 0,
            len(wi) / max(1, len(set(terms))),
            len(bi) / max(1, len(terms) - 1),
            coverage.max(),
            best.max() / max(1, self.idf[wi].sum()),
            ent.max(),
            dense.max(),
            dense.max() - np.median(dense),
            graph.max(),
            transfer.max(),
            max(local),
            (s * dense).max(),
            (s * coverage).max(),
            (s * date).max(),
        ]
        qf.extend(
            [
                sentence_max.max(),
                len(terms) - len(wi),
                np.sum(coverage > 0.3),
                np.sort(coverage)[-2],
            ]
        )
        return f, np.array(qf, dtype="f"), combined

    def selections(self, scores, depth=10):
        out = np.full((self.n, depth), -1, dtype=np.int32)
        for i, (start, end) in enumerate(zip(self.start, self.ends)):
            best = (-scores[start:end]).argsort(kind="stable")[:depth]
            out[i, : len(best)] = best + start
        return out
