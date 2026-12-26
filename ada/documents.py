"""
Document ingestion and hybrid retrieval for RAG.

Ingestion: PDF (page-aware), DOCX, TXT/MD -> overlapping word-window chunks that keep
their source file and page number, so every answer can cite exactly where it came from.

Retrieval: hybrid search, then Reciprocal Rank Fusion (RRF)
  * BM25 keyword search - exact terms, codes, numbers ("P1", "$39", "14 days")
  * dense vector search - meaning ("how fast must we fix outages?" ~ "resolution target")
    Gemini embeddings in production; a local LSA (TF-IDF + SVD) model when offline.
  * FAISS inner-product index over normalised vectors (cosine similarity).
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

CHUNK_WORDS = 110
OVERLAP_WORDS = 30
RRF_K = 60


@dataclass
class Chunk:
    id: str
    source: str
    page: int
    text: str

    @property
    def cite(self) -> str:
        return f"{self.source}, p.{self.page}"


def read_document(data: bytes, filename: str) -> list[tuple[int, str]]:
    """Return [(page_number, text)]."""
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if name.endswith(".docx"):
        import docx

        d = docx.Document(io.BytesIO(data))
        return [(1, "\n".join(p.text for p in d.paragraphs))]
    return [(1, data.decode("utf-8", errors="ignore"))]


def chunk_pages(pages: list[tuple[int, str]], source: str) -> list[Chunk]:
    chunks = []
    for page, text in pages:
        words = re.sub(r"\s+", " ", text).strip().split(" ")
        if not words or words == [""]:
            continue
        step = CHUNK_WORDS - OVERLAP_WORDS
        for i, start in enumerate(range(0, max(len(words) - OVERLAP_WORDS, 1), step)):
            piece = " ".join(words[start:start + CHUNK_WORDS])
            chunks.append(Chunk(f"{source}#p{page}-{i}", source, page, piece))
    return chunks


STOPWORDS = set("""a an and are as at be by can do does for from has have how i in is it its of on or our should
so than that the their them then there these they this to was we were what when where which who why will with
would you your must may""".split())
_stemmer = None


def tokenize(text: str) -> list[str]:
    """Lower-case, drop stop words, stem ('resolved'/'resolution' -> 'resolv'), keep codes like P1 and $39."""
    global _stemmer
    if _stemmer is None:
        import snowballstemmer

        _stemmer = snowballstemmer.stemmer("english")
    words = [w for w in re.findall(r"[a-z0-9$%]+(?:\.[0-9]+)?", text.lower()) if w not in STOPWORDS]
    return _stemmer.stemWords(words)


class LocalEmbedder:
    """Offline semantic vectors: TF-IDF (word + char n-grams) reduced with SVD (LSA)."""

    def __init__(self, dims: int = 128):
        self.dims = dims

    def fit(self, texts: list[str]) -> "LocalEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_union

        self.vec = make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
                              TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))
        m = self.vec.fit_transform(texts)
        k = max(2, min(self.dims, m.shape[0] - 1, m.shape[1] - 1))
        self.svd = TruncatedSVD(k, random_state=0).fit(m)
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        return self.svd.transform(self.vec.transform(texts))


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype="float32")
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)


@dataclass
class DocIndex:
    chunks: list[Chunk] = field(default_factory=list)
    mode: str = "local"

    def build(self, llm=None) -> "DocIndex":
        import faiss

        texts = [f"{c.source} {c.text}" for c in self.chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        vectors = None
        if llm is not None:
            try:
                vectors = llm.embed(texts, "RETRIEVAL_DOCUMENT")
            except Exception:  # noqa: BLE001 - fall back to local vectors
                vectors = None
        if vectors:
            self.mode, self.llm = "gemini", llm
            mat = _normalise(np.array(vectors))
        else:
            self.mode, self.llm = "local", None
            self.embedder = LocalEmbedder().fit(texts)
            mat = _normalise(self.embedder.transform(texts))
        self.faiss = faiss.IndexFlatIP(mat.shape[1])
        self.faiss.add(mat)
        return self

    @classmethod
    def from_files(cls, files: list[tuple[str, bytes]], llm=None) -> "DocIndex":
        chunks = []
        for name, data in files:
            chunks += chunk_pages(read_document(data, name), Path(name).name)
        return cls(chunks).build(llm)

    def _dense(self, query: str, k: int) -> list[int]:
        if self.mode == "gemini":
            cache = self.__dict__.setdefault("_qcache", {})   # one embedding call per distinct query
            if query not in cache:
                cache[query] = _normalise(np.array(self.llm.embed([query], "RETRIEVAL_QUERY")))
            q = cache[query]
        else:
            q = _normalise(self.embedder.transform([query]))
        _, idx = self.faiss.search(q, min(k, len(self.chunks)))
        return [int(i) for i in idx[0] if i >= 0]

    def _keyword(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(scores)[::-1][:k] if scores[i] > 0]

    def search(self, query: str, k: int = 5, method: str = "hybrid") -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        pool = max(k * 4, 20)
        rankings = {"keyword": [self._keyword(query, pool)], "dense": [self._dense(query, pool)],
                    "hybrid": [self._keyword(query, pool), self._dense(query, pool)]}[method]
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
        best = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [(self.chunks[i], s) for i, s in best]
