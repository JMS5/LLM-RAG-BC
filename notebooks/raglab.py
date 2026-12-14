"""Building blocks for the RAG lab notebook (rag_lab.py).

Each section is one swappable stage of a RAG pipeline:

    1. parse    PDF -> text per page            (pypdf | Docling)
    2. embed    text -> vectors                  (any sentence-transformers model)
    3. chunk    pages -> chunks                  (fixed | recursive | Docling)
    4. index    vectors -> searchable store      (NumPy | FAISS | Chroma | BM25)
    5. generate question + chunks -> answer      (transformers | Ollama | OpenAI-compatible)

To try a new option (another vector DB, another LLM backend...), add a class
next to the existing ones and register it in the dict at the end of its section.
The notebook builds its menus from those dicts.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from threading import Thread
from typing import Callable

import numpy as np


# ----------------------------------------------------------------------------
# Shared types
# ----------------------------------------------------------------------------


@dataclass
class Chunk:
    text: str  # what gets embedded (may include headings)
    page: int | None = None  # 1-based page number
    headings: str = ""  # section path, e.g. "Decisão > Taxa Selic"
    n_tokens: int = 0  # filled in by count_tokens()


@dataclass
class ParsedDoc:
    parser: str
    page_numbers: list[int]  # 1-based
    pages: list[str]  # text (or Markdown) of each page
    seconds: float
    docling_doc: object | None = None  # DoclingDocument, for Docling chunkers
    picture_mode: str = "include"  # see PICTURE_TEXT; used by the Docling chunkers

    @property
    def n_chars(self) -> int:
        return sum(len(p) for p in self.pages)


# ----------------------------------------------------------------------------
# 1. Parsing
# ----------------------------------------------------------------------------

PARSERS = {
    "pypdf": "pypdf: fast, plain text, no layout",
    "docling": "Docling: layout model, tables, reading order (slow on CPU)",
}


def pdf_page_count(path: str) -> int:
    from pypdf import PdfReader

    return len(PdfReader(path).pages)


def render_page(path: str, page_no: int, width: int = 700) -> bytes:
    """PNG of one PDF page (1-based), to look at next to the extracted text."""
    import io

    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        page = pdf[page_no - 1]
        image = page.render(scale=width / page.get_width()).to_pil()
    finally:
        pdf.close()
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Comparing parsers page by page
# ----------------------------------------------------------------------------
# A plain diff of pypdf text and Docling Markdown is mostly noise: Markdown
# syntax, table pipes and line breaks differ everywhere. So both sides are
# reduced to words first (Markdown stripped, hyphenated line breaks joined,
# Unicode and case normalized) and compared as bags of words. Neither parser is
# ground truth: the page image is.

_MD_NOISE = re.compile(
    r"<!--.*?-->"            # <!-- image --> placeholders
    r"|^\s*\|?[\s:|-]+\|?\s*$"  # table separator rows |---|---|
    r"|[#*_`|>]",             # heading, emphasis, code, table and quote marks
    re.MULTILINE,
)
_WORD = re.compile(r"\w+(?:[.,'/-]\w+)*")


def page_words(text: str) -> list[str]:
    """Words of a page, normalized so pypdf text and Docling Markdown compare."""
    import unicodedata

    text = unicodedata.normalize("NFKC", text).replace("’", "'")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # estabili-\ndade
    text = _MD_NOISE.sub(" ", text)
    return [w.lower() for w in _WORD.findall(text)]


def compare_pages(a: ParsedDoc, b: ParsedDoc) -> list[dict]:
    """One row per page both parsers read: word counts, coverage both ways and
    a sample of the words only one side found."""
    from collections import Counter

    b_pages = dict(zip(b.page_numbers, b.pages))
    rows = []
    for page_no, a_text in zip(a.page_numbers, a.pages):
        if page_no not in b_pages:
            continue
        wa, wb = Counter(page_words(a_text)), Counter(page_words(b_pages[page_no]))
        only_a, only_b = wa - wb, wb - wa
        na, nb = sum(wa.values()), sum(wb.values())
        rows.append({
            "page": page_no,
            f"{a.parser} words": na,
            f"{b.parser} words": nb,
            # share of A's words that B also found (and the reverse)
            f"{b.parser} has of {a.parser}": 1 - sum(only_a.values()) / na if na else 1.0,
            f"{a.parser} has of {b.parser}": 1 - sum(only_b.values()) / nb if nb else 1.0,
            f"only {a.parser}": " ".join(w for w, _ in only_a.most_common(8)),
            f"only {b.parser}": " ".join(w for w, _ in only_b.most_common(8)),
        })
    return rows


def highlight_unique(text: str, other: str) -> str:
    """HTML of `text` with the words that `other` lacks marked."""
    import html
    import unicodedata

    from collections import Counter

    remaining = Counter(page_words(other))
    out, last = [], 0
    norm = unicodedata.normalize("NFKC", text).replace("’", "'")
    norm = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", norm)  # same joining as page_words
    placeholders = [c.span() for c in re.finditer(r"<!--.*?-->", norm)]
    for m in _WORD.finditer(norm):
        out.append(html.escape(norm[last:m.start()]))
        word = m.group()
        key = word.lower()
        if any(a <= m.start() < b for a, b in placeholders):  # <!-- image -->
            out.append(html.escape(word))
        elif remaining[key] > 0:
            remaining[key] -= 1
            out.append(html.escape(word))
        else:
            out.append(f"<mark>{html.escape(word)}</mark>")
        last = m.end()
    out.append(html.escape(norm[last:]))
    return "".join(out)


# Text inside pictures: shared with criar_db_doclin.py (see docling_pictures.py).
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from docling_pictures import (  # noqa: E402
    DEFAULT_PICTURE_TEXT,
    PICTURE_TEXT,
    chunking_serializer_provider,
    docling_markdown,
    picture_stats,
    picture_text,
)


@lru_cache(maxsize=4)
def _docling_convert(path: str, max_pages: int, do_ocr: bool, do_tables: bool):
    """Run Docling once per file/options; returns (DoclingDocument, seconds).

    Cached apart from parse() so that switching picture_mode re-serializes the
    document instead of running the layout model again.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    t0 = time.perf_counter()
    options = PdfPipelineOptions(do_ocr=do_ocr, do_table_structure=do_tables)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    doc = converter.convert(path, page_range=(1, max_pages)).document
    return doc, time.perf_counter() - t0


def parse(
    path: str,
    parser: str,
    max_pages: int,
    do_ocr: bool = False,
    do_tables: bool = True,
    picture_mode: str = DEFAULT_PICTURE_TEXT,
) -> ParsedDoc:
    """Parse the first `max_pages` pages. Cached: same arguments, same result.

    Switching parsers and back reuses the earlier result while the options stay
    the same. pypdf ignores the Docling-only options, so they don't split its
    cache. `picture_mode` only affects the Docling page Markdown (see PICTURE_TEXT).
    """
    if parser == "pypdf":
        do_ocr, do_tables, picture_mode = False, True, DEFAULT_PICTURE_TEXT
    return _parse(path, parser, max_pages, do_ocr, do_tables, picture_mode)


@lru_cache(maxsize=8)
def _parse(path, parser, max_pages, do_ocr, do_tables, picture_mode) -> ParsedDoc:
    t0 = time.perf_counter()

    if parser == "pypdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        n = min(len(reader.pages), max_pages)
        pages = [reader.pages[i].extract_text() or "" for i in range(n)]
        return ParsedDoc("pypdf", list(range(1, n + 1)), pages, time.perf_counter() - t0)

    if parser == "docling":
        doc, seconds = _docling_convert(path, max_pages, do_ocr, do_tables)
        page_numbers = sorted(doc.pages.keys())
        pages = [docling_markdown(doc, p, picture_mode) for p in page_numbers]
        return ParsedDoc("docling", page_numbers, pages, seconds, doc, picture_mode)

    raise ValueError(f"Unknown parser: {parser}")


# ----------------------------------------------------------------------------
# 2. Embedding models
# ----------------------------------------------------------------------------

# Some models are trained with prefixes that tell them which side of the
# search a text is on. E5 expects "query: ..." and "passage: ...".
EMBEDDING_MODELS = {
    "paraphrase-multilingual-MiniLM-L12-v2 (the app's model)": dict(
        id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ),
    "all-MiniLM-L6-v2 (English only, fastest)": dict(
        id="sentence-transformers/all-MiniLM-L6-v2"
    ),
    "multilingual-e5-small (multilingual, 512 tokens)": dict(
        id="intfloat/multilingual-e5-small",
        query_prefix="query: ",
        doc_prefix="passage: ",
    ),
    "bge-m3 (multilingual, 8k tokens, ~2.3 GB)": dict(id="BAAI/bge-m3"),
}


class Embedder:
    def __init__(self, model_id: str, query_prefix: str = "", doc_prefix: str = ""):
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()  # silence "sequence too long" warnings
        t0 = time.perf_counter()
        self.model = SentenceTransformer(model_id, device="cpu")
        self.load_seconds = time.perf_counter() - t0
        self.model_id = model_id
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.tokenizer = self.model.tokenizer  # Hugging Face tokenizer
        self.max_tokens = int(self.model.max_seq_length)  # longer input is cut off
        get_dim = getattr(self.model, "get_embedding_dimension", None) or getattr(
            self.model, "get_sentence_embedding_dimension"
        )
        self.dim = int(get_dim())

    def count_tokens(self, text: str) -> int:
        """Tokens the model will see for a document, special tokens included."""
        return len(self.tokenizer.encode(self.doc_prefix + text))

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vectors = self.model.encode(
            [self.doc_prefix + t for t in texts],
            batch_size=batch_size,
            normalize_embeddings=True,  # unit length: dot product == cosine
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        vector = self.model.encode(
            self.query_prefix + query,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vector.astype(np.float32)


@lru_cache(maxsize=2)
def load_embedder(model_id: str, query_prefix: str = "", doc_prefix: str = "") -> Embedder:
    return Embedder(model_id, query_prefix, doc_prefix)


# ----------------------------------------------------------------------------
# 3. Chunking
# ----------------------------------------------------------------------------

CHUNKERS = {
    "fixed": "Fixed size (characters): cut every N characters",
    "recursive_chars": "Recursive (characters): split on paragraphs, then lines, then words",
    "recursive_tokens": "Recursive (tokens): same, but sizes counted in model tokens",
    "docling_hierarchical": "Docling hierarchical: one chunk per document element",
    "docling_hybrid": "Docling hybrid: structure + token limit (what the app uses)",
}
DOCLING_ONLY = {"docling_hierarchical", "docling_hybrid"}


def chunk_fixed(doc: ParsedDoc, size: int, overlap: int) -> list[Chunk]:
    step = max(1, size - overlap)
    chunks = []
    for page_no, text in zip(doc.page_numbers, doc.pages):
        text = re.sub(r"\s+", " ", text).strip()
        for start in range(0, len(text), step):
            piece = text[start : start + size]
            if piece.strip():
                chunks.append(Chunk(piece, page_no))
            if start + size >= len(text):
                break
    return chunks


def chunk_recursive_chars(doc: ParsedDoc, size: int, overlap: int) -> list[Chunk]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return [
        Chunk(piece, page_no)
        for page_no, text in zip(doc.page_numbers, doc.pages)
        for piece in splitter.split_text(text)
    ]


def chunk_recursive_tokens(
    doc: ParsedDoc, size: int, overlap: int, tokenizer
) -> list[Chunk]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=size, chunk_overlap=overlap
    )
    return [
        Chunk(piece, page_no)
        for page_no, text in zip(doc.page_numbers, doc.pages)
        for piece in splitter.split_text(text)
    ]


def _docling_chunks(chunker, doc: ParsedDoc, contextualize: bool) -> list[Chunk]:
    chunks = []
    for c in chunker.chunk(doc.docling_doc):
        page = None
        for item in c.meta.doc_items:
            if item.prov:
                page = item.prov[0].page_no
                break
        text = chunker.contextualize(c) if contextualize else c.text
        chunks.append(Chunk(text, page, " > ".join(c.meta.headings or [])))
    return chunks


def chunk_docling_hierarchical(doc: ParsedDoc, contextualize: bool) -> list[Chunk]:
    from docling.chunking import HierarchicalChunker

    chunker = HierarchicalChunker(serializer_provider=chunking_serializer_provider(doc.picture_mode))
    return _docling_chunks(chunker, doc, contextualize)


def chunk_docling_hybrid(
    doc: ParsedDoc, tokenizer, max_tokens: int, merge_peers: bool, contextualize: bool
) -> list[Chunk]:
    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import (
        HuggingFaceTokenizer,
    )

    chunker = HybridChunker(
        tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=max_tokens),
        merge_peers=merge_peers,
        serializer_provider=chunking_serializer_provider(doc.picture_mode),
    )
    return _docling_chunks(chunker, doc, contextualize)


def count_tokens(chunks: list[Chunk], embedder: Embedder) -> list[Chunk]:
    for c in chunks:
        c.n_tokens = embedder.count_tokens(c.text)
    return chunks


# ----------------------------------------------------------------------------
# 4. Vector stores and retrievers
# ----------------------------------------------------------------------------
# Every store has the same two methods:
#   build(vectors, chunks)      vectors: (n, dim) float32, unit length
#   search(query, qvec, k)  ->  [(chunk_index, score), ...] best first


class NumpyStore:
    """Exact search: compare the query with every vector. The baseline."""

    name = "NumPy (exact, brute force)"
    uses_embeddings = True

    def build(self, vectors, chunks):
        self.vectors = vectors

    def search(self, query, qvec, k):
        scores = self.vectors @ qvec  # cosine similarity (vectors are unit length)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]


class FaissFlatStore:
    """FAISS exact index. Same results as NumPy, optimized C++."""

    name = "FAISS flat (exact)"
    uses_embeddings = True

    def build(self, vectors, chunks):
        import faiss

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query, qvec, k):
        scores, ids = self.index.search(qvec[None, :], k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


class FaissHNSWStore:
    """FAISS HNSW graph: approximate nearest neighbors. Fast at scale, may miss some."""

    name = "FAISS HNSW (approximate)"
    uses_embeddings = True

    def __init__(self, m: int = 16, ef_search: int = 16):
        self.m, self.ef_search = m, ef_search

    def build(self, vectors, chunks):
        import faiss

        self.index = faiss.IndexHNSWFlat(vectors.shape[1], self.m, faiss.METRIC_INNER_PRODUCT)
        self.index.add(vectors)
        self.index.hnsw.efSearch = self.ef_search

    def search(self, query, qvec, k):
        scores, ids = self.index.search(qvec[None, :], k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


class ChromaStore:
    """ChromaDB in memory (HNSW inside), the vector DB the Streamlit app uses."""

    name = "Chroma (in memory, HNSW)"
    uses_embeddings = True

    def build(self, vectors, chunks):
        import chromadb

        self.client = chromadb.EphemeralClient()
        self.collection = self.client.create_collection(
            name=f"lab-{uuid.uuid4().hex[:8]}",
            configuration={"hnsw": {"space": "cosine"}},
        )
        batch = 1000
        for start in range(0, len(vectors), batch):
            part = vectors[start : start + batch]
            self.collection.add(
                ids=[str(i) for i in range(start, start + len(part))],
                embeddings=part.tolist(),
            )

    def search(self, query, qvec, k):
        res = self.collection.query(query_embeddings=[qvec.tolist()], n_results=k)
        # Chroma returns cosine *distance* (1 - similarity)
        return [(int(i), 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0])]


class BM25Store:
    """Keyword search (BM25), no embeddings. The classic lexical baseline."""

    name = "BM25 (keywords, no embeddings)"
    uses_embeddings = False

    @staticmethod
    def _tokens(text):
        return re.findall(r"\w+", text.lower())

    def build(self, vectors, chunks):
        from rank_bm25 import BM25Okapi

        self.bm25 = BM25Okapi([self._tokens(c.text) for c in chunks])

    def search(self, query, qvec, k):
        scores = self.bm25.get_scores(self._tokens(query))
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


class HybridStore:
    """BM25 and exact embedding search, merged by reciprocal rank fusion (RRF).

    Each method ranks its own `candidates` best chunks. A chunk then scores
        1 / (rrf_k + embedding rank)  +  bm25_weight / (rrf_k + BM25 rank)
    summed over the lists it appears in. Only ranks are used, never the raw
    scores: cosine similarity and BM25 live on different scales, and ranks
    side-step that. rrf_k = 60 is the usual constant; it keeps the top rank
    from dominating, so a chunk that both methods rank fairly high beats one
    that only one method ranks first. Chunks with a BM25 score of 0 (no
    question word in them) get nothing from BM25.
    """

    name = "Hybrid (BM25 + embeddings, RRF)"
    uses_embeddings = True
    approximates_exact = False  # differs from exact search on purpose: no recall

    def __init__(self, rrf_k: int = 60, candidates: int = 50, bm25_weight: float = 1.0):
        self.rrf_k, self.candidates, self.bm25_weight = rrf_k, candidates, bm25_weight
        self.last_ranks: dict[int, tuple[int | None, int | None]] = {}

    def build(self, vectors, chunks):
        self.dense, self.sparse = NumpyStore(), BM25Store()
        self.dense.build(vectors, chunks)
        self.sparse.build(vectors, chunks)

    def search(self, query, qvec, k):
        n = max(k, self.candidates)
        ranks: dict[int, list] = {}
        for rank, (i, _) in enumerate(self.dense.search(query, qvec, n), start=1):
            ranks.setdefault(i, [None, None])[0] = rank
        for rank, (i, score) in enumerate(self.sparse.search(query, qvec, n), start=1):
            if score <= 0:
                break
            ranks.setdefault(i, [None, None])[1] = rank
        fused = {
            i: (1 / (self.rrf_k + e) if e else 0.0)
            + (self.bm25_weight / (self.rrf_k + b) if b else 0.0)
            for i, (e, b) in ranks.items()
        }
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        # (embedding rank, BM25 rank) of each result, None = not in that list's top n
        self.last_ranks = {i: tuple(ranks[i]) for i, _ in top}
        return [(int(i), float(s)) for i, s in top]


STORES = {
    "numpy": NumpyStore,
    "faiss_flat": FaissFlatStore,
    "faiss_hnsw": FaissHNSWStore,
    "chroma": ChromaStore,
    "bm25": BM25Store,
    "hybrid": HybridStore,
}


def time_search(store, query: str, qvec, k: int, repeats: int = 20):
    """Run a search `repeats` times; return (results, median latency in ms)."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        results = store.search(query, qvec, k)
        times.append(time.perf_counter() - t0)
    return results, 1000 * float(np.median(times))


# ----------------------------------------------------------------------------
# 4b. Exploring the embeddings
# ----------------------------------------------------------------------------

PROJECTIONS = {
    "PCA": "linear: keeps large distances, squashes clusters",
    "UMAP": "non-linear: shows clusters, distorts distances between them",
}


def project(vectors: np.ndarray, qvec: np.ndarray, method: str = "PCA", n_components: int = 2, seed: int = 0):
    """Map chunk vectors and the question to `n_components` dimensions.

    The projection is fitted on the chunks only, then the question is placed in
    it, as a new point would be. Returns (chunk_coords, question_coords, info),
    where info["explained"] is PCA's share of variance per component.
    """
    q = np.asarray(qvec, dtype=np.float32).reshape(1, -1)
    n_components = min(n_components, len(vectors) - 1)
    if method == "PCA":
        mean = vectors.mean(axis=0, keepdims=True)
        _, s, vt = np.linalg.svd(vectors - mean, full_matrices=False)
        axes = vt[:n_components].T
        var = s**2 / np.sum(s**2)
        return (vectors - mean) @ axes, ((q - mean) @ axes)[0], dict(
            explained=var[:n_components].astype(float)
        )
    if method == "UMAP":
        import umap  # umap-learn

        reducer = umap.UMAP(
            n_components=n_components, n_neighbors=min(15, len(vectors) - 1),
            metric="cosine", random_state=seed,
            n_jobs=1,  # a fixed seed runs single-threaded anyway; saying so silences a warning
        )
        coords = reducer.fit_transform(vectors)
        return coords, reducer.transform(q)[0], {}
    raise ValueError(f"unknown projection: {method}")


def project_2d(vectors: np.ndarray, qvec: np.ndarray, method: str = "PCA", seed: int = 0):
    """`project` to 2-D; info["explained"] is the total share PCA keeps."""
    xy, qxy, info = project(vectors, qvec, method, 2, seed)
    if "explained" in info:
        info = dict(explained=float(info["explained"].sum()))
    return xy, qxy, info


def score_table(vectors: np.ndarray, qvec: np.ndarray, chunks: list[Chunk], query: str, k: int):
    """One row per chunk: its cosine similarity to the question, its BM25 score,
    both ranks (1 = best), and which top-k it made."""
    import pandas as pd
    from rank_bm25 import BM25Okapi

    cosine = vectors @ np.asarray(qvec, dtype=np.float32)  # unit vectors: dot == cosine
    bm25 = BM25Okapi([BM25Store._tokens(c.text) for c in chunks]).get_scores(
        BM25Store._tokens(query)
    )
    df = pd.DataFrame(
        dict(
            chunk=range(len(chunks)),
            page=[c.page for c in chunks],
            headings=[c.headings for c in chunks],
            tokens=[c.n_tokens for c in chunks],
            preview=[c.text[:160].replace("\n", " ") for c in chunks],
            cosine=cosine.astype(float).round(4),  # float64: no float32 noise in tables
            bm25=np.round(bm25, 3),
        )
    )
    df["cosine_rank"] = df["cosine"].rank(ascending=False, method="first").astype(int)
    df["bm25_rank"] = df["bm25"].rank(ascending=False, method="first").astype(int)
    in_emb, in_bm25 = df["cosine_rank"] <= k, df["bm25_rank"] <= k
    df["top_k"] = np.select(
        [in_emb & in_bm25, in_emb, in_bm25],
        ["both", "embedding only", "BM25 only"],
        default="neither",
    )
    return df


# ----------------------------------------------------------------------------
# 5. Generation (local LLMs)
# ----------------------------------------------------------------------------

DEFAULT_PROMPT = """Answer the question using only the context below.
If the answer is not in the context, say that you don't know.
Answer in the same language as the question, and cite pages like [p. 3].

Context:
{context}

Question: {question}"""


def build_prompt(template: str, question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(f"[p. {c.page}] {c.text}" for c in chunks)
    return template.format(context=context, question=question)


HF_LLMS = {
    "Qwen2.5 0.5B Instruct (~1 GB, multilingual)": "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen2.5 1.5B Instruct (~3 GB, multilingual)": "Qwen/Qwen2.5-1.5B-Instruct",
    "SmolLM2 1.7B Instruct (~3.4 GB, English)": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
}


@dataclass
class Generation:
    text: str
    stats: dict = field(default_factory=dict)
    reasoning: str = ""  # hidden "thinking" some models write before the answer
    # stats["hit_token_limit"] is True when generation stopped at max_new_tokens,
    # so the answer (or, for a thinking model, the thinking) was cut off.


class HFGenerator:
    """Runs a model in this Python process with Hugging Face transformers (CPU)."""

    def __init__(self, model_id: str, precision: str = "float32"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=getattr(torch, precision)
        )
        self.model.eval()
        self.load_seconds = time.perf_counter() - t0
        self.model_id = model_id

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        on_text: Callable[[str], None] | None = None,
    ) -> Generation:
        from transformers import TextIteratorStreamer

        inputs = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        n_prompt = int(inputs["input_ids"].shape[1])
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        kwargs = dict(**inputs, max_new_tokens=max_new_tokens, streamer=streamer)
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature)
        else:
            kwargs.update(do_sample=False)

        t0 = time.perf_counter()
        thread = Thread(target=self.model.generate, kwargs=kwargs)
        thread.start()
        first, text = None, ""
        for piece in streamer:
            if first is None and piece:
                first = time.perf_counter()
            text += piece
            if on_text:
                on_text(text)
        thread.join()
        end = time.perf_counter()

        n_gen = len(self.tokenizer.encode(text, add_special_tokens=False))
        decode_s = end - (first or end)
        return Generation(
            text,
            dict(
                prompt_tokens=n_prompt,
                generated_tokens=n_gen,
                time_to_first_token_s=round((first or end) - t0, 2),
                total_s=round(end - t0, 2),
                tokens_per_s=round(n_gen / decode_s, 1) if decode_s > 0 else None,
                # n_gen re-encodes the text, so it can be off by a token or two.
                hit_token_limit=n_gen >= max_new_tokens - 2,
            ),
        )


@lru_cache(maxsize=1)  # one LLM in memory at a time
def load_hf_generator(model_id: str, precision: str = "float32") -> HFGenerator:
    return HFGenerator(model_id, precision)


def ollama_models(host: str) -> list[str]:
    """Models installed in a running Ollama server, or [] if it isn't reachable."""
    import httpx

    try:
        r = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=2)
        r.raise_for_status()
        return sorted(m["name"] for m in r.json().get("models", []))
    except Exception:
        return []


class OllamaGenerator:
    """Talks to an Ollama server (it runs the model in its own process)."""

    def __init__(self, host: str, model: str):
        self.host, self.model_id = host.rstrip("/"), model

    def generate(self, prompt, max_new_tokens=256, temperature=0.0, on_text=None):
        import httpx

        body = dict(
            model=self.model_id,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            options=dict(temperature=temperature, num_predict=max_new_tokens),
        )
        t0 = time.perf_counter()
        first, text, final = None, "", {}
        with httpx.stream("POST", f"{self.host}/api/chat", json=body, timeout=600) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                msg = json.loads(line)
                piece = msg.get("message", {}).get("content", "")
                if piece and first is None:
                    first = time.perf_counter()
                text += piece
                if on_text and piece:
                    on_text(text)
                if msg.get("done"):
                    final = msg
        end = time.perf_counter()
        ns = 1e9
        eval_s = final.get("eval_duration", 0) / ns
        return Generation(
            text,
            dict(
                prompt_tokens=final.get("prompt_eval_count"),
                generated_tokens=final.get("eval_count"),
                time_to_first_token_s=round((first or end) - t0, 2),
                total_s=round(end - t0, 2),
                tokens_per_s=round(final.get("eval_count", 0) / eval_s, 1) if eval_s else None,
                model_load_s=round(final.get("load_duration", 0) / ns, 2),
                hit_token_limit=final.get("done_reason") == "length",
            ),
        )


def openai_models(base_url: str) -> list[str]:
    """Models an OpenAI-compatible server offers, or [] if it isn't reachable."""
    import httpx

    try:
        r = httpx.get(f"{base_url.rstrip('/')}/models", timeout=2)
        r.raise_for_status()
        return sorted(m["id"] for m in r.json().get("data", []))
    except Exception:
        return []


class OpenAICompatGenerator:
    """Talks to any server with OpenAI's chat API: LM Studio, llama.cpp's
    llama-server, vLLM, Ollama's /v1... The server runs the model.

    Some models (Qwen3, DeepSeek-R1...) "think" before answering. Servers send
    that text apart from the answer (`reasoning_content` or `reasoning`), so it
    is kept apart here too, and both the first token of any kind and the first
    token of the visible answer are timed.
    """

    def __init__(self, base_url: str, model: str, api_key: str = "not-needed"):
        self.base_url, self.model_id, self.api_key = base_url.rstrip("/"), model, api_key

    def generate(self, prompt, max_new_tokens=256, temperature=0.0, on_text=None):
        import httpx

        body = dict(
            model=self.model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_new_tokens,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},  # token counts in the last chunk
        )
        headers = {"Authorization": f"Bearer {self.api_key}"}
        t0 = time.perf_counter()
        first_any = first_text = None
        text, reasoning, usage, n_deltas, finish = "", "", {}, 0, None
        with httpx.stream(
            "POST", f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=600
        ) as r:
            if r.status_code >= 400:
                r.read()
                raise RuntimeError(f"{r.status_code} from {self.base_url}: {r.text[:300]}")
            if "text/event-stream" not in r.headers.get("content-type", ""):
                # Some servers answer a wrong path with 200 and a JSON error, not a stream.
                r.read()
                raise RuntimeError(
                    f"{self.base_url} didn't stream a reply (does the URL need /v1?): {r.text[:300]}"
                )
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                msg = json.loads(data)
                if msg.get("usage"):
                    usage = msg["usage"]
                for choice in msg.get("choices") or []:
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta") or {}
                    think = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    piece = delta.get("content") or ""
                    if (think or piece) and first_any is None:
                        first_any = time.perf_counter()
                    if think or piece:
                        n_deltas += 1
                    reasoning += think
                    if piece:
                        if first_text is None:
                            first_text = time.perf_counter()
                        text += piece
                        if on_text:
                            on_text(text)
        end = time.perf_counter()

        # Without usage from the server, count streamed pieces: about one token each.
        generated = usage.get("completion_tokens") or n_deltas or None
        details = usage.get("completion_tokens_details") or {}
        gen_s = end - (first_any or end)
        stats = dict(
            prompt_tokens=usage.get("prompt_tokens"),
            generated_tokens=generated,
            tokens_counted_by="server" if usage.get("completion_tokens") else "stream pieces",
            time_to_first_token_s=round((first_text or end) - t0, 2),
            tokens_per_s=round(generated / gen_s, 1) if generated and gen_s > 0 else None,
            total_s=round(end - t0, 2),
            hit_token_limit=finish == "length",  # the server's "ran out of tokens"
        )
        if reasoning:
            stats["thinking_s"] = round((first_text or end) - (first_any or t0), 2)
            stats["time_to_first_any_token_s"] = round((first_any or end) - t0, 2)
            stats["reasoning_tokens"] = details.get("reasoning_tokens")
        return Generation(text, stats, reasoning)


# ----------------------------------------------------------------------------
# Experiment log helpers
# ----------------------------------------------------------------------------

STAGES = ["parse", "embedder", "chunk", "index", "retrieve", "generate"]
DEPENDS_ON = {
    "parse": [],
    "embedder": [],
    "chunk": ["parse", "embedder"],
    "index": ["chunk"],
    "retrieve": ["index"],
    "generate": ["retrieve"],
}


def _dependents(stage: str) -> set[str]:
    found = set()
    for s, deps in DEPENDS_ON.items():
        if stage in deps:
            found |= {s} | _dependents(s)
    return found


def update_stage(metrics: dict, stage: str, values: dict) -> dict:
    """Record a stage's metrics and drop the stages built on it, which are now stale."""
    stale = _dependents(stage)
    new = {s: v for s, v in metrics.items() if s not in stale}
    new[stage] = values
    return new


def flatten(metrics: dict) -> dict:
    return {f"{s}.{k}": v for s in STAGES for k, v in metrics.get(s, {}).items()}
