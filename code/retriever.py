import os
from pathlib import Path
from rank_bm25 import BM25Okapi

try:
    import numpy as np
    from sentence_transformers import SentenceTransformer
except Exception:
    np = None
    SentenceTransformer = None


def chunk_text(text, max_words=150):
    """Simple chunking by paragraphs, merging small paragraphs."""
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = []
    current_length = 0
    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        words = p.split()
        if current_length + len(words) > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = words
            current_length = len(words)
        else:
            current_chunk.extend(words)
            current_length += len(words)
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


class Retriever:
    """Hybrid Retriever: BM25 lexical + optional semantic embeddings.

    If `sentence-transformers` is available the retriever computes doc
    embeddings and combines BM25 scores with cosine similarity.
    """

    def __init__(self, data_dir="data", semantic_weight=0.6):
        self.data_dir = Path(data_dir)
        self.documents = {
            "hackerrank": [],
            "claude": [],
            "visa": [],
            "none": []  # Global
        }
        self.indexes = {}
        self.embeddings = {}      # comp -> np.array([d_emb])
        self.doc_norms = {}       # comp -> norms
        self.semantic_weight = float(semantic_weight)

        # Load semantic model if available
        self.embed_model = None
        if SentenceTransformer is not None:
            try:
                self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception:
                self.embed_model = None

        self._load_corpus()
        self._build_indexes()

    def _load_corpus(self):
        for md_file in self.data_dir.rglob("*.md"):
            try:
                with open(md_file, "r", encoding="utf-8") as f:
                    content = f.read()
            except Exception:
                continue

            parts = md_file.relative_to(self.data_dir).parts
            if len(parts) > 0:
                company_folder = parts[0].lower()
            else:
                continue

            company = company_folder if company_folder in ["hackerrank", "claude", "visa"] else "none"

            chunks = chunk_text(content)
            for chunk in chunks:
                doc = {"text": chunk, "source": str(md_file)}
                if company != "none":
                    self.documents[company].append(doc)
                self.documents["none"].append(doc)

    def _build_indexes(self):
        for comp, docs in self.documents.items():
            if not docs:
                self.indexes[comp] = None
                self.embeddings[comp] = None
                self.doc_norms[comp] = None
                continue

            tokenized_corpus = [doc["text"].lower().split() for doc in docs]
            self.indexes[comp] = BM25Okapi(tokenized_corpus)

            if self.embed_model is not None and np is not None:
                try:
                    texts = [doc["text"] for doc in docs]
                    embs = self.embed_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
                    if isinstance(embs, list):
                        embs = np.array(embs)
                    self.embeddings[comp] = embs
                    norms = np.linalg.norm(embs, axis=1)
                    norms[norms == 0] = 1e-8
                    self.doc_norms[comp] = norms
                except Exception:
                    self.embeddings[comp] = None
                    self.doc_norms[comp] = None
            else:
                self.embeddings[comp] = None
                self.doc_norms[comp] = None

    def retrieve(self, query, company, top_k=5):
        comp_key = str(company).lower().strip()
        if comp_key not in ["hackerrank", "claude", "visa"]:
            comp_key = "none"

        index = self.indexes.get(comp_key)
        docs = self.documents.get(comp_key)

        if not index or not docs:
            index = self.indexes.get("none")
            docs = self.documents.get("none")

        if not index or not docs:
            return []

        tokenized_query = query.lower().split()

        try:
            bm25_scores = index.get_scores(tokenized_query)
        except Exception:
            bm25_scores = None

        semantic_scores = None
        if self.embed_model is not None and self.embeddings.get(comp_key) is not None and np is not None:
            try:
                q_emb = self.embed_model.encode([query], convert_to_numpy=True, show_progress_bar=False)
                if q_emb.ndim > 1:
                    q_emb = q_emb[0]
                q_norm = np.linalg.norm(q_emb)
                if q_norm == 0:
                    q_norm = 1e-8
                doc_embs = self.embeddings[comp_key]
                doc_norms = self.doc_norms[comp_key]
                sims = (doc_embs @ q_emb) / (doc_norms * q_norm)
                semantic_scores = np.clip((sims + 1.0) / 2.0, 0.0, 1.0)
            except Exception:
                semantic_scores = None

        if semantic_scores is None or bm25_scores is None:
            return index.get_top_n(tokenized_query, docs, n=top_k)

        bs = np.array(bm25_scores, dtype=float)
        if bs.max() - bs.min() > 1e-12:
            bm25_norm = (bs - bs.min()) / (bs.max() - bs.min())
        else:
            bm25_norm = np.zeros_like(bs)

        alpha = float(self.semantic_weight)
        combined = alpha * semantic_scores + (1.0 - alpha) * bm25_norm

        top_idx = np.argsort(-combined)[:top_k]
        top_docs = [docs[i] for i in top_idx]
        return top_docs
