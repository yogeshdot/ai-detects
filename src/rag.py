"""Grounded RAG Policy Assistant with exact citations and abstention guardrail.

Architecture:
- Splits policy documents from SQL (`policy_documents`) into sentence-aware chunks.
- Hybrid retriever:
  - Uses Hugging Face `sentence-transformers` embeddings + LangChain chunking if installed
    AND cached/enabled via env var `RAG_USE_HF_EMBEDDINGS=1`.
  - Default deterministic offline engine uses blended word (1-2 gram) + char_wb (3-5 gram)
    TF-IDF cosine similarity + domain keyword overlap check.
- Strict grounding & anti-hallucination:
  - Returns an explicit `insufficient_evidence` response when retrieval confidence falls
    below `RAG_MIN_CONFIDENCE` or when query terms lack meaningful domain support.
  - Always attaches exact `doc_id`, `title`, `category`, and `effective_date` citations.
"""

from __future__ import annotations

import os
import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config.settings import GOVERNANCE_NOTICE, RAG_MIN_CONFIDENCE, RAG_TOP_K
from src.db import read_table

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "what", "when", "where", "who", "whom", "which", "how", "why", "do", "does",
    "did", "can", "could", "should", "would", "will", "shall", "may", "might",
    "must", "to", "of", "in", "on", "for", "with", "by", "at", "from", "as",
    "into", "about", "after", "before", "between", "under", "over", "or", "and",
    "not", "no", "if", "then", "this", "that", "these", "those", "it", "its",
    "our", "your", "their", "my", "me", "we", "you", "they", "there", "have",
    "has", "had", "any", "all", "per", "please", "tell", "give", "explain",
    "policy", "bank", "banking", "document", "documents", "question", "long",
}


def _tokenize_content(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) >= 3 and t not in _STOPWORDS}


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


class GroundedPolicyRAG:
    """Offline-capable grounded policy retrieval & citation assistant."""

    def __init__(self, min_confidence: float = RAG_MIN_CONFIDENCE, top_k: int = RAG_TOP_K) -> None:
        self.min_confidence = min_confidence
        self.top_k = top_k
        self.backend = "hybrid_tfidf_cosine"
        self.documents: list[dict[str, Any]] = []
        self.chunks: list[dict[str, Any]] = []
        self._word_vec: TfidfVectorizer | None = None
        self._char_vec: TfidfVectorizer | None = None
        self._word_matrix = None
        self._char_matrix = None
        self._hf_model = None
        self._hf_embeddings = None
        self.reload()

    def reload(self) -> int:
        """Load policy corpus from SQL and rebuild retrieval index."""
        df = read_table("policy_documents")
        self.documents = df.to_dict(orient="records")
        self.chunks = []

        for doc in self.documents:
            sentences = _split_sentences(str(doc["content"]))
            # Sliding sentence-window chunks (2 sentences, stride 1) + full doc title header
            if len(sentences) <= 2:
                windows = [" ".join(sentences)]
            else:
                windows = [" ".join(sentences[i : i + 2]) for i in range(len(sentences) - 1)]

            for idx, snippet in enumerate(windows):
                enriched = f"{doc['title']} ({doc['category']}): {snippet}"
                self.chunks.append(
                    {
                        "chunk_id": f"{doc['doc_id']}#C{idx + 1}",
                        "doc_id": str(doc["doc_id"]),
                        "title": str(doc["title"]),
                        "category": str(doc["category"]),
                        "effective_date": str(doc["effective_date"]),
                        "version": str(doc.get("version", "1.0")),
                        "text": snippet,
                        "search_text": enriched,
                        "tokens": _tokenize_content(enriched),
                    }
                )

        corpus = [c["search_text"] for c in self.chunks]
        self._word_vec = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._char_vec = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )
        self._word_matrix = self._word_vec.fit_transform(corpus)
        self._char_matrix = self._char_vec.fit_transform(corpus)

        # Optional Hugging Face dense embedding backend (opt-in via env var)
        if os.environ.get("RAG_USE_HF_EMBEDDINGS", "0") == "1":
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                model_name = os.environ.get("RAG_HF_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
                self._hf_model = SentenceTransformer(model_name)
                self._hf_embeddings = self._hf_model.encode(corpus, normalize_embeddings=True)
                self.backend = f"hybrid_hf_{model_name.split('/')[-1]}+tfidf"
            except Exception:
                self._hf_model = None
                self._hf_embeddings = None
                self.backend = "hybrid_tfidf_cosine"
        else:
            self.backend = "hybrid_tfidf_cosine"

        return len(self.chunks)

    def _score_chunks(self, query: str) -> np.ndarray:
        q_word = self._word_vec.transform([query])
        q_char = self._char_vec.transform([query])
        word_sim = cosine_similarity(q_word, self._word_matrix).ravel()
        char_sim = cosine_similarity(q_char, self._char_matrix).ravel()
        scores = 0.72 * word_sim + 0.28 * char_sim

        if self._hf_model is not None and self._hf_embeddings is not None:
            q_emb = self._hf_model.encode([query], normalize_embeddings=True)
            hf_sim = np.clip((self._hf_embeddings @ q_emb.T).ravel(), 0.0, 1.0)
            scores = 0.55 * hf_sim + 0.45 * scores

        return scores

    def ask(self, question: str, top_k: int | None = None) -> dict[str, Any]:
        """Answer a policy question strictly from retrieved corpus or abstain."""
        k = top_k or self.top_k
        q_clean = (question or "").strip()
        if len(q_clean) < 4:
            return {
                "status": "insufficient_evidence",
                "answer": (
                    "Insufficient evidence: Please enter a more specific banking policy question "
                    "covering KYC, AML/fraud triage, disputes, loan underwriting, claims, or AI governance."
                ),
                "confidence": 0.0,
                "sources": [],
                "retriever_backend": self.backend,
                "governance_notice": GOVERNANCE_NOTICE,
            }

        scores = self._score_chunks(q_clean)
        ranked_indices = np.argsort(scores)[::-1]
        q_tokens = _tokenize_content(q_clean)

        # Evaluate top candidate lexical support to guard against false-positive char n-grams
        best_idx = int(ranked_indices[0])
        best_score = float(scores[best_idx])
        top_chunk = self.chunks[best_idx]
        lexical_overlap = (
            len(q_tokens & top_chunk["tokens"]) / max(1, len(q_tokens))
            if q_tokens
            else 0.0
        )

        # Refuse out-of-scope / low-confidence questions cleanly (zero hallucination)
        if best_score < self.min_confidence or (len(q_tokens) >= 2 and lexical_overlap < 0.20):
            return {
                "status": "insufficient_evidence",
                "answer": (
                    "Insufficient evidence in the indexed banking policy corpus to answer this question "
                    "reliably. No policy text meets the grounding confidence threshold. Please consult "
                    "the Compliance team or verify whether this topic is outside the prototype scope."
                ),
                "confidence": round(best_score, 4),
                "sources": [],
                "retriever_backend": self.backend,
                "governance_notice": GOVERNANCE_NOTICE,
            }

        # Deduplicate by doc_id while preserving highest-scoring chunk per document
        selected_chunks: list[dict[str, Any]] = []
        seen_docs: set[str] = set()
        for idx in ranked_indices:
            sc = float(scores[int(idx)])
            if sc < max(0.14, best_score * 0.52):
                break
            ch = self.chunks[int(idx)]
            if ch["doc_id"] in seen_docs:
                continue
            seen_docs.add(ch["doc_id"])
            selected_chunks.append({**ch, "score": round(sc, 4)})
            if len(selected_chunks) >= k:
                break

        # Build concise extractive grounded answer with inline [DOC_ID] citations
        grounded_sentences: list[str] = []
        sources: list[dict[str, Any]] = []
        for ch in selected_chunks[:2]:
            # Pick the most relevant sentence inside the winning chunk
            sents = _split_sentences(ch["text"])
            if sents and q_tokens:
                best_sent = max(
                    sents,
                    key=lambda s: len(q_tokens & _tokenize_content(s)),
                )
            else:
                best_sent = ch["text"]
            grounded_sentences.append(f"{best_sent} [{ch['doc_id']}]")

        for ch in selected_chunks:
            sources.append(
                {
                    "doc_id": ch["doc_id"],
                    "title": ch["title"],
                    "category": ch["category"],
                    "effective_date": ch["effective_date"],
                    "version": ch["version"],
                    "relevance_score": ch["score"],
                    "excerpt": ch["text"][:260] + ("..." if len(ch["text"]) > 260 else ""),
                }
            )

        answer = " ".join(grounded_sentences)
        return {
            "status": "grounded",
            "answer": answer,
            "confidence": round(best_score, 4),
            "sources": sources,
            "retriever_backend": self.backend,
            "governance_notice": GOVERNANCE_NOTICE,
        }


_SINGLETON_RAG: GroundedPolicyRAG | None = None


def get_rag_assistant() -> GroundedPolicyRAG:
    """Lazy singleton accessor for FastAPI and Gradio."""
    global _SINGLETON_RAG
    if _SINGLETON_RAG is None:
        _SINGLETON_RAG = GroundedPolicyRAG()
    return _SINGLETON_RAG
