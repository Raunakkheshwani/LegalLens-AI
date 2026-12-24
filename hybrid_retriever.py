"""
Hybrid retrieval: combines vector search (semantic) with BM25 (keyword)
search, fused manually via Reciprocal Rank Fusion (RRF).

We implement RRF directly instead of relying on LangChain's
EnsembleRetriever, since its import path changed across LangChain's
1.0 restructuring — this keeps the fusion logic dependency-free
and fully under our control.
"""
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

import config
from rag_diagnostics import chunk_record
from time import perf_counter
from document_store import get_or_build_document_store


def reciprocal_rank_fusion(ranked_lists: list[list[Document]], k: int = 60, top_n: int = 4, diagnostics: dict | None = None) -> list[Document]:
    """
    Standard RRF: for each document, sum 1 / (k + rank) across every
    ranked list it appears in. Documents ranked highly by MULTIPLE
    retrievers naturally rise to the top of the fused result.
    k=60 is the constant from the original RRF paper — it dampens the
    influence of any single very-high rank, so score differences are
    driven more by cross-retriever agreement than by one lucky rank 1.
    """
    scores: dict[str, float] = {}
    doc_lookup: dict[str, Document] = {}

    for ranked_docs in ranked_lists:
        for rank, doc in enumerate(ranked_docs):
            key = doc.page_content  # use content as the dedup key
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            doc_lookup[key] = doc

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    if diagnostics is not None:
        diagnostics["rrf_k"] = k
        diagnostics["fused_results"] = [
            chunk_record(
                doc_lookup[key], rank,
                rrf_score=score,
                vector_ranks=[i for i, doc in enumerate(ranked_lists[0], 1) if doc.page_content == key] if ranked_lists else [],
                bm25_ranks=[i for i, doc in enumerate(ranked_lists[1], 1) if doc.page_content == key] if len(ranked_lists) > 1 else [],
            )
            for rank, (key, score) in enumerate(fused[:top_n], 1)
        ]
    return [doc_lookup[key] for key, _ in fused[:top_n]]


def get_hybrid_retriever_docs(
    path: str,
    query: str,
    k: int = None,
    candidate_k: int = 10,
    vectordb=None,
    doc_id: str | None = None,
    diagnostics: dict | None = None,
) -> tuple[list, str]:
    """
    Returns (fused_top_k_docs, document_id) for a single query.
    Runs vector search and BM25 search independently, then fuses
    their rankings with RRF.
    """
    k = k or config.TOP_K
    if vectordb is None or doc_id is None:
        vectordb, doc_id = get_or_build_document_store(path)

    # Pull the exact chunks already stored for this document, so BM25
    # indexes the SAME chunks as the vector store.
    raw = vectordb.get(include=["documents", "metadatas"])
    all_docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(raw["documents"], raw["metadatas"])
    ]

    vector_start = perf_counter()
    vector_results = vectordb.as_retriever(search_kwargs={"k": candidate_k}).invoke(query)

    vector_ms = round((perf_counter() - vector_start) * 1000, 2)
    bm25_start = perf_counter()
    bm25 = BM25Retriever.from_documents(all_docs)
    bm25.k = candidate_k
    bm25_results = bm25.invoke(query)
    bm25_ms = round((perf_counter() - bm25_start) * 1000, 2)

    ## debug area inserrted for checking
    print(f"\n[DEBUG] Vector top-{candidate_k} previews:")
    for i, d in enumerate(vector_results, 1):
        print(f"  {i}. {d.page_content[:80]}")

    print(f"\n[DEBUG] BM25 top-{candidate_k} previews:")
    for i, d in enumerate(bm25_results, 1):
        print(f"  {i}. {d.page_content[:80]}")

##-----------------------------------------------------------------------
    if diagnostics is not None:
        diagnostics.update({
            "strategy": "hybrid",
            "candidate_k": candidate_k,
            "top_k": k,
            "vector_results": [chunk_record(doc, i) for i, doc in enumerate(vector_results, 1)],
            "bm25_results": [chunk_record(doc, i) for i, doc in enumerate(bm25_results, 1)],
            "vector_ms": vector_ms,
            "bm25_ms": bm25_ms,
        })
    fusion_start = perf_counter()
    fused = reciprocal_rank_fusion([vector_results, bm25_results], top_n=k, diagnostics=diagnostics)
    if diagnostics is not None:
        diagnostics["fusion_ms_with_trace"] = round((perf_counter() - fusion_start) * 1000, 2)
    return fused, doc_id


class HybridRetrieverWrapper:
    """Thin wrapper so this can be used with `.invoke(query)`,
    matching the interface graph.py already expects from retriever objects."""
    def __init__(self, path: str, k: int = None, vectordb=None, doc_id: str | None = None):
        self.path = path
        self.k = k
        self.vectordb = vectordb
        self.doc_id = doc_id
        self.last_diagnostics = {}

    def invoke(self, query: str) -> list[Document]:
        self.last_diagnostics = {}
        docs, _ = get_hybrid_retriever_docs(
            self.path, query, k=self.k, vectordb=self.vectordb, doc_id=self.doc_id,
            diagnostics=self.last_diagnostics,
        )
        return docs


def get_hybrid_retriever_for_file(path: str, k: int = None):
    vectordb, doc_id = get_or_build_document_store(path)
    return HybridRetrieverWrapper(path, k=k, vectordb=vectordb, doc_id=doc_id), doc_id


if __name__ == "__main__":
    retriever, doc_id = get_hybrid_retriever_for_file(
        "data/raw_contracts/Rent Agreement Km 51 104.pdf"
    )
    for query in ["what is the monthly rent", "what is the security deposit amount"]:
        results = retriever.invoke(query)
        print(f"\nQuery: {query} (doc_id={doc_id})\n")
        for i, doc in enumerate(results, 1):
            print(f"--- Chunk {i} ---")
            print(doc.page_content[:200])
            print()
