"""
Retrieval optimization module (FAISS English dataset)
"""

import logging
import re
from typing import List, Dict, Any

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class RetrievalOptimizationModule:
    """Retrieval optimization module for hybrid search and filtering."""
    
    def __init__(self, vectorstore: FAISS, chunks: List[Document]):
        """
        Initialize retrieval module.

        Args:
            vectorstore: FAISS vector store
            chunks: Document chunk list
        """
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.setup_retrievers()

    def setup_retrievers(self):
        """Set up vector and BM25 retrievers."""
        logger.info("Setting up retrievers...")

        # Vector retriever
        self.vector_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        # BM25 retriever
        self.bm25_retriever = BM25Retriever.from_documents(
            self.chunks,
            k=5
        )



        logger.info("Retriever setup complete")
    
    def hybrid_search(self, query: str, top_k: int = 3) -> List[Document]:
        """
        Hybrid retrieval using vector + BM25 with RRF reranking.

        Args:
            query: Query text
            top_k: Number of results to return

        Returns:
            Retrieved document list
        """
        # Dish-name priority: if query implies a dish name, return chunks from that dish first
        dish_term = self._extract_dish_term(query)
        if dish_term:
            priority_chunks = self._dish_name_priority_chunks(dish_term, limit=top_k * 3)
            if priority_chunks:
                return priority_chunks[:top_k]

        # Title match boost (exact or token match on dish_name)
        title_matches = self._title_match_candidates(query, limit=top_k * 2)

        # Get vector and BM25 results
        vector_docs = self.vector_retriever.invoke(query)
        bm25_docs = self.bm25_retriever.invoke(query)

        # Apply RRF reranking
        reranked_docs = self._rrf_rerank(vector_docs, bm25_docs)
        # Merge title matches first, then reranked results (dedup by content hash)
        merged = []
        seen = set()
        for doc in title_matches + reranked_docs:
            doc_id = hash(doc.page_content)
            if doc_id in seen:
                continue
            seen.add(doc_id)
            merged.append(doc)
            if len(merged) >= top_k:
                break
        return merged

    def _extract_dish_term(self, query: str) -> str | None:
        """
        Extract a likely dish term from questions like:
        - How do I make X?
        - How to cook X?
        - Recipe for X
        - Steps/instructions for X
        """
        q = query.lower().strip()
        q = re.sub(r"[?!\\.]+", "", q)
        patterns = [
            r"^how do i make\s+(.+)$",
            r"^how to make\s+(.+)$",
            r"^how do i cook\s+(.+)$",
            r"^how to cook\s+(.+)$",
            r"^how do i prepare\s+(.+)$",
            r"^how to prepare\s+(.+)$",
            r"^recipe for\s+(.+)$",
            r"^recipe:\s+(.+)$",
            r"^list\s+(?:the\s+)?ingredients\s+for\s+(.+)$",
            r"^ingredients for\s+(.+)$",
            r"^ingredients in\s+(.+)$",
            r"^what ingredients are in\s+(.+)$",
            r"^what ingredients are in the\s+(.+)$",
            r"^steps for\s+(.+)$",
            r"^instructions for\s+(.+)$",
        ]
        for pat in patterns:
            m = re.match(pat, q)
            if m:
                term = m.group(1).strip()
                term = re.sub(r"^(a|an|the)\s+", "", term)
                term = re.sub(r"\s+recipe$", "", term)
                # Remove trailing clauses like "give step-by-step instructions"
                term = re.sub(r"\b(give|show|with|using|and)\b.*$", "", term).strip()
                term = re.sub(r"\b(step[- ]by[- ]step|steps?|instructions?|directions?)\b.*$", "", term).strip()
                term = re.sub(r"\bplease\b.*$", "", term).strip()
                return term or None
        return None

    def _dish_name_priority_chunks(self, term: str, limit: int = 5) -> List[Document]:
        """
        Return chunks whose dish_name contains the term (case-insensitive),
        ordered by dish name and chunk_index.
        """
        t = term.lower()
        matched = []
        for c in self.chunks:
            name = c.metadata.get("dish_name", "")
            if not name:
                continue
            if t in name.lower():
                matched.append(c)

        if not matched:
            return []

        matched.sort(key=lambda c: (c.metadata.get("dish_name", ""), c.metadata.get("chunk_index", 0)))
        seen = set()
        out = []
        for c in matched:
            cid = c.metadata.get("chunk_id") or hash(c.page_content)
            if cid in seen:
                continue
            seen.add(cid)
            out.append(c)
            if len(out) >= limit:
                break
        return out

    def _title_match_candidates(self, query: str, limit: int = 5) -> List[Document]:
        """
        Heuristic title match: if query contains dish name tokens, return matching chunks.
        """
        q = query.lower()
        matches = []
        seen = set()
        for doc in self.chunks:
            dish_name = doc.metadata.get("dish_name", "")
            if not dish_name:
                continue
            name = dish_name.lower()
            if name and name in q:
                doc_id = hash(doc.page_content)
                if doc_id not in seen:
                    seen.add(doc_id)
                    matches.append(doc)
                    if len(matches) >= limit:
                        break
                continue
            tokens = [t for t in re.split(r"[^a-z0-9]+", name) if len(t) >= 4]
            if tokens and any(t in q for t in tokens):
                doc_id = hash(doc.page_content)
                if doc_id not in seen:
                    seen.add(doc_id)
                    matches.append(doc)
                    if len(matches) >= limit:
                        break
        return matches
    
    def metadata_filtered_search(self, query: str, filters: Dict[str, Any], top_k: int = 5) -> List[Document]:
        """
        Retrieval with metadata filtering.

        Args:
            query: Query text
            filters: Metadata filter conditions
            top_k: Number of results to return

        Returns:
            Filtered document list
        """
        # Retrieve broader candidates first
        docs = self.hybrid_search(query, top_k * 3)
        
        # Apply metadata filters
        filtered_docs = []
        for doc in docs:
            match = True
            for key, value in filters.items():
                if key in doc.metadata:
                    if isinstance(value, list):
                        if doc.metadata[key] not in value:
                            match = False
                            break
                    else:
                        if doc.metadata[key] != value:
                            match = False
                            break
                else:
                    match = False
                    break
            
            if match:
                filtered_docs.append(doc)
                if len(filtered_docs) >= top_k:
                    break
        
        return filtered_docs

    def _rrf_rerank(self, vector_docs: List[Document], bm25_docs: List[Document], k: int = 60) -> List[Document]:
        """
        Rerank documents using RRF (Reciprocal Rank Fusion).

        Args:
            vector_docs: Vector retrieval results
            bm25_docs: BM25 retrieval results
            k: RRF smoothing parameter

        Returns:
            Reranked document list
        """
        doc_scores = {}
        doc_objects = {}

        # Compute RRF scores for vector retrieval results
        for rank, doc in enumerate(vector_docs):
            # Use content hash as unique identifier
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc

            # RRF formula: 1 / (k + rank)
            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score

            logger.debug(f"Vector retrieval - doc {rank+1}: RRF score = {rrf_score:.4f}")

        # Compute RRF scores for BM25 retrieval results
        for rank, doc in enumerate(bm25_docs):
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc

            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score

            logger.debug(f"BM25 retrieval - doc {rank+1}: RRF score = {rrf_score:.4f}")

        # Sort by final RRF score
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        # Build final ranked documents
        reranked_docs = []
        for doc_id, final_score in sorted_docs:
            if doc_id in doc_objects:
                doc = doc_objects[doc_id]
                # Attach score to metadata for debugging/inspection
                doc.metadata['rrf_score'] = final_score
                reranked_docs.append(doc)
                logger.debug(f"Final ranking - doc: {doc.page_content[:50]}... final RRF score: {final_score:.4f}")

        logger.info(
            f"RRF rerank complete: vector={len(vector_docs)} docs, BM25={len(bm25_docs)} docs, merged={len(reranked_docs)} docs"
        )

        return reranked_docs
