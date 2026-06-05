import re
from typing import List, Dict, Any, Optional
from app.vectorstore.connection import VectorStoreConnection
from app.embedding.embedder import Embedder
from app.llm.client import OllamaClient

class HybridRetriever:
    def __init__(self, db_conn: VectorStoreConnection, embedder: Embedder):
        self.db = db_conn
        self.embedder = embedder
        self.llm = OllamaClient()

    def rewrite_query(self, query: str) -> str:
        """
        Uses Llama 3 / Ollama to optimize user search query terms for semantic vector matching.
        """
        system_instruction = "You are a search query optimizer. Rewrite the user query to improve semantic search."
        prompt = f"User Query:\n{query}\n\nReturn only improved query."
        try:
            rewritten = self.llm.generate_response(system_instruction, prompt)
            # Remove any leading/trailing quotes or helper chat preambles
            cleaned_query = rewritten.strip().strip('"').strip("'").split('\n')[0]
            return cleaned_query if cleaned_query else query
        except Exception:
            return query

    def _calculate_keyword_score(self, text: str, query: str) -> float:
        """
        Computes a term frequency (TF) keyword match score in Python.
        Helps boost exact matches for tech keywords (e.g. 'FastAPI', 'Redis').
        """
        query_words = re.findall(r'\w+', query.lower())
        if not query_words:
            return 0.0
            
        text_lower = text.lower()
        score = 0.0
        for word in query_words:
            count = text_lower.count(word)
            if count > 0:
                # Log-style scaling for word counts
                score += 1.0 + (count / (count + 2.0))
        return score / len(query_words)

    def retrieve(self, query: str, limit: int = 20, filter_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        RAG Retrieval flow:
        Rewrite Query -> Embed -> Milvus Vector Search with Filter -> Blend Keyword & Vector Scores.
        """
        # Step 1: Rewrite Query
        rewritten_query = self.rewrite_query(query)
        
        # Step 2: Embed Rewritten Query
        query_vector = self.embedder.embed_text(rewritten_query)

        # Step 3: Build Metadata Filter Expression for Milvus (e.g., "experience > 2 and doc_type == 'resume'")
        filter_expr = None
        if filter_dict:
            exprs = []
            for key, val in filter_dict.items():
                if key == "experience":
                    try:
                        exprs.append(f"experience > {float(val)}")
                    except Exception:
                        pass
                elif key == "doc_type" and isinstance(val, str):
                    exprs.append(f"doc_type == '{val}'")
                elif key == "candidate_id" and isinstance(val, str):
                    exprs.append(f"candidate_id == '{val}'")
            if exprs:
                filter_expr = " and ".join(exprs)

        # Step 4: Query Milvus
        vector_results = self.db.search(query_vector, limit=limit, filter_expr=filter_expr)

        # Step 5: Blend scores (Hybrid Search Fusion)
        hybrid_results = []
        for hit in vector_results:
            text = hit["content"]
            keyword_score = self._calculate_keyword_score(text, rewritten_query)
            
            # Combine semantic vector distance and keyword count score
            vector_score = hit["score"]
            hit["vector_score"] = vector_score
            hit["keyword_score"] = keyword_score
            hit["score"] = vector_score + keyword_score
            hybrid_results.append(hit)

        # Sort by final fused score descending
        hybrid_results = sorted(hybrid_results, key=lambda x: x["score"], reverse=True)
        return hybrid_results
