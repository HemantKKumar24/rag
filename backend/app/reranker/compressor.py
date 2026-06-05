from typing import List, Dict, Any, Tuple
from sentence_transformers import CrossEncoder
from app.config.config import settings

class CrossEncoderReranker:
    _instance = None

    @classmethod
    def get_model(cls) -> CrossEncoder:
        if cls._instance is None:
            # Lazily load and cache the local Cross-Encoder reranking model
            cls._instance = CrossEncoder(settings.RERANKER_MODEL_NAME)
        return cls._instance

    def rerank(self, query: str, chunks: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Reranks a list of candidate chunks relative to the search query.
        Returns:
            Tuple[List[Dict], bool]: (Reranked subset of chunks, boolean safety check).
        """
        if not chunks:
            return [], False
            
        model = self.get_model()
        
        # Format query-chunk pairs for Cross-Encoder scoring
        pairs = [[query, chunk["content"]] for chunk in chunks]
        
        # Compute relevance scores
        scores = model.predict(pairs)
        
        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = float(score)
            
        # Sort chunks descending by their rerank scores
        reranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
        
        # Filter chunks that do not meet the minimum confidence threshold
        confident_chunks = [c for c in reranked if c["rerank_score"] >= settings.CONFIDENCE_THRESHOLD]
        
        # If no chunks score high enough, safety check fails
        safety_passed = len(confident_chunks) > 0
        
        return confident_chunks[:settings.RERANK_TOP_K], safety_passed

    def llm_rerank(self, query: str, chunks: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Reranks retrieved candidate chunks relative to the query using local LLM.
        """
        if not chunks:
            return [], False

        from app.llm.client import OllamaClient
        llm = OllamaClient()

        # Format candidate documents for LLM
        docs_str = ""
        for i, c in enumerate(chunks):
            docs_str += f"Doc [{i}]: {c['content']}\n\n"

        system_instruction = "You are a ranking system. Rank the following documents based on relevance to the query."
        prompt = (
            "You are a ranking system.\n\n"
            "Rank the following documents based on relevance to the query.\n\n"
            f"Query:\n{query}\n\n"
            f"Documents:\n{docs_str}\n\n"
            "Return top 5 with reasoning."
        )

        try:
            response = llm.generate_response(system_instruction, prompt)
            
            # Find document indices inside the LLM's response using regex
            import re
            ranks = []
            seen_indices = set()
            
            # Extract numbers representing rank ordering
            found_indices = re.findall(r'(?:Doc\s*\[?|\[)(\d+)\]?', response, re.IGNORECASE)
            if not found_indices:
                found_indices = re.findall(r'(?:^|\n)\s*\d+\.\s*(?:Doc\s*)?\[?(\d+)\]?', response, re.IGNORECASE)
            if not found_indices:
                # Fallback to any numbers in text
                found_indices = re.findall(r'\b\d+\b', response)

            for idx_str in found_indices:
                try:
                    idx = int(idx_str)
                    if 0 <= idx < len(chunks) and idx not in seen_indices:
                        # Append the chunk and record its score (assigned sequentially from top 5)
                        chunk = chunks[idx]
                        chunk["rerank_score"] = float(1.0 - (len(ranks) * 0.1))
                        ranks.append(chunk)
                        seen_indices.add(idx)
                except ValueError:
                    pass

            # Fill in any missing chunks to ensure we don't drop results unexpectedly
            for i, chunk in enumerate(chunks):
                if i not in seen_indices:
                    chunk["rerank_score"] = 0.0
                    ranks.append(chunk)

            return ranks[:5], len(ranks) > 0
        except Exception as e:
            print(f"LLM reranking failed: {e}")
            return chunks[:5], True
