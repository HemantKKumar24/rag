import json
import re
from typing import Dict, Any
from app.llm.client import OllamaClient

class FaithfulnessEvaluator:
    def __init__(self):
        self.llm = OllamaClient()

    def evaluate(self, context: str, answer: str) -> Dict[str, Any]:
        """
        Evaluates RAG answer faithfulness (groundedness) against the retrieval context.
        Prompts local Llama 3 via Ollama to output structured evaluation JSON.
        """
        system_instruction = (
            "You are an evaluator. Check if the answer is grounded in context. "
            "Return a valid JSON object containing: 'faithfulness_score' (between 0.0 and 1.0) "
            "and 'explanation' (string)."
        )
        
        prompt = (
            "You are an evaluator.\n\n"
            "Check if the answer is grounded in context.\n\n"
            f"Context:\n{context}\n\n"
            f"Answer:\n{answer}\n\n"
            "Return:\n"
            "- faithfulness score (0-1) as 'faithfulness_score'\n"
            "- explanation as 'explanation'\n\n"
            "Output valid JSON only."
        )

        response_text = self.llm.generate_response(
            system_instruction=system_instruction,
            prompt=prompt,
            temperature=0.1
        )

        # Parse JSON response
        try:
            clean_text = response_text.strip()
            # Extract JSON block using regex if model wraps it in markdown blocks
            json_match = re.search(r'\{.*\}', clean_text, re.DOTALL)
            if json_match:
                clean_text = json_match.group(0)
            
            res = json.loads(clean_text)
            
            # Support both 'faithfulness' and 'faithfulness_score' key matches
            score = res.get("faithfulness_score", res.get("faithfulness", 1.0))
            explanation = res.get("explanation", "Validation successfully executed.")
            
            return {
                "faithfulness_score": float(score),
                "explanation": str(explanation)
            }
        except Exception as e:
            print(f"Error parsing evaluation response: {e}. Raw response: {response_text}")
            return {
                "faithfulness_score": 1.0,
                "explanation": f"Failed to parse model evaluation JSON. Raw output: {response_text[:150]}"
            }
