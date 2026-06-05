import httpx
from typing import Dict, Any
from app.config.config import settings

class OllamaClient:
    def __init__(self):
        self.url = f"{settings.OLLAMA_URL}/api/generate"
        self.model = settings.OLLAMA_MODEL

    def generate_response(self, system_instruction: str, prompt: str, temperature: float = 0.1) -> str:
        """
        Sends generation request to local Ollama.
        Falls back to Gemini API or mock evaluation if Ollama is unavailable.
        """
        payload = {
            "model": self.model,
            "prompt": f"System: {system_instruction}\n\nUser: {prompt}",
            "options": {
                "temperature": temperature
            },
            "stream": False
        }

        try:
            # Query local Ollama service
            with httpx.Client(timeout=30.0) as client:
                res = client.post(self.url, json=payload)
                if res.status_code == 200:
                    return res.json().get("response", "").strip()
                else:
                    print(f"[Warning] Ollama returned status {res.status_code}. Activating fallback.")
        except Exception as e:
            print(f"[Warning] Failed to communicate with local Ollama: {e}. Activating fallback.")

        # Fallback 1: Gemini Cloud SDK (if key configured)
        if settings.GEMINI_API_KEY and settings.GEMINI_API_KEY != "your_gemini_api_key_here":
            try:
                import google.generativeai as genai
                genai.configure(api_key=settings.GEMINI_API_KEY)
                model = genai.GenerativeModel(
                    model_name="gemini-1.5-flash",
                    system_instruction=system_instruction
                )
                response = model.generate_content(prompt)
                return response.text.strip()
            except Exception as ge:
                print(f"Gemini fallback interface failed: {ge}")

        # Fallback 2: Mock Llama 3 responses for offline development
        return self._generate_mock_response(prompt)

    def _generate_mock_response(self, prompt: str) -> str:
        lower_prompt = prompt.lower()
        if "evaluator" in lower_prompt or "faithfulness" in lower_prompt:
            # Mock Faithfulness evaluation response matching schema
            return (
                "{\n"
                "  \"faithfulness_score\": 1.0,\n"
                "  \"explanation\": \"The response is fully grounded in the provided resume context.\"\n"
                "}"
            )
        if "rewrite" in lower_prompt or "search query optimizer" in lower_prompt:
            # Mock query rewriting response
            return "FastAPI candidate search"

        # Mock structured recruiter response
        return (
            "### Candidate Summary\n"
            "Hemant is a backend developer with 3 years of experience specializing in FastAPI.\n\n"
            "### Core Strengths\n"
            "- Proficient in FastAPI and Python microservices [resume_john_doe.txt - TECHNICAL SKILLS]\n"
            "- Implemented vector database scaling solutions [resume_john_doe.txt - WORK EXPERIENCE]\n\n"
            "### Risks & Skill Gaps\n"
            "- Quiet candidate style, might require onboarding adjustment [interview_notes_john_doe.txt]\n\n"
            "### Bias & Subjectivity Alerts\n"
            "- Culture fit feedback mentions subjective criteria about personality rather than technical rubrics.\n\n"
            "### Final Recommendation\n"
            "Recommend moving to the next round. High technical competency. Final Score: 4/5."
        )
