import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ClientError
from app.config import settings

load_dotenv()

class LLMClient:
    def __init__(self):
        self.api_key = settings.GEMINI_API_KEY
        self.client = genai.Client(api_key=self.api_key)
        self.model = settings.GEMINI_MODEL

    def generate(self, prompt: str, max_tokens: int = 512, thinking_budget: int = 0):
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    max_output_tokens=max_tokens,
                    thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget)
                )
            )
        except ClientError as e:
            raise RuntimeError(f"LLM error: {e.message}")

        if response is None or response.usage_metadata is None:
            raise RuntimeError("Malformed LLM response")

        return {
            "text": response.text,
            "prompt_tokens": response.usage_metadata.prompt_token_count,
            "response_tokens": response.usage_metadata.candidates_token_count,
        }

# convenience factory
def get_llm_client() -> LLMClient:
    return LLMClient()
