"""Generation integration module."""

import logging
import os
import re
import time
from typing import List

from openai import OpenAI
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class GenerationIntegrationModule:
    """Answer generation module."""

    def __init__(self, model_name: str = "deepseek-chat", temperature: float = 0.1, max_tokens: int = 2048):
        """Initialize generation module."""
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Initialize OpenAI-compatible client.
        # Support multiple common env var names for API key.
        api_key_candidates = ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY")
        api_key_var = next((name for name in api_key_candidates if os.getenv(name)), None)
        api_key = os.getenv(api_key_var) if api_key_var else None
        if not api_key:
            raise ValueError(
                "Missing API key. Set one of: DEEPSEEK_API_KEY, OPENAI_API_KEY, or LLM_API_KEY "
                "in a project-local .env file."
            )

        # Allow override via env, default to DeepSeek API base.
        base_url = (
            os.getenv("DEEPSEEK_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or "https://api.deepseek.com"
        )
        
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )

        logger.info(f"Generation module initialized, model: {model_name}, api_key_var: {api_key_var}")

    def generate_adaptive_answer(self, question: str, documents: List[Document]) -> str:
        """Generate one adaptive answer for different query types."""
        context = self._build_context(documents)
        prompt = self._build_prompt(question, context)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"LightRAG answer generation failed: {e}")
            return f"Sorry, an error occurred while generating the answer: {str(e)}"
    
    def generate_adaptive_answer_stream(self, question: str, documents: List[Document], max_retries: int = 3):
        """Stream adaptive answer generation with retries."""
        context = self._build_context(documents)
        prompt = self._build_prompt(question, context)
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    stream=True,
                    timeout=60  # Extended timeout
                )
                
                if attempt == 0:
                    print("Starting streaming answer generation...\n")
                else:
                    print(f"Streaming attempt {attempt + 1}...\n")
                
                full_response = ""
                for chunk in response:
                    if chunk.choices[0].delta.content:
                        content = chunk.choices[0].delta.content
                        full_response += content
                        yield content  # Yield streamed content
                
                # Exit retry loop on successful completion
                return
                
            except Exception as e:
                logger.warning(f"Streaming generation attempt {attempt + 1} failed: {e}")
                
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 2  # Exponential backoff
                    print(f"⚠️ Connection interrupted. Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
                else:
                    # All retries failed; use non-stream fallback
                    logger.error("Streaming generation failed completely, trying non-stream fallback")
                    print("⚠️ Streaming failed. Falling back to standard mode...")
                    
                    try:
                        fallback_response = self.generate_adaptive_answer(question, documents)
                        yield fallback_response
                        return
                    except Exception as fallback_error:
                        logger.error(f"Fallback generation also failed: {fallback_error}")
                        error_msg = f"Sorry, a network error occurred. Please try again later. Error: {str(e)}"
                        yield error_msg
                        return 

    def _build_context(self, documents: List[Document]) -> str:
        """Build merged context text from retrieved documents."""
        context_parts = []

        for doc in documents:
            content = doc.page_content.strip()
            if not content:
                continue

            level = doc.metadata.get("retrieval_level", "")
            if level:
                context_parts.append(f"[{level.upper()}] {content}")
            else:
                context_parts.append(content)

        return "\n\n".join(context_parts)

    def _build_prompt(self, question: str, context: str) -> str:
        """Build a task-adaptive prompt with stronger formatting constraints."""
        pantry_instruction = ""
        if self._is_pantry_query(question):
            pantry_instruction = (
                "- This is a pantry query. Use ONLY explicit pantry-match evidence in context.\n"
                "- Treat the Pantry Match block as authoritative for each dish:\n"
                "  Match type, Matched pantry ingredients, and Missing pantry ingredients are ground truth.\n"
                "- Classify a dish as using BOTH ingredients only when context shows:\n"
                "  Match type: all_terms OR Missing pantry ingredients: None.\n"
                "- If a dish has any Missing pantry ingredients, do NOT describe it as a both-ingredient match.\n"
                "- If a dish is placed in an ingredient-A-only or ingredient-B-only section, do NOT later say the user already has the missing ingredient.\n"
                "- If no dish matches both, DO NOT force a 'both' section. Go directly to single-ingredient matches.\n"
                "- Include only sections that have at least one dish:\n"
                "  1) Dishes using both ingredients\n"
                "  2) Dishes using ingredient A only\n"
                "  3) Dishes using ingredient B only\n"
                "- Do NOT add a 'dishes using neither ingredient' section.\n"
                "- Avoid count claims such as 'you have two recipes' unless the number exactly matches the dishes you list.\n"
                "- For each dish, briefly mention missing key ingredients when useful.\n"
            )

        detail_instruction = ""
        if self._is_detailed_recipe_query(question):
            detail_instruction = (
                "- This is a detailed single-dish cooking query.\n"
                "- Use EXACTLY this markdown structure and keep all sections:\n"
                "  ## 🥘 Dish Overview\n"
                "  ## 🛒 Ingredients\n"
                "  ## 👨‍🍳 Steps\n"
                "  ## 💡 Tips\n"
                "- Ingredients section is mandatory.\n"
                "- Include ALL ingredients and quantities available in context.\n"
                "- If quantity is missing for an ingredient, write '(amount not specified)'.\n"
                "- Steps must be complete, ordered, and actionable.\n"
                "- If no tips are provided in context, include one bullet: 'No additional tips available from the provided recipe context.'\n"
                "- Do not invent ingredients, amounts, or steps not present in context.\n"
            )

        prompt = f"""
        You are a professional cooking assistant. Answer the user's question using ONLY the information below.
        Respond in English unless the user explicitly asks for another language.

        Retrieved information:
        {context}

        User question: {question}

        Provide an accurate, practical response. Depending on the question:
        - If the user asks for multiple dishes, return a clear list.
        - If the user asks for cooking guidance on a specific dish, provide a complete recipe answer.
        - If the user asks a general question, provide a concise summary.
        {detail_instruction}
        {pantry_instruction}

        Answer:
        """

        return prompt

    def _is_pantry_query(self, question: str) -> bool:
        q = " ".join((question or "").lower().split())
        if not q:
            return False
        patterns = [
            r"\b(?:if\s+)?i\s+have\b.+\b(?:what|which)\b.+\b(?:cook|make|dish|dishes|recipe|recipes)\b",
            r"\bi\s+only\s+have\b.+\b(?:cook|make|dish|dishes|recipe|recipes)\b",
            r"\bleftover[s]?\b.+\b(?:cook|make|dish|dishes|recipe|recipes)\b",
            r"\bwhat\s+can\s+i\s+(?:cook|make)\b",
        ]
        return any(re.search(p, q) for p in patterns)

    def _is_detailed_recipe_query(self, question: str) -> bool:
        """Detect single-dish detailed cooking queries that need full recipe format."""
        q = " ".join((question or "").lower().split())
        if not q:
            return False
        patterns = [
            r"^how\s+to\s+(?:cook|make|prepare)\b",
            r"^how\s+do\s+i\s+(?:cook|make|prepare)\b",
            r"^recipe\s+for\b",
            r"\b(?:step[\s-]?by[\s-]?step|steps?|instructions?|directions?)\b.*\bfor\b",
        ]
        return any(re.search(p, q) for p in patterns)
