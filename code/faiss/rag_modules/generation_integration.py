"""
Generation integration module
"""

import os
import logging
from typing import List

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_community.chat_models.moonshot import MoonshotChat
from langchain_deepseek import ChatDeepSeek
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)

class GenerationIntegrationModule:
    """Generation integration module for LLM orchestration and answer generation."""
    
    def __init__(self, model_name: str = "deepseek-chat", temperature: float = 0.1, max_tokens: int = 2048):
        """
        Initialize generation module.

        Args:
            model_name: Model name
            temperature: Sampling temperature
            max_tokens: Max generated tokens
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.llm = None
        self.setup_llm()
    
    def setup_llm(self):
        """Initialize LLM backend."""
        logger.info(f"Initializing LLM: {self.model_name}")

        # Prefer DeepSeek if configured, otherwise fall back to Moonshot.
        if self.model_name.startswith("deepseek"):
            api_key = os.getenv("DEEPSEEK_API_KEY")
            if not api_key:
                raise ValueError("Please set the DEEPSEEK_API_KEY environment variable")
            self.llm = ChatDeepSeek(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                api_key=api_key,
            )
        else:
            api_key = os.getenv("MOONSHOT_API_KEY")
            if not api_key:
                raise ValueError("Please set the MOONSHOT_API_KEY environment variable")
            self.llm = MoonshotChat(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                moonshot_api_key=api_key,
            )
        
        logger.info("LLM initialization completed")
    
    def generate_basic_answer(self, query: str, context_docs: List[Document]) -> str:
        """
        Generate a basic answer.

        Args:
            query: User query
            context_docs: Context document list

        Returns:
            Generated answer
        """
        context = self._build_context(context_docs)

        prompt = ChatPromptTemplate.from_template("""
You are a professional cooking assistant. Answer the user's question using ONLY the recipe information below.
Respond in English unless the user explicitly asks for another language.

User question: {question}

Relevant recipe information:
{context}

Provide a practical, accurate answer. If the context is insufficient, say so clearly.

Answer:""")

        # Build LCEL chain
        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        response = chain.invoke(query)
        return response
    
    def generate_step_by_step_answer(self, query: str, context_docs: List[Document]) -> str:
        """
        Generate a detailed step-by-step answer.

        Args:
            query: User query
            context_docs: Context document list

        Returns:
            Detailed step-by-step answer
        """
        context = self._build_context(context_docs)

        prompt = ChatPromptTemplate.from_template("""
You are a professional cooking instructor. Provide clear, step-by-step guidance based on the recipe information.
Respond in English unless the user explicitly asks for another language.

User question: {question}

Relevant recipe information:
{context}

Suggested structure (adjust as needed):

## 🥘 Dish overview
[Short description of the dish]

## 🛒 Ingredients
[List main ingredients and amounts]

## 👨‍🍳 Steps
[Numbered steps with concrete actions]

## 💡 Tips
[Only include if useful and supported by context; otherwise omit]

Guidelines:
- Be concise and practical
- Do not add unrelated content
- If a section is not supported, omit it

Answer:""")

        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        response = chain.invoke(query)
        return response
    
    def query_rewrite(self, query: str) -> str:
        """
        Query rewriting to improve retrieval quality.

        Args:
            query: Original query

        Returns:
            Rewritten query or original query
        """
        prompt = PromptTemplate(
            template="""
You are a query rewriting assistant. Decide whether the user's query should be rewritten to improve recipe retrieval.
Write the returned query in English unless the original query explicitly requests another language.

Original query: {query}

Rules:
1. **Specific queries** (return as-is):
   - Contains a dish name: "How to make lasagna?"
   - Explicit cooking request: "What ingredients does omelet need?"
   - Concrete cooking technique: "How to prevent pasta from sticking?"

2. **Vague queries** (rewrite):
   - Too broad: "cook something", "any good food?"
   - Lacks details: "dessert", "quick meal"
   - Colloquial: "what should I eat?"

Rewrite principles:
- Keep the original intent
- Add cooking-related keywords
- Prefer simple/easy recipes
- Keep it short

Examples:
- "cook something" → "easy home cooking recipes"
- "any drink ideas?" → "simple drink recipes"
- "dessert" → "easy dessert recipes"
- "How to make lasagna?" → (keep as-is)

Return the final query (or the original if no rewrite is needed):""",
            input_variables=["query"]
        )

        chain = (
            {"query": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        response = chain.invoke(query).strip()

        # Log rewrite result
        if response != query:
            logger.info(f"Query rewritten: '{query}' -> '{response}'")
        else:
            logger.info(f"No rewrite needed: '{query}'")

        return response



    def query_router(self, query: str) -> str:
        """
        Query routing for answer strategy selection.

        Args:
            query: User query

        Returns:
            Route type: 'list', 'detail', or 'general'
        """
        prompt = ChatPromptTemplate.from_template("""
Classify the user's question into one of the following:

1. 'list' - user wants a list/recommendations (dish names only)
   Examples: "Recommend some snacks", "What are good desserts?"

2. 'detail' - user wants detailed cooking steps or ingredients
   Examples: "How to make carbonara?", "What ingredients for pancakes?"

3. 'general' - other general questions
   Examples: "What is Italian cuisine?", "Cooking tips for beginners"

Return only: list, detail, or general.

User question: {query}

Class:""")

        chain = (
            {"query": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        result = chain.invoke(query).strip().lower()

        # Ensure valid route type
        if result in ['list', 'detail', 'general']:
            return result
        else:
            return 'general'  # default route

    def generate_list_answer(self, query: str, context_docs: List[Document]) -> str:
        """
        Generate list-style answer for recommendation queries.

        Args:
            query: User query
            context_docs: Context document list

        Returns:
            List-style answer
        """
        if not context_docs:
            return "Sorry, I couldn't find relevant recipes."

        # Extract dish names
        dish_names = []
        for doc in context_docs:
            dish_name = doc.metadata.get('dish_name', 'Unknown dish')
            if dish_name not in dish_names:
                dish_names.append(dish_name)

        # Build concise list response
        if len(dish_names) == 1:
            return f"Recommendation: {dish_names[0]}"
        elif len(dish_names) <= 3:
            return "Recommendations:\n" + "\n".join([f"{i+1}. {name}" for i, name in enumerate(dish_names)])
        else:
            return "Recommendations:\n" + "\n".join([f"{i+1}. {name}" for i, name in enumerate(dish_names[:3])]) + f"\n\nThere are {len(dish_names)-3} more dishes available."

    def generate_basic_answer_stream(self, query: str, context_docs: List[Document]):
        """
        Generate basic answer in streaming mode.

        Args:
            query: User query
            context_docs: Context document list

        Yields:
            Answer fragments
        """
        context = self._build_context(context_docs)

        prompt = ChatPromptTemplate.from_template("""
You are a professional cooking assistant. Answer the user's question using ONLY the recipe information below.
Respond in English unless the user explicitly asks for another language.

User question: {question}

Relevant recipe information:
{context}

Provide a practical, accurate answer. If the context is insufficient, say so clearly.

Answer:""")

        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        for chunk in chain.stream(query):
            yield chunk

    def generate_step_by_step_answer_stream(self, query: str, context_docs: List[Document]):
        """
        Generate step-by-step answer in streaming mode.

        Args:
            query: User query
            context_docs: Context document list

        Yields:
            Detailed answer fragments
        """
        context = self._build_context(context_docs)

        prompt = ChatPromptTemplate.from_template("""
You are a professional cooking instructor. Provide clear, step-by-step guidance based on the recipe information.
Respond in English unless the user explicitly asks for another language.

User question: {question}

Relevant recipe information:
{context}

Suggested structure (adjust as needed):

## 🥘 Dish overview
[Short description of the dish]

## 🛒 Ingredients
[List main ingredients and amounts]

## 👨‍🍳 Steps
[Numbered steps with concrete actions]

## 💡 Tips
[Only include if useful and supported by context; otherwise omit]

Guidelines:
- Be concise and practical
- Do not add unrelated content
- If a section is not supported, omit it

Answer:""")

        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        for chunk in chain.stream(query):
            yield chunk

    def _build_context(self, docs: List[Document], max_length: int = 2000) -> str:
        """
        Build formatted context string.

        Args:
            docs: Document list
            max_length: Maximum context length

        Returns:
            Formatted context string
        """
        if not docs:
            return "No relevant recipe information found."
        
        context_parts = []
        current_length = 0
        
        for i, doc in enumerate(docs, 1):
            # Add metadata summary
            metadata_info = f"[Recipe {i}]"
            if 'dish_name' in doc.metadata:
                metadata_info += f" {doc.metadata['dish_name']}"
            if 'category' in doc.metadata:
                metadata_info += f" | Category: {doc.metadata['category']}"
            if 'difficulty' in doc.metadata:
                metadata_info += f" | Difficulty: {doc.metadata['difficulty']}"
            
            # Build doc text block
            doc_text = f"{metadata_info}\n{doc.page_content}\n"
            
            # Enforce max context length
            if current_length + len(doc_text) > max_length:
                # If first item alone is too long, truncate and include partial content
                if current_length == 0:
                    remaining = max_length - current_length
                    if remaining > len(metadata_info) + 10:
                        truncated = doc_text[:remaining].rstrip()
                        context_parts.append(truncated + "\n[Truncated]")
                        current_length += len(truncated)
                break
            
            context_parts.append(doc_text)
            current_length += len(doc_text)
        
        return "\n" + "="*50 + "\n".join(context_parts)
