from typing import List, Dict, Any
import openai
from .config import Config

class LLMClient:
    def __init__(self):
        self.api_key = Config.OPENAI_API_KEY
        self.base_url = getattr(Config, 'OPENAI_BASE_URL', None)
        self.model = Config.LLM_MODEL
        if self.api_key:
            self.client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
        else:
            print("Warning: OPENAI_API_KEY not set. LLM generation will fail.")
            self.client = None

    def construct_prompt(self, query: str, context: List[Dict[str, Any]]) -> str:
        """
        Constructs a prompt from the query and retrieved context chunks.
        """
        context_str = "\n\n".join([
            f"Source: {c['metadata']['source']} (Page {c['metadata']['page']})\nContent: {c['text']}"
            for c in context
        ])
        
        prompt = f"""You are a precise and helpful assistant. Use the provided context to answer the user's question.
If the answer is not clearly present in the context, state "I cannot answer this based on the available information."
Do not use outside knowledge. 
Cite the source document and page number for each key fact in your answer.

Context:
{context_str}

Question: 
{query}

Answer:"""
        return prompt

    def generate_answer(self, query: str, context: List[Dict[str, Any]]) -> str:
        """
        Generates an answer using the LLM.
        """
        if not self.client:
            print("\n[DEBUG] No API Key found. Printing retrieved context instead of generating answer:\n")
            for i, chunk in enumerate(context):
                print(f"--- Chunk {i+1} (Source: {chunk['metadata'].get('source', 'Unknown')}) ---")
                print(chunk['text'][:300] + "...") # Print first 300 chars
                print()
            return "Error: OPENAI_API_KEY not configured. Cannot generate answer (See context above)."

        if not context:
            return "No relevant context found to answer the question."
            
        prompt = self.construct_prompt(query, context)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0  # Zero temperature for factual/grounded answers
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating answer: {e}"
