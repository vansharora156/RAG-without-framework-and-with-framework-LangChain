from typing import List, Union
import numpy as np
from .config import Config

class EmbeddingModel:
    """
    Wrapper for handling different embedding models.
    Supports SentenceTransformers (local) and OpenAI (APIs).
    """

    def __init__(self):
        self.use_local = Config.USE_LOCAL_EMBEDDINGS
        
        if self.use_local:
            try:
                from sentence_transformers import SentenceTransformer
                print(f"Loading local embedding model: {Config.EMBEDDING_MODEL_NAME}")
                # Force CPU to avoid CUDA memory overhead/errors on constrained systems
                self.model = SentenceTransformer(Config.EMBEDDING_MODEL_NAME, device='cpu')
            except ImportError:
                raise ImportError("Please install sentence-transformers: pip install sentence-transformers")
            except Exception as e:
                print(f"Error loading local model: {e}")
                print("Tip: If you are getting OOM errors, close other applications or switch to API-based embeddings.")
                raise e
        else:
            import openai
            if not Config.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY environment variable not set.")
            openai.api_key = Config.OPENAI_API_KEY
            self.client = openai.OpenAI(api_key=openai.api_key)

    def embed_query(self, query: str) -> List[float]:
        """
        Embeds a single query string.
        """
        if self.use_local:
            embedding = self.model.encode(query, convert_to_numpy=True)
            return embedding.tolist()
        else:
            response = self.client.embeddings.create(
                input=query,
                model=Config.OPENAI_EMBEDDING_MODEL
            )
            return response.data[0].embedding

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """
        Embeds a list of documents.
        """
        if not documents:
            return []
            
        if self.use_local:
            embeddings = self.model.encode(documents, convert_to_numpy=True)
            return embeddings.tolist()
        else:
            response = self.client.embeddings.create(
                input=documents,
                model=Config.OPENAI_EMBEDDING_MODEL
            )
            data = sorted(response.data, key=lambda x: x.index)
            return [d.embedding for d in data]

    def get_dimension(self) -> int:
        """
        Returns dimension of the embeddings.
        """
        if self.use_local:
            return self.model.get_sentence_embedding_dimension()
        else:
            # Need a dummy call to verify dimension
            temp = self.embed_query("test")
            return len(temp)
