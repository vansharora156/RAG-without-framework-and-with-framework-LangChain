import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    # LLM Settings
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
    LLM_MODEL = "llama-3.3-70b-versatile"  # Updated Groq model
    
    # Embedding Settings
    # Option 1: Using local 'sentence-transformers'
    USE_LOCAL_EMBEDDINGS = True
    EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
    
    # Option 2: OpenAI Embeddings (if USE_LOCAL_EMBEDDINGS = False)
    OPENAI_EMBEDDING_MODEL = "text-embedding-ada-002"

    # Pipeline Settings
    CHUNK_SIZE = 1000  # Characters (approx 200-250 words)
    CHUNK_OVERLAP = 200
    
    # Paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    INDEX_PATH = os.path.join(BASE_DIR, "vector_store.index")
    METADATA_PATH = os.path.join(BASE_DIR, "metadata.json")

    # Retrieval Settings
    TOP_K = 5
