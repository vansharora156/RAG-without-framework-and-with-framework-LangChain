import os
from typing import List, Dict, Any
from tqdm import tqdm
from .config import Config
from .ingestion import DataIngestion
from .embedding import EmbeddingModel
from .vector_store import VectorStore
from .llm_client import LLMClient

class RAGPipeline:
    def __init__(self):
        self.ingestion = DataIngestion()
        self.embedding_model = EmbeddingModel()
        self.vector_store = VectorStore(Config.INDEX_PATH, Config.METADATA_PATH)
        self.llm_client = LLMClient()
        
        # Load existing index if available
        if os.path.exists(Config.INDEX_PATH) and os.path.exists(Config.METADATA_PATH):
            self.vector_store.load()

    def ingest_data(self):
        """
        Loads PDFs from data directory, processes only new files, embeds, and stores them.
        """
        print(f"Checking for documents in {Config.DATA_DIR}...")
        
        # Get list of already processed files
        processed_files = set()
        if self.vector_store.metadata:
            for item in self.vector_store.metadata:
                if 'source' in item:
                    processed_files.add(item['source'])
        
        # List all supported files in directory
        supported_exts = ('.pdf', '.txt', '.docx', '.png', '.jpg', '.jpeg', '.csv')
        all_files = [f for f in os.listdir(Config.DATA_DIR) if f.lower().endswith(supported_exts)]
        new_files = [f for f in all_files if f not in processed_files]
        
        if not new_files:
            print("No new documents to process.")
            return

        print(f"Found {len(new_files)} new files to process.")
        
        new_chunks = []
        for file in tqdm(new_files, desc="Processing Files"):
            file_path = os.path.join(Config.DATA_DIR, file)
            
            pages = []
            ext = os.path.splitext(file)[1].lower()
            
            if ext == '.pdf':
                pages = self.ingestion.load_pdf(file_path)
            elif ext == '.docx':
                pages = self.ingestion.load_docx(file_path)
            elif ext == '.csv':
                pages = self.ingestion.load_csv(file_path)
            elif ext in ['.png', '.jpg', '.jpeg']:
                pages = self.ingestion.load_image(file_path)
            elif ext == '.txt':
                # Load text file
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                    pages = [{
                        "text": text,
                        "metadata": {
                            "source": file,
                            "page": 1
                        }
                    }]
                except Exception as e:
                    print(f"Error reading {file}: {e}")
                    continue
            
            for page in pages:
                # Add source filename to metadata if not present (handled in load_pdf)
                chunks = self.ingestion.process_document(page)
                new_chunks.extend(chunks)

        if not new_chunks:
            print("No text extracted from new files.")
            return

        print(f"Generated {len(new_chunks)} chunks for embedding.")
        
        # Extract text for embedding
        texts = [chunk['text'] for chunk in new_chunks]
        
        # Generate Embeddings
        print("Generating embeddings...")
        embeddings = self.embedding_model.embed_documents(texts)
        
        # Prepare Metadata (including text content for retrieval context)
        metadatas = []
        for chunk in new_chunks:
            meta = chunk['metadata'].copy()
            meta['text'] = chunk['text']  # Critical: Store text with vector
            meta['chunk_id'] = chunk['metadata'].get('chunk_id') # Ensure ID is kept
            metadatas.append(meta)
        
        # Store in Vector DB
        print("Adding to vector store...")
        self.vector_store.add_documents(embeddings, metadatas)
        print("Ingestion complete. Index saved.")

    def query(self, query_text: str) -> str:
        """
        End-to-end RAG query: Embed query -> Retrieve -> Generate Answer.
        """
        print(f"Querying: {query_text}")
        
        # 1. Embed Query
        query_embedding = self.embedding_model.embed_query(query_text)
        
        # 2. Retrieve Relevant Chunks
        results = self.vector_store.search(query_embedding, k=Config.TOP_K)
        
        if not results:
            return "No relevant documents found."
            
        print(f"Retrieved {len(results)} relevant chunks.")
        
        # 3. Construct Context from Results
        context_chunks = []
        for res in results:
            context_chunks.append({
                "text": res['metadata'].get('text', ''),
                "metadata": res['metadata']
            })
            
        # 4. Generate Answer
        answer = self.llm_client.generate_answer(query_text, context_chunks)
        return answer
