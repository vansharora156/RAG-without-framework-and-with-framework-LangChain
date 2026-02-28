import faiss
import numpy as np
import json
import os
import pickle
from typing import List, Dict, Tuple, Any

class VectorStore:
    def __init__(self, index_path: str, metadata_path: str):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index = None
        self.metadata = []  # List of dicts, parallel to index

    def create_index(self, dimension: int):
        """
        Creates a new FAISS index.
        Using L2 distance (Euclidean).
        """
        self.index = faiss.IndexFlatL2(dimension)
        self.metadata = []

    def add_documents(self, embeddings: List[List[float]], metadatas: List[Dict[str, Any]]):
        """
        Adds vectors and metadata to the store.
        """
        if self.index is None:
            dimension = len(embeddings[0])
            self.create_index(dimension)
            
        vector_np = np.array(embeddings).astype('float32')
        self.index.add(vector_np)
        self.metadata.extend(metadatas)
        
        # Auto-save after adding
        self.save()

    def search(self, query_vector: List[float], k: int = 5) -> List[Dict[str, Any]]:
        """
        Searches the index for top-k nearest neighbors.
        Returns a list of results with scores (distances) and metadata.
        """
        if self.index is None or self.index.ntotal == 0:
            return []
            
        vector_np = np.array([query_vector]).astype('float32')
        distances, indices = self.index.search(vector_np, k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1:  # FAISS returns -1 if not enough neighbors
                results.append({
                    "score": float(distances[0][i]),
                    "metadata": self.metadata[idx],
                    "id": int(idx)
                })
        return results

    def save(self):
        """
        Saves the FAISS index and metadata to disk.
        """
        if self.index:
            faiss.write_index(self.index, self.index_path)
        
        with open(self.metadata_path, 'w') as f:
            json.dump(self.metadata, f)
            
    def load(self):
        """
        Loads the FAISS index and metadata from disk.
        """
        if not os.path.exists(self.index_path) or not os.path.exists(self.metadata_path):
            print("Index or metadata not found. Starting fresh.")
            return

        self.index = faiss.read_index(self.index_path)
        with open(self.metadata_path, 'r') as f:
            self.metadata = json.load(f)
        print(f"Loaded index with {self.index.ntotal} vectors.")
