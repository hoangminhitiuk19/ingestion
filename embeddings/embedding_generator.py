from typing import List, Dict, Any
from pathlib import Path
import json
import numpy as np

class EmbeddingGenerator:
    """Generate embeddings for chunks and Q&A pairs"""
    
    def __init__(self, model_name: str = "text-embedding-3-small", api_key: str = None):
        self.model_name = model_name
        self.api_key = api_key
        self._setup_client()
    
    def _setup_client(self):
        """Initialize embedding client"""
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
            self.available = True
        except ImportError:
            self.available = False
    
    def generate_embeddings(self, qa_file: Path) -> Dict[str, Any]:
        """Generate embeddings for Q&A pairs"""
        if not self.available:
            return {"error": "OpenAI not available"}
        
        with open(qa_file, 'r', encoding='utf-8') as f:
            qa_data = json.load(f)
        
        embeddings = []
        for result in qa_data['qa_results']:
            for qa_pair in result['qa_pairs']:
                # Create combined text for embedding
                combined_text = f"Question: {qa_pair['question']} Answer: {qa_pair['answer']}"
                
                # Generate embedding
                embedding = self._get_embedding(combined_text)
                
                embeddings.append({
                    "chunk_id": result['chunk_id'],
                    "question": qa_pair['question'],
                    "answer": qa_pair['answer'],
                    "embedding": embedding,
                    "text": combined_text
                })
        
        return {
            "embeddings": embeddings,
            "model": self.model_name,
            "total_embeddings": len(embeddings)
        }
    
    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for a single text"""
        response = self.client.embeddings.create(
            model=self.model_name,
            input=text
        )
        return response.data[0].embedding