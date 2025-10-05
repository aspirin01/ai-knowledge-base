"""
Simple configuration for the Knowledge Base.
"""

import os
from pathlib import Path
from dataclasses import dataclass


@dataclass
class Config:
    """Configuration for the knowledge base system."""
    
    # Model settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "distilgpt2"  # Lightweight, reliable model
    
    # Search settings
    max_search_results: int = 5
    similarity_threshold: float = 0.1
    chunk_size: int = 500
    chunk_overlap: int = 100
    
    # Storage settings
    upload_dir: str = "uploads"
    vector_db_dir: str = "vector_db"
    faiss_index_path: str = "vector_db/faiss_index"
    supported_extensions: set = None
    
    def __post_init__(self):
        if self.supported_extensions is None:
            self.supported_extensions = {'.txt', '.md', '.pdf', '.docx', '.doc'}
        
        # Create directories
        Path(self.upload_dir).mkdir(exist_ok=True)
        Path(self.vector_db_dir).mkdir(exist_ok=True)


# Global config instance
config = Config()