# config.py - Modified for the second main.py

import os
from dataclasses import dataclass, field
from typing import Dict, Any, Optional # <--- Ensure Optional is imported
from dotenv import load_dotenv

load_dotenv()

@dataclass
class LLMConfig:
    model: str = "groq/llama-3.3-70b-versatile" 
    api_key: str = ""
    temperature: float = 0.1
    max_tokens: int = 1000

@dataclass
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"

@dataclass
class DatabaseConfig:
    vector_db_path: str = "./data/chroma_db"
    collection_name: str = "medical_documents"

@dataclass
class MemoryConfig:
    max_messages_per_session: int = 20
    enable_memory_persistence: bool = True
    storage_path: str = "./data/conversations"

@dataclass
class RAGSettingsConfig:
    top_k_retrieval: int = 5
    chunk_size: int = 1000
    chunk_overlap: int = 200
    score_threshold: Optional[float] = 0.5 # <--- THIS IS NEW
    qa_context_docs_limit: int = 3       # <--- THIS IS NEW

@dataclass
class Config:
    """Overall application configuration."""
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    rag_settings: RAGSettingsConfig = field(default_factory=RAGSettingsConfig)

    def __post_init__(self):
        # LLM settings
        self.llm.api_key = os.getenv("GROQ_API_KEY", self.llm.api_key)
        self.llm.model = os.getenv("LLM_MODEL", self.llm.model)
        
        # Paths
        self.database.vector_db_path = os.getenv("VECTOR_DB_PATH", self.database.vector_db_path)
        self.memory.storage_path = os.getenv("MEMORY_STORAGE_PATH", self.memory.storage_path)
        
        # Embedding
        self.embedding.model_name = os.getenv("EMBEDDING_MODEL", self.embedding.model_name)
        self.embedding.device = os.getenv("EMBEDDING_DEVICE", self.embedding.device)
        
        # Create directories
        os.makedirs(self.database.vector_db_path, exist_ok=True)
        os.makedirs(self.memory.storage_path, exist_ok=True)
        os.makedirs("./data", exist_ok=True) # Ensure base data dir exists

    def get_llm_config_dict(self) -> Dict[str, Any]:
        """Get LLM configuration for DSPy."""
        return {
            "model": self.llm.model,
            "api_key": self.llm.api_key,
            "temperature": self.llm.temperature,
            "max_tokens": self.llm.max_tokens
        }
    
    def validate_config(self) -> bool:
        """Validate configuration."""
        if not self.llm.api_key:
            print("Error: GROQ_API_KEY not set")
            return False
        return True

# Global config instance
config_instance = Config()

def get_config() -> Config:
    """Get the global configuration."""
    return config_instance