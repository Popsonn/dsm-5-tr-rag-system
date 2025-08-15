# rag_pipeline.py
"""
RAG pipeline: Handle embeddings and vector storage using LangChain.
Combines embedding generation and vector database operations.
"""
from langchain_community.embeddings import HuggingFaceEmbeddings 
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
import json
import os
from typing import List, Dict, Optional, Union

class RAGPipeline:
    def __init__(self, 
                 model_name="sentence-transformers/all-MiniLM-L6-v2",
                 persist_directory="./data/chroma_db",
                 collection_name="medical_documents",
                 device: str = "cpu"):
        """
        Initialize RAG pipeline with embeddings and vector store.
        
        Args:
            model_name (str): HuggingFace model name for embeddings
            persist_directory (str): Directory to persist ChromaDB
            collection_name (str): Name of the collection
        """
        self.model_name = model_name
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.device = device 
        
        print(f"Initializing RAG pipeline...")
        print(f"Embedding model: {model_name}")
        print(f"Embedding device: {device}")
        print(f"Vector store: {persist_directory}")
        
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': self.device}  # Change to 'cuda' if GPU available
        )
        
        # Initialize vector store
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_directory
        )
        
        print(f"Vector store initialized. Current document count: {len(self.vectorstore.get()['ids'])}")
    
    def add_documents_from_splits(self, splits):
        """
        Add document splits directly to vector store.
        
        Args:
            splits: List of Document objects from document processing
        """
        if not splits:
            print("No documents to add")
            return
        
        print(f"Adding {len(splits)} documents to vector store...")
        
        try:
            # Convert to LangChain Document format if needed
            documents = []
            for split in splits:
                if hasattr(split, 'page_content'):
                    documents.append(split)
                else:
                    # Convert dict to Document
                    doc = Document(
                        page_content=split.get('content', str(split)),
                        metadata=split.get('metadata', {})
                    )
                    documents.append(doc)
            
            # Add to vector store
            self.vectorstore.add_documents(documents)
            
            print(f"Successfully added {len(documents)} documents")
            
        except Exception as e:
            print(f"Error adding documents: {e}")
            raise
    
    def add_documents_from_json(self, json_file="processed_chunks.json"):
        """
        Add documents from JSON file to vector store.
        
        Args:
            json_file (str): Path to JSON file with processed chunks
        """
        if not os.path.exists(json_file):
            print(f"JSON file not found: {json_file}")
            return False
        
        print(f"Loading documents from {json_file}...")
        
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                chunks = json.load(f)
            
            print(f"Loaded {len(chunks)} chunks from JSON")
            
            # Convert to LangChain Documents
            documents = []
            for chunk in chunks:
                doc = Document(
                    page_content=chunk.get('content', ''),
                    metadata=chunk.get('metadata', {})
                )
                documents.append(doc)
            
            # Add to vector store
            self.vectorstore.add_documents(documents)
            
            print(f"Successfully added {len(documents)} documents to vector store")
            return True
            
        except Exception as e:
            print(f"Error loading from JSON: {e}")
            return False
    
    def search(self, query: str, k: int = 5, score_threshold: Optional[float] = None) -> List[Document]:
        """
        Search for similar documents.
        
        Args:
            query (str): Search query
            k (int): Number of results to return
            score_threshold (float, optional): Minimum similarity score
            
        Returns:
            List[Document]: Search results
        """
        try:
            if score_threshold is not None:
                # Use similarity search with score threshold
                results = self.vectorstore.similarity_search_with_score(query, k=k)
                filtered_results = [doc for doc, score in results if score >= score_threshold]
                return filtered_results
            else:
                # Regular similarity search
                return self.vectorstore.similarity_search(query, k=k)
                
        except Exception as e:
            print(f"Error searching: {e}")
            return []
    
    def search_with_metadata_filter(self, query: str, filter_dict: Dict, k: int = 5) -> List[Document]:
        """
        Search with metadata filtering.
        
        Args:
            query (str): Search query
            filter_dict (Dict): Metadata filter
            k (int): Number of results
            
        Returns:
            List[Document]: Filtered search results
        """
        try:
            return self.vectorstore.similarity_search(
                query, 
                k=k, 
                filter=filter_dict
            )
        except Exception as e:
            print(f"Error searching with filter: {e}")
            return []
    
    def get_info(self) -> Dict:
        """Get information about the vector store."""
        try:
            data = self.vectorstore.get()
            return {
                "collection_name": self.collection_name,
                "document_count": len(data['ids']),
                "embedding_model": self.model_name,
                "persist_directory": self.persist_directory
            }
        except Exception as e:
            print(f"Error getting info: {e}")
            return {}
    
    def clear_store(self):
        """Clear all documents from vector store."""
        try:
            # Get all IDs and delete them
            data = self.vectorstore.get()
            if data['ids']:
                self.vectorstore.delete(ids=data['ids'])
                print(f"Cleared {len(data['ids'])} documents from vector store")
            else:
                print("Vector store is already empty")
        except Exception as e:
            print(f"Error clearing store: {e}")
    
    def get_retriever(self, search_type="similarity", k=5, **kwargs):
        """
        Get a retriever for use in RAG chains.
        
        Args:
            search_type (str): Type of search ("similarity", "mmr", etc.)
            k (int): Number of documents to retrieve
            **kwargs: Additional arguments for retriever
            
        Returns:
            VectorStoreRetriever: Configured retriever
        """
        return self.vectorstore.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k, **kwargs}
        )

def setup_rag_pipeline(model_name="sentence-transformers/all-MiniLM-L6-v2",
                      persist_directory="./data/chroma_db",
                      collection_name="medical_documents",
                      device : str = "cpu"):
    """
    Quick setup for RAG pipeline.
    
    Args:
        model_name (str): Embedding model name
        persist_directory (str): Vector store directory
        collection_name (str): Collection name
        device (str): Device for embeddings
        
    Returns:
        RAGPipeline: Initialized pipeline
    """
    return RAGPipeline(model_name, persist_directory, collection_name, device)

def load_and_store_documents(json_file="processed_chunks.json", 
                           clear_existing=False,
                           **pipeline_kwargs):
    """
    Load documents from JSON and store in vector database.
    
    Args:
        json_file (str): Path to processed chunks JSON
        clear_existing (bool): Whether to clear existing documents
        **pipeline_kwargs: Arguments for RAG pipeline setup
        
    Returns:
        RAGPipeline: Pipeline with loaded documents
    """
    print("🔄 Setting up RAG pipeline and loading documents...")
    
    # Initialize pipeline
    pipeline = setup_rag_pipeline(**pipeline_kwargs)
    
    # Clear existing if requested
    if clear_existing:
        current_count = len(pipeline.vectorstore.get()['ids'])
        if current_count > 0:
            print(f"⚠️  Found {current_count} existing documents")
            response = input("Clear existing documents? (y/n): ").lower()
            if response == 'y':
                pipeline.clear_store()
                print("🧹 Existing documents cleared")
            else:
                print("❌ Aborted - existing documents not cleared")
                return pipeline
    
    # Load documents from JSON
    success = pipeline.add_documents_from_json(json_file)
    
    if success:
        info = pipeline.get_info()
        print("\n" + "="*50)
        print("📊 RAG PIPELINE SUMMARY")
        print("="*50)
        print(f"Documents loaded: {info['document_count']}")
        print(f"Embedding model: {info['embedding_model']}")
        print(f"Vector store: {info['persist_directory']}")
        print("="*50)
        print("🎉 RAG pipeline ready for queries!")
        
    return pipeline

if __name__ == "__main__":
    # Example usage
    pipeline = load_and_store_documents()
    
    # Test search
    if pipeline:
        print("\n🔍 Testing search...")
        results = pipeline.search("medical treatment", k=3)
        print(f"Found {len(results)} results")
        
        for i, doc in enumerate(results):
            print(f"\nResult {i+1}:")
            print(f"Source: {doc.metadata.get('source_file', 'Unknown')}")
            print(f"Section: {doc.metadata.get('Section', 'Unknown')}")
            preview = doc.page_content[:100].replace('\n', ' ')
            print(f"Preview: {preview}...")