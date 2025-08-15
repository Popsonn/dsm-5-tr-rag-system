# main.py (Corrected to correctly integrate RAGPipeline and Config)

import sys
import os 

from config import get_config, Config # Import Config type hint
from rag_pipeline import setup_rag_pipeline, RAGPipeline # Import setup_rag_pipeline and RAGPipeline class
from conversational_rag_system import create_rag_system as actual_create_rag_system # Alias for clarity
from conversational_rag_system import RAGResponse # Import RAGResponse for type hinting

# --- Global Configuration Instance ---
# Load the configuration once at the top
cfg: Config = get_config()
if not cfg.validate_config():
    print("❌ Critical Error: Configuration validation failed. Exiting.")
    sys.exit(1) # Use sys.exit for clean exit if config is bad

def create_rag_system():
    """
    Creates and returns the fully initialized UnifiedRAGSystem,
    including the RAGPipeline (embeddings/vectorstore) and DSPy components.
    Returns None if initialization fails.
    """
    print("\n--- Initializing Core RAG System ---")
    
    # Check if processed chunks file exists, if not, advise user to run ingestion
    # This path should be derived from your config for consistency
    processed_chunks_file = os.path.join(os.path.dirname(cfg.database.vector_db_path), "processed_chunks.json")
    
    if not os.path.exists(processed_chunks_file):
        print(f"⚠️ Warning: Processed chunks file '{processed_chunks_file}' not found.")
        print("Please run the ingestion pipeline (e.g., `python main_ingestion.py` option 1) first to create it.")
        return None

    try:
        print(f"✅ Config loaded - Using LLM: {cfg.llm.model}, Embedding: {cfg.embedding.model_name}")
        
        # 1. Initialize the RAGPipeline (which handles embeddings and ChromaDB)
        print("⚙️ Setting up RAGPipeline (Embeddings & Vector Store)...")
        rag_pipeline_instance = setup_rag_pipeline(
            model_name=cfg.embedding.model_name,
            persist_directory=cfg.database.vector_db_path,
            collection_name=cfg.database.collection_name,
            device=cfg.embedding.device
        )

        if not rag_pipeline_instance:
            print("❌ Failed to set up RAG pipeline instance.")
            return None
            
        print("✅ RAGPipeline instance created. Documents loaded from existing DB.")
        
        # 2. Create the conversational RAG system (which uses the RAGPipeline and DSPy)
        print("✨ Setting up Conversational RAG System (DSPy & Memory)...")
        rag_system = actual_create_rag_system(
            rag_pipeline_instance=rag_pipeline_instance, # Pass the RAGPipeline instance
            config=cfg # Pass the full Config object
        )
        
        print("✅ Unified RAG system ready.")
        return rag_system
            
    except Exception as e:
        print(f"❌ Critical Setup Failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc() # Print full traceback for critical errors
        return None

def main():
    """Simple main function to test the RAG system directly from command line."""
    print("🏥 Medical RAG System (Command Line Test)")
    print("=" * 40)
    
    # Create system
    rag_system = create_rag_system()
    if not rag_system:
        print("\nExiting: System could not be initialized.")
        sys.exit(1) # Exit if system failed to initialize
    
    # Test query
    print("\n🧪 Testing with sample query...")
    # This query assumes your vector database has relevant information.
    # Ensure you've run `main_ingestion.py` at least once to populate the DB.
    test_query = "What are the common symptoms of Generalized Anxiety Disorder?"
    print(f"Query: '{test_query}'")
    
    try:
        response: RAGResponse = rag_system.process_query(test_query)
        
        print(f"\n📊 Confidence: {response.confidence:.2f}")
        print(f"📝 Answer: {response.answer}")
        print(f"📚 Sources Found: {len(response.sources)}")
        if response.sources:
            print("\nTop Source Content Preview:")
            # Fix for SyntaxError: Perform replace operation outside the f-string expression
            first_source_preview = response.sources[0][:200].replace('\n', ' ')
            print(f"- {first_source_preview}...") 
        
        if response.reasoning:
            print(f"\n🧠 Reasoning (LLM Rationale): {response.reasoning}")
        if response.guidance_for_next_steps:
            print(f"\n💡 Professional Guidance: {response.guidance_for_next_steps}")
        if response.relevant_information and response.relevant_information != response.answer:
            # Only print relevant_information if it's distinct from the main answer
            print(f"\nRelevant Information: {response.relevant_information}")
        
        print("\n✅ System working! Ready for use.")
        
        # Show stats
        stats = rag_system.get_system_stats()
        print(f"\n📈 System Stats: {stats}")

    except Exception as e:
        print(f"❌ Error during test query: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc() # Print full traceback for test query errors
        sys.exit(1) # Exit if test query fails

if __name__ == "__main__":
    main()
