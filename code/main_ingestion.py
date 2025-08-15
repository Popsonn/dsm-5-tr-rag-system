# main_ingestion.py
"""
Main script to run the complete RAG pipeline:
1. Process documents (split into chunks)
2. Generate embeddings and store in vector database
3. Test retrieval functionality
"""

import os
# Import get_config from your config.py
from config import get_config, Config # Also import Config for type hinting
from document_processor import process_documents
from rag_pipeline import setup_rag_pipeline, load_and_store_documents

# --- Global Configuration Instance ---
# Load the configuration once at the top
cfg: Config = get_config()
if not cfg.validate_config():
    print("❌ Critical Error: Configuration validation failed. Exiting.")
    exit(1) # Exit if configuration is invalid

def run_complete_pipeline():
    """Run the complete RAG pipeline from start to finish."""
    
    print("🚀 Starting Complete RAG Pipeline")
    print("="*60)
    
    # Configuration - NOW using values from cfg
    # DATA_DIR = "data" # Removed hardcoded
    # MAX_CHUNK_SIZE = 800 # Removed hardcoded
    # CHUNK_OVERLAP = 50 # Removed hardcoded
    CHUNKS_FILE = "processed_chunks.json" # This remains an internal file name
    
    # Step 1: Process Documents
    print("\n📄 STEP 1: Processing Documents")
    print("-" * 40)
    
    # Use data directory from config.py. Assuming data source is in vector_db_path's parent dir or similar structure.
    # If your markdown files are in a different dir, you'll need a specific config entry for it.
    # For now, let's assume data is directly in the root 'data' dir or you adjust cfg.database.vector_db_path for data source.
    # The current config.database.vector_db_path is "./data/chroma_db", meaning 'data' folder for source docs
    # would be './data'.
    data_source_dir = os.path.dirname(cfg.database.vector_db_path) # Assumes source MDs are in the base 'data' dir
    
    if not os.path.exists(data_source_dir):
        print(f"❌ Error: Data directory '{data_source_dir}' not found!")
        print("Please ensure your markdown files are in this directory.")
        return False
    
    try:
        splits, summary = process_documents(
            data_dir=data_source_dir, # Use config for data_dir
            max_chunk_size=cfg.rag_settings.chunk_size, # Use config for chunk_size
            chunk_overlap=cfg.rag_settings.chunk_overlap, # Use config for chunk_overlap
            save_json=True
        )
        
        if not splits:
            print("❌ No documents processed. Check your data directory and splitting logic.")
            return False
            
        print("✅ Document processing completed")
        
    except Exception as e:
        print(f"❌ Error processing documents: {e}")
        return False
        
    # Step 2: Load into Vector Database
    print("\n🗃️ STEP 2: Loading into Vector Database")
    print("-" * 40)
    
    try:
        pipeline = load_and_store_documents(
            json_file=CHUNKS_FILE,
            clear_existing=True, # Set to False if you want to keep existing data
            # Pass all relevant parameters from config.py to rag_pipeline
            model_name=cfg.embedding.model_name,
            persist_directory=cfg.database.vector_db_path,
            collection_name=cfg.database.collection_name,
            device=cfg.embedding.device # THIS IS THE CRUCIAL NEW PARAMETER
        )
        
        info = pipeline.get_info()
        if info['document_count'] == 0:
            print("❌ No documents loaded into vector database")
            return False
            
        print("✅ Vector database loading completed")
        
    except Exception as e:
        print(f"❌ Error loading vector database: {e}")
        return False
        
    # Step 3: Test Retrieval
    print("\n🔍 STEP 3: Testing Retrieval")
    print("-" * 40)
    
    try:
        # Use a more diverse set of test queries, potentially from a config or example
        test_queries = [
            "What are the diagnostic criteria for Acute Stress Disorder?", # More specific query
            "Explain dissociation symptoms after trauma.",
            "How does emotional numbness manifest in stress-related conditions?",
            "What factors increase the risk of PTSD?",
            "Can you tell me about Disinhibited Social Engagement Disorder?",
            "My patient denies nightmares but is aggressive since losing parents. What conditions?", # Your original test query type
            "I feel like I'm watching my life from outside. Is this trauma-related?"
        ]
        
        print("Testing with sample queries...")
        
        for query in test_queries:
            print(f"\nQuery: '{query}'")
            # Use k from config.rag_settings.top_k_retrieval
            results = pipeline.search(query, k=cfg.rag_settings.top_k_retrieval)
            
            if results:
                print(f"✅ Found {len(results)} results")
                for i, doc in enumerate(results, 1):
                    source = doc.metadata.get('source_file', 'Unknown')
                    main_title = doc.metadata.get('Main Title', 'N/A') # Display Main Title
                    section = doc.metadata.get('Section', 'Unknown')
                    chapter_title = doc.metadata.get('chapter_title', 'N/A') # Display chapter title
                    preview = doc.page_content[:80].replace('\n', ' ').strip()
                    print(f"  {i}. Source: {source} | Disorder: {main_title} | Section: {section} | Chapter: {chapter_title} | Preview: {preview}...")
            else:
                print("❌ No results found")
        
        print("✅ Retrieval testing completed")
        
    except Exception as e:
        print(f"❌ Error testing retrieval: {e}")
        return False
        
    # Success Summary
    print("\n🎉 PIPELINE COMPLETION SUMMARY")
    print("="*60)
    print(f"✅ Documents processed: {summary['total_chunks']} chunks")
    print(f"✅ Vector database loaded: {info['document_count']} documents")
    print(f"✅ Embedding model: {info['embedding_model']}")
    print(f"✅ Storage location: {info['persist_directory']}")
    print("\n🚀 Your RAG system is ready to use!")
    # Remove the `pipeline.search` usage hint as this is the ingestion script
    
    return pipeline

def interactive_search():
    """Interactive search interface."""
    print("\n🔍 Interactive Search Mode")
    print("Type 'quit' to exit")
    print("-" * 30)
    
    # Load existing pipeline
    try:
        # Load parameters from config.py
        pipeline = setup_rag_pipeline(
            model_name=cfg.embedding.model_name,
            persist_directory=cfg.database.vector_db_path,
            collection_name=cfg.database.collection_name,
            device=cfg.embedding.device # THIS IS THE CRUCIAL NEW PARAMETER
        )
        info = pipeline.get_info()
        
        if info['document_count'] == 0:
            print("❌ No documents found in vector database.")
            print("Run the complete pipeline first (option 1).")
            return
            
        print(f"📚 Loaded {info['document_count']} documents")
        
        while True:
            query = input("\nEnter your search query: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
                
            if not query:
                continue
                
            try:
                # Use k from config.rag_settings.top_k_retrieval
                results = pipeline.search(query, k=cfg.rag_settings.top_k_retrieval)
                
                if results:
                    print(f"\n📋 Found {len(results)} results:")
                    print("-" * 50)
                    
                    for i, doc in enumerate(results, 1):
                        source = doc.metadata.get('source_file', 'Unknown')
                        main_title = doc.metadata.get('Main Title', 'N/A')
                        section = doc.metadata.get('Section', 'Unknown')
                        chapter_title = doc.metadata.get('chapter_title', 'N/A')
                        preview = doc.page_content[:200].replace('\n', ' ').strip()
                        print(f"\n{i}. Source: {source} | Disorder: {main_title} | Section: {section} | Chapter: {chapter_title}")
                        print(f"   Content: {preview}...")
                        if len(doc.page_content) > 200:
                            print("    [Content truncated]")
                else:
                    print("❌ No results found for your query")
                    
            except Exception as e:
                print(f"❌ Search error: {e}")
        
    except Exception as e:
        print(f"❌ Error loading pipeline: {e}")

def main():
    """Main function with menu options."""
    print("🏥 Medical RAG System")
    print("="*30)
    print("1. Run complete pipeline (process + load + test)")
    print("2. Interactive search (use existing data)")
    print("3. Process documents only")
    print("4. Load documents to vector DB only")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == '1':
        pipeline = run_complete_pipeline()
        if pipeline:
            # Optionally start interactive search
            start_search = input("\nStart interactive search? (y/n): ").lower()
            if start_search == 'y':
                interactive_search()
    
    elif choice == '2':
        interactive_search()
    
    elif choice == '3':
        print("\n📄 Processing documents only...")
        # Use config values for chunking
        splits, summary = process_documents(
            data_dir=os.path.dirname(cfg.database.vector_db_path), # Ensure this matches where your MDs are
            max_chunk_size=cfg.rag_settings.chunk_size,
            chunk_overlap=cfg.rag_settings.chunk_overlap,
            save_json=True
        )
        if splits:
            print(f"✅ Processed {len(splits)} chunks")
    
    elif choice == '4':
        print("\n🗃️ Loading documents to vector database...")
        # Use config values for pipeline setup
        pipeline = load_and_store_documents(
            json_file="processed_chunks.json", # Internal file, can remain hardcoded
            clear_existing=True, # Default to clear for this option, user can change
            model_name=cfg.embedding.model_name,
            persist_directory=cfg.database.vector_db_path,
            collection_name=cfg.database.collection_name,
            device=cfg.embedding.device
        )
        if pipeline:
            info = pipeline.get_info()
            print(f"✅ Loaded {info['document_count']} documents")
    
    else:
        print("❌ Invalid choice")

if __name__ == "__main__":
    main()