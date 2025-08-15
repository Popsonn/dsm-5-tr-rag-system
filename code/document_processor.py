# document_processor.py
"""
Document processing pipeline: Split markdown files and prepare for RAG system.
Combines document splitting and chunk preparation functionality.
"""

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pathlib import Path
import json
import uuid

GLOBAL_CHAPTER_TITLE = "Trauma and Stressor-Related Disorder"

class DocumentProcessor:
    def __init__(self, max_chunk_size=2500, chunk_overlap=100):
        """
        Initialize document processor for medical markdown files.
        
        Args:
            max_chunk_size (int): Maximum size for secondary splitting
            chunk_overlap (int): Overlap between chunks for secondary splitting
        """
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Split on # and ## headers
        self.headers_to_split_on = [
            ("#", "Main Title"),
            ("##", "Section"),
        ]
        
        # Initialize splitters
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False
        )
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.max_chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def split_document(self, markdown_text, filename=None):
        """Split a single markdown document."""
        # Initial split by headers
        #disorder_name = None
        #if filename:
            #disorder_name = filename.replace('.md', '')
        md_header_splits = self.markdown_splitter.split_text(markdown_text)
        
        final_splits = []

        for doc in md_header_splits:
            # Add filename to metadata
            if filename:
                doc.metadata['source_file'] = filename
            
            # Add the global chapter title to ALL chunks
            doc.metadata['chapter_title'] = GLOBAL_CHAPTER_TITLE # <--- ADD THIS LINE
            #doc.metadata['disorder_name'] = disorder_name

            # Secondary splitting if needed
            if len(doc.page_content) > self.max_chunk_size:
                sub_splits = self.text_splitter.split_documents([doc])
                # Ensure the added metadata propagates to sub_splits as well
                for sub_doc in sub_splits:
                    # LangChain's split_documents on an existing Document generally copies metadata
                    # but an explicit update is safer to ensure GLOBAL_CHAPTER_TITLE is there
                    # as well as other existing metadata like 'Main Title', 'Section'.
                    sub_doc.metadata.update(doc.metadata) 
                final_splits.extend(sub_splits)
            else:
                final_splits.append(doc)
        
        return final_splits
    
    def process_directory(self, data_dir):
        """Process all markdown files in a directory."""
        all_splits = []
        data_path = Path(data_dir)
        
        if not data_path.exists():
            raise FileNotFoundError(f"Directory not found: {data_dir}")
        
        md_files = list(data_path.glob("*.md"))
        
        if not md_files:
            print(f"No .md files found in {data_dir}")
            return all_splits
        
        print(f"Found {len(md_files)} markdown files:")
        
        for md_file in md_files:
            print(f"  - {md_file.name}")
            
            try:
                with open(md_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                splits = self.split_document(content, md_file.name)
                all_splits.extend(splits)
                
                print(f"    → Generated {len(splits)} chunks")
                
            except Exception as e:
                print(f"    → Error processing {md_file.name}: {e}")
        
        print(f"\nTotal chunks generated: {len(all_splits)}")
        return all_splits
    
    def get_summary(self, splits):
        """Get processing summary."""
        summary = {
            'total_chunks': len(splits),
            'files': {},
            'sections': {},
            'size_stats': {
                'min': float('inf') if splits else 0,
                'max': 0,
                'avg': 0,
                'total': 0
            }
        }
        
        sizes = []
        
        for doc in splits:
            size = len(doc.page_content)
            sizes.append(size)
            
            # File stats
            source_file = doc.metadata.get('source_file', 'Unknown')
            summary['files'][source_file] = summary['files'].get(source_file, 0) + 1
            
            # Section stats
            section = doc.metadata.get('Section', 'No Section')
            summary['sections'][section] = summary['sections'].get(section, 0) + 1
        
        # Size stats
        if sizes:
            summary['size_stats']['min'] = min(sizes)
            summary['size_stats']['max'] = max(sizes)
            summary['size_stats']['avg'] = sum(sizes) // len(sizes)
            summary['size_stats']['total'] = sum(sizes)
        
        return summary
    
    def save_chunks(self, splits, output_file="processed_chunks.json"):
        """Save processed chunks for RAG system."""
        chunks_data = []
        
        for i, doc in enumerate(splits):
            chunk_data = {
                'id': str(uuid.uuid4()),
                'content': doc.page_content,
                'metadata': dict(doc.metadata),
                'size': len(doc.page_content)
            }
            chunks_data.append(chunk_data)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(chunks_data, f, indent=2, ensure_ascii=False)
        
        print(f"Chunks saved to {output_file}")
        return chunks_data

def process_documents(data_dir="data", max_chunk_size=800, chunk_overlap=50, save_json=True):
    """
    Main function to process documents.
    
    Args:
        data_dir (str): Directory containing .md files
        max_chunk_size (int): Maximum chunk size
        chunk_overlap (int): Chunk overlap
        save_json (bool): Whether to save chunks to JSON
        
    Returns:
        tuple: (splits, summary)
    """
    print("=== Medical Document Processing for RAG System ===\n")
    
    processor = DocumentProcessor(max_chunk_size, chunk_overlap)
    
    try:
        # Process documents
        print("Processing documents...")
        splits = processor.process_directory(data_dir)
        summary = processor.get_summary(splits)
        
        # Display summary
        print("\n=== PROCESSING SUMMARY ===")
        print(f"Total chunks created: {summary['total_chunks']}")
        print(f"Total content size: {summary['size_stats']['total']:,} characters")
        print(f"Average chunk size: {summary['size_stats']['avg']} characters")
        print(f"Chunk size range: {summary['size_stats']['min']} - {summary['size_stats']['max']} characters")
        
        print(f"\n=== FILES PROCESSED ===")
        for filename, chunk_count in summary['files'].items():
            print(f" {filename}: {chunk_count} chunks")
        
        print(f"\n=== SECTIONS FOUND ===")
        for section, chunk_count in summary['sections'].items():
            print(f" {section}: {chunk_count} chunks")
        
        # Show example chunks
        print(f"\n=== EXAMPLE CHUNKS ===")
        for i, doc in enumerate(splits[:3]):
            print(f"\nChunk {i+1}:")
            print(f" Source: {doc.metadata.get('source_file', 'Unknown')}")
            print(f" Section: {doc.metadata.get('Section', 'No Section')}")
            print(f" Size: {len(doc.page_content)} characters")
            preview = doc.page_content[:150].replace('\n', ' ').strip()
            if len(doc.page_content) > 150:
                preview += "..."
            print(f" Preview: {preview}")
        
        # Save chunks if requested
        if save_json and splits:
            processor.save_chunks(splits)
            print(f"\n=== READY FOR RAG SYSTEM ===")
            print(f"Processed {len(splits)} chunks ready for embedding and vector storage")
        
        return splits, summary
        
    except Exception as e:
        print(f"Error: {e}")
        return [], {}

if __name__ == "__main__":
    splits, summary = process_documents()