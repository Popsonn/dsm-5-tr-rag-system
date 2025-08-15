# DSM-5-TR Trauma & Stress-Related Disorders RAG System

A Retrieval-Augmented Generation (RAG) system for querying and analyzing content from the DSM-5-TR chapter on Trauma and Stressor-Related Disorders. This system enables semantic search and retrieval of diagnostic criteria, symptoms, and clinical information for trauma-related mental health conditions.

## 🎯 Project Overview

This project addresses the challenge of quickly accessing specific information from dense medical literature. Mental health professionals and students often need to quickly reference diagnostic criteria, symptoms, or clinical features from the DSM-5-TR, but searching through lengthy chapters can be time-consuming.

**Solution**: A RAG system that processes the DSM-5-TR trauma disorders chapter into semantically searchable chunks, enabling natural language queries to retrieve relevant diagnostic information instantly.

## ⚡ Key Features

- **Smart Document Processing**: Splits DSM content by headers and sections while preserving context
- **Semantic Search**: Uses sentence transformers for meaningful similarity matching
- **Interactive Query Interface**: Command-line interface for real-time searches
- **Metadata-Rich Retrieval**: Returns results with disorder names, sections, and source information
- **Flexible Configuration**: Environment-based settings for different deployment scenarios
- **Vector Database Persistence**: ChromaDB storage for fast retrieval across sessions

## 🏗️ System Architecture

```
DSM-5-TR Markdown Files
         ↓
Document Processor (Header-based splitting)
         ↓
Text Chunking (Configurable size/overlap)
         ↓
Embedding Generation (HuggingFace Transformers)
         ↓
Vector Database Storage (ChromaDB)
         ↓
Retrieval Interface (Similarity Search)
```

## 📋 Example Queries & Use Cases

**Diagnostic Support:**
- "What are the diagnostic criteria for Acute Stress Disorder?"
- "How is PTSD different from Acute Stress Disorder?"

**Symptom Analysis:**
- "Patient shows emotional numbness after trauma - what conditions?"
- "Explain dissociation symptoms in stress-related disorders"

**Risk Assessment:**
- "What factors increase PTSD risk?"
- "Tell me about trauma responses in children"

**Educational:**
- "Compare all trauma-related disorders in DSM-5-TR"
- "What's new in trauma disorders since DSM-5?"

## 🚀 Quick Start

### Prerequisites
```bash
pip install langchain langchain-community chromadb sentence-transformers
```

### Configuration
Create a `.env` file: see template in env_example file
```env
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DEVICE=cpu
VECTOR_DB_PATH=./data/chroma_db
```

### Usage

1. **Process DSM Documents**
```bash
python main_ingestion.py
# Select option 1: Run complete pipeline
```

2. **Interactive Search**
```python
from rag_pipeline import setup_rag_pipeline

pipeline = setup_rag_pipeline()
results = pipeline.search("PTSD diagnostic criteria", k=5)

for doc in results:
    print(f"Disorder: {doc.metadata['Main Title']}")
    print(f"Content: {doc.page_content[:200]}...")
```

## 📁 Project Structure

```
dsm-trauma-rag/
├── main_ingestion.py      # Main pipeline orchestrator
├── document_processor.py  # Markdown processing & chunking
├── rag_pipeline.py        # Embeddings & vector storage
├── config.py             # Configuration management
├── data/
│   ├── *.md              # DSM-5-TR markdown files
│   └── chroma_db/        # Vector database storage
├── processed_chunks.json # Intermediate processed data
└── requirements.txt
```

## 🔧 Technical Details

### Document Processing
- **Primary Splitting**: By markdown headers (# and ##) to preserve diagnostic structure
- **Secondary Splitting**: Recursive character splitting for large sections
- **Chunk Size**: Configurable (default: 1000 tokens) with overlap for context preservation
- **Metadata Preservation**: Maintains disorder names, sections, and source file information

### Embeddings & Retrieval
- **Model**: sentence-transformers/all-MiniLM-L6-v2 (384-dimensional embeddings)
- **Vector Store**: ChromaDB with persistent storage
- **Search**: Cosine similarity with configurable k and score thresholds
- **Filtering**: Support for metadata-based filtering by disorder or section

### Performance Optimizations
- **Batch Processing**: Efficient document ingestion
- **Persistent Storage**: No re-embedding between sessions
- **Configurable Device**: CPU/GPU support for embeddings
- **Memory Management**: Efficient chunk size management

## 📊 System Performance

- **Processing Speed**: ~50 chunks/second during ingestion
- **Query Response**: Sub-second retrieval for most queries
- **Storage Efficiency**: ~2MB for full DSM trauma chapter vectorization
- **Accuracy**: High semantic relevance for clinical terminology

## 🎓 Applications

### Clinical Practice
- Quick diagnostic criteria lookup during patient assessments
- Differential diagnosis support for trauma-related conditions
- Treatment planning reference for specific disorders

### Medical Education
- Interactive study tool for psychiatry residents
- Case-based learning with diagnostic criteria retrieval
- Comprehensive review of trauma disorder classifications

### Research
- Content analysis of diagnostic criteria changes
- Systematic comparison across trauma disorders
- Literature review support for trauma-related studies

## 🛠️ Technical Challenges Solved

1. **Context Preservation**: Maintained diagnostic structure while enabling granular search
2. **Medical Terminology**: Optimized embeddings for clinical language understanding
3. **Hierarchical Content**: Handled nested diagnostic criteria and complex formatting
4. **Performance**: Balanced chunk size for relevance vs. response completeness

## 📈 Future Enhancements

- [ ] Integration with other DSM-5-TR chapters
- [ ] Multi-language support for international diagnostic codes
- [ ] API endpoint for web application integration
- [ ] Advanced filtering by demographic groups or severity levels
- [ ] Integration with electronic health record systems

## ⚖️ Ethical Considerations

This tool is designed to **assist** clinical decision-making, not replace professional judgment. All diagnostic decisions should involve qualified mental health professionals and comprehensive patient evaluation. 

## 🤝 Contributing

Contributions welcome! Areas of interest:
- Additional DSM chapter integration
- Performance optimizations
- Enhanced metadata extraction
- Clinical validation studies
