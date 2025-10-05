# AI-Powered Knowledge Base

A local RAG (Retrieval-Augmented Generation) system for document search and AI-powered answers with intelligent relevance detection.

## Features

- **Document Upload**: Support for PDF, TXT, and MD files
- **Natural Language Search**: Ask questions in plain English
- **AI-Generated Answers**: Intelligent responses using document content
- **Relevance Detection**: Automatically filters out irrelevant queries
- **Completeness Analysis**: Detects missing information and suggests enrichment
- **Local Processing**: All models run locally, no external API calls

## Quick Start

1. **Install Dependencies**
   ```bash
   # Install uv (if not already installed)
   curl -LsSf https://astral.sh/uv/install.sh | sh
   
   # Install project dependencies
   uv sync
   ```

2. **Run the Application**
   ```bash
   uv run python main.py
   ```

3. **Access the Interface**
   - Open your browser to `http://localhost:8501`
   - Upload documents in the sidebar
   - Ask questions in the search box

## Architecture

- **Frontend**: Streamlit web interface
- **Backend**: Python with FAISS vector database
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **LLM**: Simple text generation (no heavy models)
- **Package Manager**: uv

## File Structure

```
├── main.py                 # Application launcher
├── streamlit_app.py       # Web interface
├── document_processor.py  # Document processing & search
├── rag_pipeline.py        # RAG pipeline & answer generation
├── config.py             # Configuration settings
├── pyproject.toml        # Project dependencies
├── sample_docs/          # Sample documents for testing
├── uploads/              # Uploaded documents storage
└── vector_db/            # FAISS vector database
```

## Configuration

Key settings in `config.py`:
- `similarity_threshold`: Minimum similarity for search results (0.1)
- `max_search_results`: Maximum results to return (5)
- `chunk_size`: Document chunk size for processing (500)

## Usage

1. **Upload Documents**: Use the sidebar to upload PDF, TXT, or MD files
2. **Search**: Enter natural language questions in the search box
3. **Review Results**: Get AI-generated answers with source references
4. **Manage Files**: Delete uploaded files or clear all data as needed

## Technical Details

- **Vector Database**: FAISS with L2 distance similarity
- **Chunking**: Paragraph-based with sentence splitting for large content
- **Search**: Pure vector similarity with relevance detection
- **Relevance Filtering**: Automatically detects and filters irrelevant queries
- **Memory Management**: Optimized for local processing without GPU requirements

## Smart Features

### Relevance Detection
The system automatically detects when queries are irrelevant to uploaded documents:
- **Irrelevant queries** (e.g., "weather in delhi") → Returns "No relevant information found"
- **Relevant queries** (e.g., "multi threading in python") → Returns AI-generated answers

### Realistic Similarity Scores
- Uses L2 distance for accurate similarity calculation
- Similarity scores range from 0.1 to 0.9 (realistic values)
- Proper ranking and differentiation between results

## Requirements

- Python 3.13+
- uv package manager
- 2GB+ RAM (for embedding model)
- No GPU required

## Troubleshooting

- **Port in use**: Kill existing Streamlit processes or use a different port
- **Memory issues**: Reduce `chunk_size` in config.py
- **Slow performance**: Ensure CPU-only mode is enabled (default)
- **No results**: Check if documents are uploaded and relevant to your query
- **Index issues**: Delete `vector_db/` folder and restart to rebuild index

## Sample Documents

The system includes sample documents for testing:
- `python_best_practices.md` - Python coding guidelines
- `fastapi_guide.md` - FastAPI framework guide
- `ml_fundamentals.md` - Machine learning basics

## Example Queries

**Relevant to sample documents:**
- "What is multi-threading in Python?"
- "How does FastAPI work?"
- "Explain machine learning concepts"

**Irrelevant queries (will be filtered):**
- "What's the weather today?"
- "How to cook pasta?"
- "Stock market prices"# ai-knowledge-base
