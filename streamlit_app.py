"""
Simple Streamlit frontend for AI-Powered Knowledge Base.
"""

# Set environment variables to prevent multiprocessing issues
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import streamlit as st
import logging
from typing import List
from pathlib import Path
import tempfile
import time

from config import config
from document_processor import DocumentProcessor
from rag_pipeline import RAGPipeline, RAGResponse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="AI Knowledge Base",
    page_icon="📚",
    layout="wide"
)

# Custom CSS for dark theme
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 600;
        text-align: center;
        margin-bottom: 2rem;
        color: #ffffff;
        border-bottom: 2px solid #4f46e5;
        padding-bottom: 1rem;
    }
    
    .section-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: #ffffff;
        margin: 1.5rem 0 1rem 0;
        border-left: 4px solid #4f46e5;
        padding-left: 1rem;
    }
    
    .metric-container {
        background-color: #1f2937;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #374151;
        margin: 0.5rem 0;
    }
    
    .result-content {
        font-size: 0.875rem;
        line-height: 1.5;
        color: #f9fafb;
        margin: 0.5rem 0;
    }
    
    .confidence-high { color: #10b981; font-weight: 600; }
    .confidence-medium { color: #f59e0b; font-weight: 600; }
    .confidence-low { color: #ef4444; font-weight: 600; }
    
    .completeness-card {
        background: linear-gradient(135deg, #1f2937 0%, #374151 100%);
        border-radius: 0.75rem;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid #4f46e5;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    .completeness-header {
        display: flex;
        align-items: center;
        margin-bottom: 1rem;
    }
    
    .completeness-icon {
        font-size: 1.5rem;
        margin-right: 0.75rem;
    }
    
    .completeness-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: #ffffff;
    }
    
    .completeness-status {
        padding: 0.5rem 1rem;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.875rem;
        margin-left: auto;
    }
    
    .status-complete {
        background-color: #10b981;
        color: #ffffff;
    }
    
    .status-incomplete {
        background-color: #f59e0b;
        color: #ffffff;
    }
    
    .status-poor {
        background-color: #ef4444;
        color: #ffffff;
    }
    
    .missing-aspects {
        margin: 1rem 0;
    }
    
    .missing-aspect {
        background-color: #374151;
        padding: 0.75rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #f59e0b;
    }
    
    .enrichment-suggestion {
        background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%);
        border-radius: 0.75rem;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid #60a5fa;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    .suggestion-header {
        display: flex;
        align-items: center;
        margin-bottom: 1rem;
    }
    
    .suggestion-icon {
        font-size: 1.25rem;
        margin-right: 0.75rem;
    }
    
    .suggestion-title {
        font-size: 1.125rem;
        font-weight: 600;
        color: #ffffff;
    }
    
    .priority-badge {
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.75rem;
        margin-left: auto;
    }
    
    .priority-high {
        background-color: #ef4444;
        color: #ffffff;
    }
    
    .priority-medium {
        background-color: #f59e0b;
        color: #ffffff;
    }
    
    .priority-low {
        background-color: #10b981;
        color: #ffffff;
    }
    
    .action-item {
        background-color: rgba(255, 255, 255, 0.1);
        padding: 0.75rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 3px solid #60a5fa;
    }
    
    .coverage-score {
        display: flex;
        align-items: center;
        margin: 1rem 0;
    }
    
    .coverage-label {
        font-weight: 600;
        margin-right: 1rem;
        color: #ffffff;
    }
    
    .coverage-bar {
        flex: 1;
        height: 8px;
        background-color: #374151;
        border-radius: 4px;
        overflow: hidden;
    }
    
    .coverage-fill {
        height: 100%;
        background: linear-gradient(90deg, #ef4444 0%, #f59e0b 50%, #10b981 100%);
        transition: width 0.3s ease;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main application function."""
    st.markdown("<h1 class='main-header'>AI-Powered Knowledge Base</h1>", unsafe_allow_html=True)
    
    # Initialize components
    if 'document_processor' not in st.session_state:
        with st.spinner("Initializing AI components..."):
            st.session_state.document_processor = DocumentProcessor()
            st.session_state.rag_pipeline = RAGPipeline(st.session_state.document_processor)
        st.success("Components initialized successfully!")
    
    # Sidebar
    with st.sidebar:
        st.markdown("<div class='section-header'>System Status</div>", unsafe_allow_html=True)
        
        if st.session_state.document_processor:
            stats = st.session_state.document_processor.get_stats()
            # st.markdown("<div class='metric-container'>", unsafe_allow_html=True)
            total_docs = stats['total_chunks'] if stats['uploaded_files'] > 0 else 0
            st.metric("Total Documents", total_docs)
            st.metric("Uploaded Files", stats['uploaded_files'])
            st.metric("Vector Dimension", stats['dimension'])
            st.metric("Total Vectors", stats['total_vectors'])
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Add rebuild button if there's inconsistency
            if stats['total_chunks'] != stats['total_vectors']:
                st.warning("Index inconsistency detected!")
                if st.button("Rebuild Index", type="secondary"):
                    with st.spinner("Rebuilding index..."):
                        result = st.session_state.document_processor.rebuild_index()
                        if result['success']:
                            st.success(f"✅ {result['message']}")
                            st.rerun()
                        else:
                            st.error(f"❌ {result['message']}")
            
            # Add clear all data button
            if stats['total_chunks'] > 0 or stats['uploaded_files'] > 0:
                st.markdown("---")
                if st.button("Clear All Data", type="secondary"):
                    with st.spinner("Clearing all data..."):
                        result = st.session_state.document_processor.delete_all_documents()
                        if result['success']:
                            st.success(f"✅ {result['message']}")
                            st.rerun()
                        else:
                            st.error(f"❌ {result['message']}")
            
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["Upload Documents", "Ask Questions", "System Info"])
    
    with tab1:
        render_upload_tab()
    
    with tab2:
        render_search_tab()
    
    with tab3:
        render_stats_tab()


def render_upload_tab():
    """Render document upload tab."""
    st.markdown("<div class='section-header'>Upload Documents</div>", unsafe_allow_html=True)
    
    # File upload
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=['txt', 'md', 'pdf', 'docx', 'doc'],
        accept_multiple_files=True,
        help="Upload text documents to build your knowledge base"
    )
    
    if uploaded_files and st.button("Process Documents", type="primary"):
        process_files(uploaded_files)
    
    # Show uploaded files
    uploaded_files_list = st.session_state.document_processor.get_uploaded_files()
    if uploaded_files_list:
        st.markdown("<div class='section-header'>Uploaded Files</div>", unsafe_allow_html=True)
        
        # Delete all button
        if st.button("Delete All Files", type="secondary"):
            delete_all_files()
        
        # Individual files
        for filename in uploaded_files_list:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.text(f"• {filename}")
            with col2:
                if st.button("Delete", key=f"delete_{filename}", type="secondary"):
                    delete_file(filename)


def process_files(uploaded_files):
    """Process uploaded files."""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, uploaded_file in enumerate(uploaded_files):
        status_text.text(f"Processing {uploaded_file.name}...")
        
        # Save file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name
        
        try:
            # Process document
            result = st.session_state.document_processor.process_document(tmp_file_path, uploaded_file.name)
            
            if result['success']:
                st.success(f"✅ Processed: {uploaded_file.name} ({result['chunks']} chunks)")
            else:
                st.error(f"❌ Error: {result['message']}")
        
        except Exception as e:
            st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")
        
        finally:
            # Clean up temp file
            if os.path.exists(tmp_file_path):
                os.unlink(tmp_file_path)
        
        progress_bar.progress((i + 1) / len(uploaded_files))
    
    status_text.text("Processing complete!")
    progress_bar.empty()
    time.sleep(1)
    st.rerun()


def delete_file(filename):
    """Delete a single file."""
    try:
        result = st.session_state.document_processor.delete_document(filename)
        if result['success']:
            st.success(f"✅ Deleted: {filename}")
        else:
            st.error(f"❌ Error: {result['message']}")
        st.rerun()
    except Exception as e:
        st.error(f"❌ Error deleting {filename}: {str(e)}")


def delete_all_files():
    """Delete all files."""
    uploaded_files = st.session_state.document_processor.get_uploaded_files()
    if not uploaded_files:
        st.warning("No files to delete")
        return
    
    deleted_count = 0
    for filename in uploaded_files:
        try:
            result = st.session_state.document_processor.delete_document(filename)
            if result['success']:
                deleted_count += 1
        except Exception as e:
            st.error(f"❌ Error deleting {filename}: {str(e)}")
    
    if deleted_count > 0:
        st.success(f"✅ Deleted {deleted_count} files")
    else:
        st.error("❌ No files were deleted")
    
    st.rerun()


def render_search_tab():
    """Render search tab."""
    st.markdown("<div class='section-header'>Ask Questions</div>", unsafe_allow_html=True)
    
    # Search input
    query = st.text_input(
        "Enter your question:",
        placeholder="e.g., What is machine learning?",
        help="Ask questions about the uploaded documents. Press Enter to search.",
        key="search_query"
    )
    
    # Search button below the input
    if st.button("Search", type="primary"):
        if query:
            perform_search(query)
        else:
            st.warning("Please enter a question to search.")


def perform_search(query):
    """Perform search and display results."""
    with st.spinner("Searching documents..."):
        try:
            response = st.session_state.rag_pipeline.generate_answer(query)
            
            # Display answer
            st.markdown("<div class='section-header'>AI Answer</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='result-content'>{response.answer}</div>", unsafe_allow_html=True)
            
            # Display completeness analysis
            display_completeness_analysis(response.completeness_analysis)
            
            # Display enrichment suggestions
            display_enrichment_suggestions(response.enrichment_suggestions)
            
            # Display search results
            if response.search_results:
                st.markdown("<div class='section-header'>Search Results</div>", unsafe_allow_html=True)
                for i, result in enumerate(response.search_results, 1):
                    with st.expander(f"Result {i} - {result.filename} (Similarity: {result.similarity:.2f})"):
                        st.markdown(result.content)
                        st.text(f"Source: {result.filename}")
            else:
                st.warning("No relevant documents found. Try uploading more documents or rephrasing your question.")
        
        except Exception as e:
            st.error(f"❌ Error during search: {str(e)}")


def render_stats_tab():
    """Render system statistics tab."""
    st.markdown("<div class='section-header'>System Information</div>", unsafe_allow_html=True)
    
    if st.session_state.document_processor:
        stats = st.session_state.document_processor.get_stats()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("<div class='metric-container'>", unsafe_allow_html=True)
            st.metric("Total Chunks", stats['total_chunks'])
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            st.markdown("<div class='metric-container'>", unsafe_allow_html=True)
            st.metric("Uploaded Files", stats['uploaded_files'])
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col3:
            st.markdown("<div class='metric-container'>", unsafe_allow_html=True)
            st.metric("Vector Dimension", stats['dimension'])
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col4:
            st.markdown("<div class='metric-container'>", unsafe_allow_html=True)
            st.metric("Total Vectors", stats['total_vectors'])
            st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='section-header'>Configuration</div>", unsafe_allow_html=True)
        st.markdown("<div class='metric-container'>", unsafe_allow_html=True)
        st.json({
            "embedding_model": config.embedding_model,
            "max_search_results": config.max_search_results,
            "similarity_threshold": config.similarity_threshold,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "supported_extensions": list(config.supported_extensions)
        })
        st.markdown("</div>", unsafe_allow_html=True)


def display_completeness_analysis(completeness):
    """Display completeness analysis in a simple format."""
    st.markdown("<div class='section-header'>Completeness Analysis</div>", unsafe_allow_html=True)
    
    # Determine status
    if completeness.is_complete:
        status_text = "Complete"
        icon = "✅"
    elif completeness.coverage_score >= 0.5:
        status_text = "Partially Complete"
        icon = "⚠️"
    else:
        status_text = "Incomplete"
        icon = "❌"
    
    # Simple display without cards/boxes
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"**Answer Completeness:** {icon} {status_text}")
    
    with col2:
        st.markdown(f"**Coverage Score:** {int(completeness.coverage_score * 100)}%")
    
    with col3:
        st.markdown(f"**Confidence Level:** {completeness.confidence_level}")
    
    # Missing aspects if any
    if completeness.missing_aspects:
        st.markdown("**Missing Information:**")
        for aspect in completeness.missing_aspects:
            st.markdown(f"• {aspect}")


def display_enrichment_suggestions(suggestions):
    """Display enrichment suggestions in an immersive way."""
    if not suggestions:
        return
    
    st.markdown("<div class='section-header'>Enrichment Suggestions</div>", unsafe_allow_html=True)
    
    for suggestion in suggestions:
        # Determine priority styling
        if suggestion.priority.lower() == "high":
            priority_color = "🔴"
            priority_bg = "#ef4444"
        elif suggestion.priority.lower() == "medium":
            priority_color = "🟡"
            priority_bg = "#f59e0b"
        else:
            priority_color = "🟢"
            priority_bg = "#10b981"
        
        # Create suggestion card using Streamlit components
        with st.container():
            st.markdown(f"""
            <div class='enrichment-suggestion'>
                <div class='suggestion-header'>
                    <span class='suggestion-icon'>💡</span>
                    <span class='suggestion-title'>{suggestion.suggestion_type}</span>
                    <span class='priority-badge' style='background-color: {priority_bg}; color: white; padding: 0.25rem 0.75rem; border-radius: 9999px; font-weight: 600; font-size: 0.75rem;'>{priority_color} {suggestion.priority}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Description
            st.markdown(f"**{suggestion.description}**")
            
            # Recommended actions
            st.markdown("**Recommended Actions:**")
            for action in suggestion.specific_actions:
                st.markdown(f"• {action}")
            
            st.markdown("---")


if __name__ == "__main__":
    main()