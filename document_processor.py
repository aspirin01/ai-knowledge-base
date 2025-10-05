"""
Document processing and vector storage using FAISS.
"""

import os
import pickle
import logging
from typing import List, Dict, Any, Tuple
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from config import config

logger = logging.getLogger(__name__)


class DocumentChunk:
    """Represents a chunk of a document."""
    
    def __init__(self, content: str, metadata: Dict[str, Any]):
        self.content = content
        self.metadata = metadata
        self.filename = metadata.get('filename', '')
        self.doc_id = metadata.get('doc_id', '')


class VectorStore:
    """FAISS-based vector store."""
    
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = None
        self.chunks: List[DocumentChunk] = []
        self._initialize_index()
        self._load_existing_data()
    
    def _initialize_index(self):
        """Initialize FAISS index."""
        try:
            if os.path.exists(config.faiss_index_path):
                self.index = faiss.read_index(config.faiss_index_path)
                logger.info(f"Loaded existing FAISS index with {self.index.ntotal} vectors")
            else:
                # Use L2 distance for better similarity calculation
                self.index = faiss.IndexFlatL2(self.dimension)
                logger.info(f"Created new FAISS index with dimension {self.dimension}")
        except Exception as e:
            logger.error(f"Error initializing FAISS index: {str(e)}")
            self.index = faiss.IndexFlatL2(self.dimension)
    
    def _load_existing_data(self):
        """Load existing chunks metadata."""
        metadata_path = f"{config.faiss_index_path}.metadata"
        try:
            if os.path.exists(metadata_path):
                with open(metadata_path, 'rb') as f:
                    self.chunks = pickle.load(f)
                logger.info(f"Loaded {len(self.chunks)} existing chunks")
        except Exception as e:
            logger.error(f"Error loading metadata: {str(e)}")
            self.chunks = []
    
    def _save_data(self):
        """Save index and metadata."""
        try:
            faiss.write_index(self.index, config.faiss_index_path)
            metadata_path = f"{config.faiss_index_path}.metadata"
            with open(metadata_path, 'wb') as f:
                pickle.dump(self.chunks, f)
            logger.info("Saved FAISS index and metadata")
        except Exception as e:
            logger.error(f"Error saving data: {str(e)}")
    
    def save_index(self):
        """Public method to save the index and metadata."""
        self._save_data()
    
    def add_vectors(self, embeddings: np.ndarray, chunks: List[DocumentChunk]):
        """Add vectors and chunks to the store."""
        try:
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings.astype('float32'))
            self.chunks.extend(chunks)
            self._save_data()
            logger.info(f"Added {len(chunks)} chunks to vector store")
        except Exception as e:
            logger.error(f"Error adding vectors: {str(e)}")
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[DocumentChunk, float]]:
        """Search for similar vectors."""
        try:
            query_embedding = query_embedding.reshape(1, -1)
            
            # For L2 distance, we don't normalize
            scores, indices = self.index.search(query_embedding.astype('float32'), k)
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.chunks) and idx >= 0:  # Valid index check
                    chunk = self.chunks[idx]
                    # Convert L2 distance to similarity (lower distance = higher similarity)
                    # Normalize distance to 0-1 range where 0 = identical, 1 = very different
                    similarity = max(0.0, min(1.0, 1.0 - (float(score) / 2.0)))
                    results.append((chunk, similarity))
            
            return results
        except Exception as e:
            logger.error(f"Error searching vectors: {str(e)}")
            return []


class DocumentProcessor:
    """Handles document processing and vector storage."""
    
    def __init__(self):
        # Initialize embedding model with proper device handling
        try:
            # Force CPU usage from the start and disable multiprocessing
            import os
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            os.environ['TOKENIZERS_PARALLELISM'] = 'false'  # Disable tokenizer parallelism
            
            self.embedding_model = SentenceTransformer(config.embedding_model, device='cpu')
        except Exception as e:
            logger.error(f"Error initializing embedding model: {str(e)}")
            # Try without device specification
            self.embedding_model = SentenceTransformer(config.embedding_model)
        
        self.vector_store = VectorStore(dimension=self.embedding_model.get_sentence_embedding_dimension())
        logger.info("Document processor initialized")
    
    def _read_document(self, file_path: str) -> str:
        """Read document content based on file extension."""
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        
        if extension == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        elif extension == '.md':
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        elif extension == '.pdf':
            try:
                import fitz  # PyMuPDF
                doc = fitz.open(file_path)
                text = ""
                for page_num in range(doc.page_count):
                    page = doc[page_num]
                    text += page.get_text()
                doc.close()
                return text.strip()
            except ImportError:
                return "PDF support not available. Please install PyMuPDF: pip install PyMuPDF"
            except Exception as e:
                return f"Error reading PDF file: {str(e)}"
        else:
            # For other formats, try to read as text
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            except:
                return f"Could not read {extension} file. Please convert to .txt or .md format."
    
    def _chunk_text(self, text: str, filename: str) -> List[DocumentChunk]:
        """Split text into chunks while preserving formatting and structure."""
        import re
        
        # Clean up the text first
        text = self._clean_text_for_chunking(text)
        
        chunks = []
        
        # For PDFs, try to find actual content sections
        if filename.lower().endswith('.pdf'):
            chunks = self._chunk_pdf_content(text, filename)
        else:
            # For other formats, use section-based chunking
            sections = re.split(r'\n(?=#{1,6}\s)', text)
            
            for section in sections:
                if not section.strip():
                    continue
                    
                # Skip table of contents sections
                if self._is_table_of_contents(section):
                    continue
                    
                # Process each section
                section_chunks = self._chunk_section(section, filename, len(chunks))
                chunks.extend(section_chunks)
        
        return chunks
    
    def _clean_text_for_chunking(self, text: str) -> str:
        """Clean text before chunking."""
        import re
        
        # Remove page numbers and headers/footers
        text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
        # Remove lines that are just dots or dashes
        text = re.sub(r'^\s*[\.\-]+\s*$', '', text, flags=re.MULTILINE)
        # Remove excessive dots in table of contents style
        text = re.sub(r'\.{3,}', '...', text)
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        return text.strip()
    
    def _is_table_of_contents(self, section: str) -> bool:
        """Check if a section is a table of contents."""
        import re
        
        # Look for TOC patterns
        toc_patterns = [
            r'table\s+of\s+contents',
            r'contents',
            r'^\s*\d+\.\d+\.\d+\s+.*\.{3,}\s*\d+',  # 11.3 Section Name ... 89
            r'^\s*\d+\.\d+\s+.*\.{3,}\s*\d+',        # 11.3 Section ... 89
            r'^\s*\d+\s+.*\.{3,}\s*\d+',             # 11 Section ... 89
        ]
        
        section_lower = section.lower()
        for pattern in toc_patterns:
            if re.search(pattern, section_lower, re.MULTILINE):
                return True
        
        # Check if section is mostly page numbers and dots
        lines = section.split('\n')
        toc_lines = 0
        for line in lines:
            if re.match(r'^\s*\d+\.\d+\.\d+\s+.*\.{3,}\s*\d+\s*$', line.strip()):
                toc_lines += 1
        
        # If more than 30% of lines look like TOC entries, skip it
        if len(lines) > 0 and toc_lines / len(lines) > 0.3:
            return True
            
        # Check for sections that are too short or contain mostly navigation
        if len(section.strip()) < 100:
            return True
            
        # Check for sections that contain mostly dots and numbers
        dot_count = section.count('.')
        if len(section) > 0 and dot_count / len(section) > 0.1:
            return True
            
        return False
    
    def _chunk_section(self, section: str, filename: str, chunk_offset: int) -> List[DocumentChunk]:
        """Chunk a section into appropriate sizes."""
        chunks = []
        
        # If section is small enough, use it as one chunk
        if len(section.strip()) <= config.chunk_size:
            metadata = {
                'filename': filename,
                'doc_id': f"{filename}_{chunk_offset + len(chunks)}",
                'chunk_id': f"{filename}_{chunk_offset + len(chunks)}",
                'section': section.split('\n')[0][:50] if section.split('\n') else 'Unknown'
            }
            chunks.append(DocumentChunk(section.strip(), metadata))
            return chunks
        
        # Split large sections by paragraphs
        paragraphs = section.split('\n\n')
        current_chunk = ""
        
        for paragraph in paragraphs:
            # If adding this paragraph would exceed chunk size, create a chunk
            if len(current_chunk) + len(paragraph) > config.chunk_size and current_chunk:
                metadata = {
                    'filename': filename,
                    'doc_id': f"{filename}_{chunk_offset + len(chunks)}",
                    'chunk_id': f"{filename}_{chunk_offset + len(chunks)}",
                    'section': section.split('\n')[0][:50] if section.split('\n') else 'Unknown'
                }
                chunks.append(DocumentChunk(current_chunk.strip(), metadata))
                current_chunk = paragraph
            else:
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
        
        # Add the last chunk if it has content
        if current_chunk.strip():
            metadata = {
                'filename': filename,
                'doc_id': f"{filename}_{chunk_offset + len(chunks)}",
                'chunk_id': f"{filename}_{chunk_offset + len(chunks)}",
                'section': section.split('\n')[0][:50] if section.split('\n') else 'Unknown'
            }
            chunks.append(DocumentChunk(current_chunk.strip(), metadata))
        
        return chunks
    
    def _chunk_pdf_content(self, text: str, filename: str) -> List[DocumentChunk]:
        """Special chunking for PDF content to avoid TOC and find actual content."""
        import re
        
        chunks = []
        
        # Split by lines and look for content patterns
        lines = text.split('\n')
        current_chunk = ""
        current_section = ""
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                if current_chunk:
                    current_chunk += "\n"
                continue
            
            # Skip TOC lines
            if self._is_toc_line(line):
                continue
            
            # Skip very short lines that are likely artifacts
            if len(line) < 5:
                continue
            
            # Look for section headers (like "11.4 Multi-threading")
            if re.match(r'^\d+\.\d+\s+[A-Z]', line):
                # If we have accumulated content, save it as a chunk
                if current_chunk.strip() and len(current_chunk.strip()) > 200:
                    metadata = {
                        'filename': filename,
                        'doc_id': f"{filename}_{len(chunks)}",
                        'chunk_id': f"{filename}_{len(chunks)}",
                        'section': current_section
                    }
                    chunks.append(DocumentChunk(current_chunk.strip(), metadata))
                
                # Start new section
                current_section = line
                current_chunk = line + "\n"
                continue
            
            # Add line to current chunk
            if current_chunk:
                current_chunk += line + "\n"
            else:
                current_chunk = line + "\n"
            
            # If chunk gets too large, split it intelligently
            if len(current_chunk) > config.chunk_size * 1.5:  # Allow larger chunks
                # Find a good place to split (end of paragraph or sentence)
                paragraphs = current_chunk.split('\n\n')
                if len(paragraphs) > 1:
                    # Take all but the last paragraph
                    chunk_content = '\n\n'.join(paragraphs[:-1])
                    metadata = {
                        'filename': filename,
                        'doc_id': f"{filename}_{len(chunks)}",
                        'chunk_id': f"{filename}_{len(chunks)}",
                        'section': current_section
                    }
                    chunks.append(DocumentChunk(chunk_content.strip(), metadata))
                    current_chunk = paragraphs[-1] + "\n"
                else:
                    # Split by sentences if no paragraphs
                    sentences = current_chunk.split('. ')
                    if len(sentences) > 2:
                        # Take all but the last sentence
                        chunk_content = '. '.join(sentences[:-1]) + '.'
                        metadata = {
                            'filename': filename,
                            'doc_id': f"{filename}_{len(chunks)}",
                            'chunk_id': f"{filename}_{len(chunks)}",
                            'section': current_section
                        }
                        chunks.append(DocumentChunk(chunk_content.strip(), metadata))
                        current_chunk = sentences[-1] + "\n"
        
        # Add the last chunk if it has substantial content
        if current_chunk.strip() and len(current_chunk.strip()) > 100:
            metadata = {
                'filename': filename,
                'doc_id': f"{filename}_{len(chunks)}",
                'chunk_id': f"{filename}_{len(chunks)}",
                'section': current_section
            }
            chunks.append(DocumentChunk(current_chunk.strip(), metadata))
        
        return chunks
    
    def _is_toc_line(self, line: str) -> bool:
        """Check if a line is a TOC entry."""
        import re
        
        # TOC patterns
        toc_patterns = [
            r'^\s*\d+\.\d+\.\d+\s+.*\.{3,}\s*\d+\s*$',  # 11.3 Section Name ... 89
            r'^\s*\d+\.\d+\s+.*\.{3,}\s*\d+\s*$',        # 11.3 Section ... 89
            r'^\s*\d+\s+.*\.{3,}\s*\d+\s*$',             # 11 Section ... 89
        ]
        
        for pattern in toc_patterns:
            if re.match(pattern, line):
                return True
        
        # Check for lines with excessive dots
        if line.count('.') > 5 and len(line) < 100:
            return True
            
        return False
    
    def process_document(self, file_path: str, filename: str) -> Dict[str, Any]:
        """Process a document and add it to the vector store."""
        try:
            # Save uploaded file to uploads directory
            upload_path = Path(config.upload_dir) / filename
            if not upload_path.exists():
                # Copy file to uploads directory if it's not already there
                import shutil
                shutil.copy2(file_path, upload_path)
            
            # Read document
            content = self._read_document(str(upload_path))
            if not content.strip():
                return {"success": False, "message": "Document is empty"}
            
            # Create chunks
            chunks = self._chunk_text(content, filename)
            if not chunks:
                return {"success": False, "message": "No valid chunks created"}
            
            # Generate embeddings
            chunk_texts = [chunk.content for chunk in chunks]
            embeddings = self.embedding_model.encode(chunk_texts)
            
            # Add to vector store
            self.vector_store.add_vectors(embeddings, chunks)
            
            return {
                "success": True,
                "message": f"Processed {len(chunks)} chunks from {filename}",
                "chunks": len(chunks),
                "file_path": str(upload_path)
            }
            
        except Exception as e:
            logger.error(f"Error processing document {filename}: {str(e)}")
            return {"success": False, "message": f"Error processing document: {str(e)}"}
    
    def search_documents(self, query: str) -> List[Dict[str, Any]]:
        """Search for relevant documents using vector similarity only."""
        try:
            # Normalize query for consistent processing
            normalized_query = self._normalize_query(query)
            
            # Generate query embedding
            query_embedding = self.embedding_model.encode([normalized_query])
            
            # Search vector store
            results = self.vector_store.search(query_embedding[0], config.max_search_results)
            
            # Format results with simple vector similarity
            formatted_results = []
            
            for chunk, similarity in results:
                # Filter out chunks that are likely TOC or navigation
                if self._is_likely_toc_chunk(chunk.content):
                    continue
                
                # Use only vector similarity, no hybrid scoring
                if similarity >= config.similarity_threshold:
                    formatted_results.append({
                        'content': chunk.content,
                        'filename': chunk.filename,
                        'similarity': similarity,
                        'metadata': chunk.metadata
                    })
            
            # Check if results are actually relevant
            if formatted_results:
                # Calculate average similarity
                avg_similarity = sum(r['similarity'] for r in formatted_results) / len(formatted_results)
                
                # If average similarity is too low, consider results irrelevant
                if avg_similarity < 0.15:  # Lower threshold for relevance
                    return []
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching documents: {str(e)}")
            return []
    
    def _normalize_query(self, query: str) -> str:
        """Normalize query for consistent processing."""
        import re
        
        # Remove common question prefixes
        query = re.sub(r'^(tell me about|what is|explain|describe|how does|what are)\s+', '', query.lower())
        
        # Remove question marks and extra whitespace
        query = re.sub(r'[?]+', '', query)
        query = re.sub(r'\s+', ' ', query)
        
        return query.strip()
    
    def _calculate_stemmed_score(self, query_words: set, content_lower: str) -> float:
        """Calculate score based on stemmed word matching."""
        try:
            # Simple stemming by removing common suffixes
            stemmed_query_words = set()
            for word in query_words:
                # Remove common suffixes
                stemmed = word
                for suffix in ['ing', 'ed', 's', 'es', 'ly', 'tion', 'sion']:
                    if word.endswith(suffix) and len(word) > len(suffix) + 2:
                        stemmed = word[:-len(suffix)]
                        break
                stemmed_query_words.add(stemmed)
                stemmed_query_words.add(word)  # Also keep original
            
            # Count matches
            matches = 0
            for word in stemmed_query_words:
                if word in content_lower:
                    matches += 1
            
            return matches / len(stemmed_query_words) if stemmed_query_words else 0
            
        except Exception:
            return 0
    
    def _generate_compound_variations(self, query_words: set, original_query: str) -> List[str]:
        """Generate compound term variations dynamically."""
        variations = []
        
        # Use original query to maintain word order
        words = original_query.split()
        
        # Generate variations for multi-word terms (in order)
        for i in range(len(words)):
            for j in range(i + 1, len(words) + 1):
                if j - i >= 2:  # Only for multi-word terms
                    # Create compound variations in the correct order
                    compound_term = ''.join(words[i:j])  # No separator
                    variations.append(compound_term)
                    
                    # Create hyphenated variations
                    hyphenated_term = '-'.join(words[i:j])
                    variations.append(hyphenated_term)
                    
                    # Create underscore variations
                    underscore_term = '_'.join(words[i:j])
                    variations.append(underscore_term)
        
        # Add individual word variations (stems)
        for word in words:
            if len(word) > 3:  # Only for longer words
                # Remove common suffixes
                stem_variations = [
                    word.rstrip('ing'),
                    word.rstrip('ed'),
                    word.rstrip('s'),
                    word.rstrip('ly')
                ]
                variations.extend([v for v in stem_variations if v != word and len(v) > 2])
        
        return list(set(variations))  # Remove duplicates
    
    def _is_likely_toc_chunk(self, content: str) -> bool:
        """Check if a chunk is likely a table of contents or navigation."""
        import re
        
        # Check for TOC patterns in content
        toc_patterns = [
            r'^\s*\d+\.\d+\.\d+\s+.*\.{3,}\s*\d+\s*$',  # 11.3 Section Name ... 89
            r'^\s*\d+\.\d+\s+.*\.{3,}\s*\d+\s*$',        # 11.3 Section ... 89
            r'^\s*\d+\s+.*\.{3,}\s*\d+\s*$',             # 11 Section ... 89
        ]
        
        lines = content.split('\n')
        toc_lines = 0
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            for pattern in toc_patterns:
                if re.match(pattern, line):
                    toc_lines += 1
                    break
        
        # If more than 20% of lines look like TOC entries, skip it
        if len(lines) > 0 and toc_lines / len(lines) > 0.2:
            return True
        
        # Check for chunks that are too short
        if len(content.strip()) < 50:
            return True
            
        # Check for chunks with excessive dots (likely TOC)
        dot_count = content.count('.')
        if len(content) > 0 and dot_count / len(content) > 0.05:
            return True
            
        # Check for chunks that start with section numbers but have no real content
        if re.match(r'^\s*\d+\.\d+\.\d+\s+', content.strip()) and len(content.strip()) < 200:
            return True
            
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        uploaded_files = list(Path(config.upload_dir).glob("*"))
        
        # Ensure consistency between chunks and vectors
        total_chunks = len(self.vector_store.chunks)
        total_vectors = self.vector_store.index.ntotal if self.vector_store.index else 0
        
        # If there's a mismatch, use chunks as the source of truth
        if total_chunks != total_vectors:
            logger.warning(f"Chunk/vector mismatch: {total_chunks} chunks vs {total_vectors} vectors")
            total_vectors = total_chunks
        
        return {
            "total_chunks": total_chunks,
            "total_vectors": total_vectors,
            "dimension": self.vector_store.dimension,
            "uploaded_files": len(uploaded_files),
            "upload_dir_size": sum(f.stat().st_size for f in uploaded_files if f.is_file())
        }
    
    def delete_document(self, filename: str) -> Dict[str, Any]:
        """Delete a document from the vector store and uploads directory."""
        try:
            # Remove chunks from vector store
            chunks_to_remove = []
            for i, chunk in enumerate(self.vector_store.chunks):
                if chunk.filename == filename:
                    chunks_to_remove.append(i)
            
            if not chunks_to_remove:
                return {"success": False, "message": f"Document '{filename}' not found in vector store"}
            
            # Remove chunks in reverse order
            for i in reversed(chunks_to_remove):
                del self.vector_store.chunks[i]
            
            # Rebuild FAISS index
            if self.vector_store.chunks:
                chunk_texts = [chunk.content for chunk in self.vector_store.chunks]
                embeddings = self.embedding_model.encode(chunk_texts)
                self.vector_store.index = faiss.IndexFlatL2(self.vector_store.dimension)
                self.vector_store.add_vectors(embeddings, self.vector_store.chunks)
            else:
                self.vector_store.index = faiss.IndexFlatL2(self.vector_store.dimension)
            
            # Save the updated index
            self.vector_store.save_index()
            
            # Remove file from uploads directory
            upload_path = Path(config.upload_dir) / filename
            if upload_path.exists():
                upload_path.unlink()
            
            return {
                "success": True,
                "message": f"Successfully deleted document '{filename}' and {len(chunks_to_remove)} chunks",
                "chunks_deleted": len(chunks_to_remove)
            }
            
        except Exception as e:
            logger.error(f"Error deleting document {filename}: {str(e)}")
            return {"success": False, "message": f"Error deleting document: {str(e)}"}
    
    def delete_all_documents(self) -> Dict[str, Any]:
        """Delete all documents and clear the vector store completely."""
        try:
            # Clear all chunks
            total_chunks = len(self.vector_store.chunks)
            self.vector_store.chunks = []
            
            # Create empty FAISS index
            self.vector_store.index = faiss.IndexFlatL2(self.vector_store.dimension)
            
            # Save empty index
            self.vector_store.save_index()
            
            # Remove all files from uploads directory
            upload_path = Path(config.upload_dir)
            deleted_files = 0
            for file_path in upload_path.glob("*"):
                if file_path.is_file():
                    file_path.unlink()
                    deleted_files += 1
            
            return {
                "success": True,
                "message": f"Cleared all documents: {total_chunks} chunks and {deleted_files} files deleted",
                "chunks_deleted": total_chunks,
                "files_deleted": deleted_files
            }
            
        except Exception as e:
            logger.error(f"Error deleting all documents: {str(e)}")
            return {"success": False, "message": f"Error deleting all documents: {str(e)}"}
    
    def get_uploaded_files(self) -> List[str]:
        """Get list of uploaded files."""
        return [f.name for f in Path(config.upload_dir).glob("*") if f.is_file()]
    
    def rebuild_index(self) -> Dict[str, Any]:
        """Rebuild FAISS index from existing chunks to fix inconsistencies."""
        try:
            if not self.vector_store.chunks:
                # No chunks, create empty index
                self.vector_store.index = faiss.IndexFlatL2(self.vector_store.dimension)
                self.vector_store.save_index()
                return {"success": True, "message": "Rebuilt empty index"}
            
            # Rebuild index from chunks
            chunk_texts = [chunk.content for chunk in self.vector_store.chunks]
            embeddings = self.embedding_model.encode(chunk_texts)
            
            # Create new index
            self.vector_store.index = faiss.IndexFlatL2(self.vector_store.dimension)
            self.vector_store.add_vectors(embeddings, self.vector_store.chunks)
            self.vector_store.save_index()
            
            return {
                "success": True, 
                "message": f"Rebuilt index with {len(self.vector_store.chunks)} chunks",
                "chunks": len(self.vector_store.chunks)
            }
            
        except Exception as e:
            logger.error(f"Error rebuilding index: {str(e)}")
            return {"success": False, "message": f"Error rebuilding index: {str(e)}"}