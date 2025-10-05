"""
Simple RAG pipeline for document search and response generation.
"""

import logging
from typing import List, Dict, Any
from datetime import datetime
from dataclasses import dataclass
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from config import config
from document_processor import DocumentProcessor

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Represents a search result."""
    content: str
    filename: str
    similarity: float
    metadata: Dict[str, Any]


@dataclass
class CompletenessAnalysis:
    """Analysis of answer completeness."""
    is_complete: bool
    missing_aspects: List[str]
    confidence_level: str
    coverage_score: float

@dataclass
class EnrichmentSuggestion:
    """Suggestion for enriching the knowledge base."""
    suggestion_type: str
    description: str
    priority: str
    specific_actions: List[str]

@dataclass
class RAGResponse:
    """Response from RAG pipeline."""
    answer: str
    confidence: float
    search_results: List[SearchResult]
    completeness_analysis: CompletenessAnalysis
    enrichment_suggestions: List[EnrichmentSuggestion]
    timestamp: str


class RAGPipeline:
    """RAG pipeline with LLM for document search and response generation."""
    
    def __init__(self, document_processor: DocumentProcessor):
        self.document_processor = document_processor
        self.llm_pipeline = None
        self._setup_llm()
        logger.info("RAG pipeline initialized")
    
    def __del__(self):
        """Cleanup resources to prevent memory leaks."""
        try:
            if hasattr(self, 'llm_pipeline') and self.llm_pipeline is not None:
                del self.llm_pipeline
                self.llm_pipeline = None
            if hasattr(self, 'tokenizer') and self.tokenizer is not None:
                del self.tokenizer
                self.tokenizer = None
            if hasattr(self, 'model') and self.model is not None:
                del self.model
                self.model = None
        except Exception:
            pass
    
    def _setup_llm(self):
        """Setup a simple text generation system without heavy models."""
        try:
            if config.llm_model and config.llm_model != "none":
                logger.info(f"Setting up simple text generation system")
                
                # Set environment variables to prevent multiprocessing issues
                import os
                os.environ['TOKENIZERS_PARALLELISM'] = 'false'
                os.environ['OMP_NUM_THREADS'] = '1'
                
                # Use a simple approach - no heavy models
                self.llm_pipeline = "simple"  # Mark as available
                logger.info("Simple text generation system ready")
            else:
                logger.info("LLM disabled, using template-based responses")
                self.llm_pipeline = None
        except Exception as e:
            logger.warning(f"Failed to setup text generation: {str(e)}")
            logger.info("Falling back to template-based responses")
            self.llm_pipeline = None
    
    def generate_answer(self, query: str) -> RAGResponse:
        """Generate answer using document search."""
        try:
            # Search for relevant documents
            search_results = self.document_processor.search_documents(query)
            
            # Convert to SearchResult objects
            search_result_objects = [
                SearchResult(
                    content=result['content'],
                    filename=result['filename'],
                    similarity=result['similarity'],
                    metadata=result['metadata']
                )
                for result in search_results
            ]
            
            # Generate answer based on search results
            answer = self._generate_answer_from_results(query, search_result_objects)
            
            # Calculate confidence
            confidence = self._calculate_confidence(search_result_objects)
            
            # Analyze completeness
            completeness_analysis = self._analyze_completeness(query, search_result_objects, confidence)
            
            # Generate enrichment suggestions
            enrichment_suggestions = self._generate_enrichment_suggestions(query, search_result_objects, completeness_analysis)
            
            return RAGResponse(
                answer=answer,
                confidence=confidence,
                search_results=search_result_objects,
                completeness_analysis=completeness_analysis,
                enrichment_suggestions=enrichment_suggestions,
                timestamp=datetime.now().isoformat()
            )
            
        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            return self._create_error_response(str(e))
    
    def _generate_answer_from_results(self, query: str, results: List[SearchResult]) -> str:
        """Generate answer from search results using LLM or template."""
        if not results:
            return f"I couldn't find any relevant information in the uploaded documents to answer your question: '{query}'"
        
        # Remove duplicate content
        unique_results = self._deduplicate_results(results)
        
        # Try to use LLM for better response generation
        if self.llm_pipeline:
            return self._generate_llm_answer(query, unique_results)
        else:
            return self._generate_template_answer(query, unique_results)
    
    def _generate_llm_answer(self, query: str, results: List[SearchResult]) -> str:
        """Generate answer using simple text generation approach."""
        try:
            if results:
                # Create a comprehensive answer by combining and formatting results
                answer_parts = []
                
                # Start with a clear answer header
                answer_parts.append(f"## Answer: {query}\n")
                
                # Provide context from the best results
                best_result = results[0]
                cleaned_content = self._clean_content(best_result.content)
                
                # Create a structured answer
                answer_parts.append("Based on the uploaded documents, here's what I found:\n")
                
                # Format the content intelligently
                formatted_content = self._format_content_intelligently(cleaned_content)
                answer_parts.append(formatted_content)
                
                # Add additional context if available
                if len(results) > 1:
                    answer_parts.append(f"\n### Additional Information")
                    for i, result in enumerate(results[1:3], 2):  # Show up to 2 more results
                        additional_content = self._clean_content(result.content)
                        answer_parts.append(f"**Source {i}:** {additional_content[:200]}...")
                
                # Add source information
                answer_parts.append(f"\n**Sources:** {len(results)} document(s) referenced")
                
                return "\n".join(answer_parts)
            else:
                return self._generate_template_answer(query, results)
                
        except Exception as e:
            logger.warning(f"Simple text generation failed: {str(e)}")
            return self._generate_template_answer(query, results)
    
    def _generate_template_answer(self, query: str, results: List[SearchResult]) -> str:
        """Generate answer using clean template-based approach."""
        answer_parts = []
        
        # Create a clean, professional answer
        answer_parts.append(f"## Answer: {query}\n")
        
        if not results:
            answer_parts.append("❌ **No relevant information found**")
            answer_parts.append("\nThe uploaded documents don't contain information related to your question.")
            answer_parts.append("\n**Suggestions:**")
            answer_parts.append("- Try rephrasing your question")
            answer_parts.append("- Upload documents that contain relevant information")
            answer_parts.append("- Check if your question relates to the uploaded content")
            return "\n".join(answer_parts)
        
        # Provide comprehensive answer
        if len(results) == 1:
            answer_parts.append("Based on the uploaded documents:\n")
        else:
            answer_parts.append(f"Based on the uploaded documents ({len(results)} relevant sections):\n")
        
        # Process and format the content - show only the most relevant parts
        for i, result in enumerate(results, 1):
            cleaned_content = self._clean_content(result.content)
            
            # Add section header
            answer_parts.append(f"### Source {i} (Relevance: {result.similarity:.0%})")
            answer_parts.append(f"**File:** {result.filename}\n")
            
            # Show only the most relevant part of the content (first 500 characters)
            if len(cleaned_content) > 500:
                # Try to find a good break point
                truncated = cleaned_content[:500]
                last_period = truncated.rfind('.')
                if last_period > 200:  # If we can find a good sentence break
                    truncated = truncated[:last_period + 1]
                formatted_content = self._format_content_intelligently(truncated)
                answer_parts.append(formatted_content)
                answer_parts.append("\n*[Content truncated for brevity]*")
            else:
                formatted_content = self._format_content_intelligently(cleaned_content)
                answer_parts.append(formatted_content)
            
            if i < len(results):
                answer_parts.append("\n---\n")
        
        # Add summary
        answer_parts.append(f"\n**Summary:** Found {len(results)} relevant document section(s).")
        
        return "\n".join(answer_parts)
    
    def _format_content_intelligently(self, content: str) -> str:
        """Format content with intelligent structure and code highlighting."""
        import re
        
        lines = content.split('\n')
        formatted_lines = []
        in_code_block = False
        
        for line in lines:
            line = line.strip()
            if not line:
                if in_code_block:
                    formatted_lines.append("```")
                    in_code_block = False
                formatted_lines.append("")
                continue
            
            # Detect code patterns
            if (re.match(r'^\s*(def|class|import|from|if|for|while|try|except|with|return|print|self\.)', line) or
                re.match(r'^\s*[a-zA-Z_][a-zA-Z0-9_]*\s*=', line) or
                re.match(r'^\s*[a-zA-Z_][a-zA-Z0-9_]*\(', line) or
                line.startswith('```') or
                line.startswith('>>>')):
                
                if not in_code_block:
                    formatted_lines.append("```python")
                    in_code_block = True
                formatted_lines.append(line)
            else:
                if in_code_block:
                    formatted_lines.append("```")
                    formatted_lines.append("")
                    in_code_block = False
                
                # Format regular text
                if line.startswith('#'):
                    formatted_lines.append(f"**{line}**")
                elif re.match(r'^\d+\.\d+', line):
                    formatted_lines.append(f"### {line}")
                elif len(line) > 50 and not line.endswith('.'):
                    formatted_lines.append(f"**{line}**")
                else:
                    formatted_lines.append(line)
        
        # Close any remaining code block
        if in_code_block:
            formatted_lines.append("```")
        
        return '\n'.join(formatted_lines)
    
    def _deduplicate_results(self, results: List[SearchResult]) -> List[SearchResult]:
        """Remove duplicate or highly similar results."""
        if not results:
            return results
        
        unique_results = []
        seen_content = set()
        
        for result in results:
            # Create a simplified version for comparison
            content_key = result.content[:200].strip().lower()
            
            if content_key not in seen_content:
                seen_content.add(content_key)
                unique_results.append(result)
        
        return unique_results
    
    def _clean_content(self, content: str) -> str:
        """Clean and format content for better display."""
        import re
        
        # Remove excessive whitespace
        content = re.sub(r'\n\s*\n\s*\n+', '\n\n', content)
        
        # Remove page numbers and standalone numbers
        content = re.sub(r'^\s*\d+\s*$', '', content, flags=re.MULTILINE)
        
        # Remove lines that are just dots or dashes
        content = re.sub(r'^\s*[\.\-]+\s*$', '', content, flags=re.MULTILINE)
        
        # Clean up excessive dots
        content = re.sub(r'\.{3,}', '...', content)
        
        # Remove "continued from previous page" artifacts
        content = re.sub(r'\(continued from previous page\)', '', content, flags=re.IGNORECASE)
        content = re.sub(r'\(continues on next page\)', '', content, flags=re.IGNORECASE)
        
        # Clean up chapter/section headers that are artifacts
        content = re.sub(r'Chapter \d+\.\s+[^\n]+\n', '', content)
        
        # Remove release version strings
        content = re.sub(r'Python Tutorial, Release \d+\.\d+\.\d+', '', content)
        
        # Format code blocks better
        content = self._format_code_blocks(content)
        
        # Final cleanup
        content = re.sub(r'\n\s*\n\s*\n+', '\n\n', content)
        content = content.strip()
        
        return content
    
    def _format_code_blocks(self, content: str) -> str:
        """Format code blocks for better readability."""
        import re
        
        # Find code-like patterns (lines that look like code)
        lines = content.split('\n')
        formatted_lines = []
        in_code_block = False
        
        for line in lines:
            # Detect code patterns
            if (re.match(r'^\s*(def|class|import|from|if|for|while|try|except|with|return|print|self\.)', line) or
                re.match(r'^\s*[a-zA-Z_][a-zA-Z0-9_]*\s*=', line) or
                re.match(r'^\s*[a-zA-Z_][a-zA-Z0-9_]*\(', line)):
                
                if not in_code_block:
                    formatted_lines.append("```python")
                    in_code_block = True
                formatted_lines.append(line)
            else:
                if in_code_block and line.strip() == "":
                    formatted_lines.append("```")
                    formatted_lines.append("")
                    in_code_block = False
                elif in_code_block and not line.strip():
                    formatted_lines.append(line)
                elif in_code_block:
                    formatted_lines.append("```")
                    formatted_lines.append("")
                    in_code_block = False
                    formatted_lines.append(line)
                else:
                    formatted_lines.append(line)
        
        # Close any remaining code block
        if in_code_block:
            formatted_lines.append("```")
        
        return '\n'.join(formatted_lines)
    
    def _calculate_confidence(self, results: List[SearchResult]) -> float:
        """Calculate confidence based on search results."""
        if not results:
            return 0.0
        
        # Base confidence on similarity scores
        avg_similarity = sum(result.similarity for result in results) / len(results)
        
        # Adjust confidence based on number of results
        if len(results) >= 3:
            confidence = min(avg_similarity + 0.2, 1.0)
        elif len(results) >= 2:
            confidence = avg_similarity
        else:
            confidence = avg_similarity * 0.8
        
        return min(max(confidence, 0.0), 1.0)
    
    def _analyze_completeness(self, query: str, results: List[SearchResult], confidence: float) -> CompletenessAnalysis:
        """Analyze the completeness of the answer."""
        if not results:
            return CompletenessAnalysis(
                is_complete=False,
                missing_aspects=["No relevant documents found"],
                confidence_level="Very Low",
                coverage_score=0.0
            )
        
        # Analyze query complexity and expected aspects
        query_lower = query.lower()
        missing_aspects = []
        
        # Check for common question patterns and expected content
        if any(word in query_lower for word in ["how", "what", "why", "when", "where", "explain", "describe"]):
            # These questions typically need comprehensive answers
            if confidence < 0.6:
                missing_aspects.append("Comprehensive explanation")
            if len(results) < 2:
                missing_aspects.append("Multiple perspectives or examples")
        
        if any(word in query_lower for word in ["example", "examples", "sample", "samples"]):
            if not any("example" in result.content.lower() or "sample" in result.content.lower() for result in results):
                missing_aspects.append("Practical examples or samples")
        
        if any(word in query_lower for word in ["best practice", "guideline", "rule", "standard"]):
            if not any(word in " ".join([r.content.lower() for r in results]) for word in ["best", "practice", "guideline", "rule", "standard"]):
                missing_aspects.append("Best practices or guidelines")
        
        if any(word in query_lower for word in ["compare", "difference", "vs", "versus"]):
            if len(results) < 2:
                missing_aspects.append("Comparative analysis")
        
        # Determine confidence level
        if confidence >= 0.8:
            confidence_level = "High"
        elif confidence >= 0.6:
            confidence_level = "Medium"
        elif confidence >= 0.4:
            confidence_level = "Low"
        else:
            confidence_level = "Very Low"
        
        # Calculate coverage score
        coverage_score = confidence
        if len(results) >= 3:
            coverage_score = min(coverage_score + 0.1, 1.0)
        elif len(results) == 1:
            coverage_score = max(coverage_score - 0.1, 0.0)
        
        is_complete = len(missing_aspects) == 0 and confidence >= 0.6
        
        return CompletenessAnalysis(
            is_complete=is_complete,
            missing_aspects=missing_aspects,
            confidence_level=confidence_level,
            coverage_score=coverage_score
        )
    
    def _generate_enrichment_suggestions(self, query: str, results: List[SearchResult], completeness: CompletenessAnalysis) -> List[EnrichmentSuggestion]:
        """Generate suggestions for enriching the knowledge base."""
        suggestions = []
        
        if not results:
            suggestions.append(EnrichmentSuggestion(
                suggestion_type="Document Upload",
                description="No relevant documents found for this query",
                priority="High",
                specific_actions=[
                    f"Upload documents related to '{query}'",
                    "Search for authoritative sources on this topic",
                    "Consider adding tutorial or guide documents"
                ]
            ))
            return suggestions
        
        # Suggest based on missing aspects
        for aspect in completeness.missing_aspects:
            if "comprehensive explanation" in aspect.lower():
                suggestions.append(EnrichmentSuggestion(
                    suggestion_type="Content Enhancement",
                    description="Add more detailed explanations",
                    priority="Medium",
                    specific_actions=[
                        "Upload detailed documentation or tutorials",
                        "Add step-by-step guides",
                        "Include conceptual overviews"
                    ]
                ))
            
            elif "examples" in aspect.lower():
                suggestions.append(EnrichmentSuggestion(
                    suggestion_type="Practical Content",
                    description="Add practical examples and use cases",
                    priority="High",
                    specific_actions=[
                        "Upload code examples or sample files",
                        "Add case studies or real-world applications",
                        "Include before/after comparisons"
                    ]
                ))
            
            elif "best practice" in aspect.lower():
                suggestions.append(EnrichmentSuggestion(
                    suggestion_type="Standards & Guidelines",
                    description="Add best practices and standards",
                    priority="Medium",
                    specific_actions=[
                        "Upload official documentation or standards",
                        "Add style guides or coding conventions",
                        "Include compliance or regulatory documents"
                    ]
                ))
            
            elif "comparative" in aspect.lower():
                suggestions.append(EnrichmentSuggestion(
                    suggestion_type="Comparative Analysis",
                    description="Add comparative content",
                    priority="Medium",
                    specific_actions=[
                        "Upload comparison charts or tables",
                        "Add pros/cons analysis documents",
                        "Include alternative solution documentation"
                    ]
                ))
        
        # Suggest based on low confidence
        if completeness.coverage_score < 0.5:
            suggestions.append(EnrichmentSuggestion(
                suggestion_type="Content Quality",
                description="Improve content relevance and quality",
                priority="High",
                specific_actions=[
                    "Upload more authoritative sources",
                    "Add recent or updated documentation",
                    "Include peer-reviewed or expert content"
                ]
            ))
        
        # Suggest based on limited results
        if len(results) < 2:
            suggestions.append(EnrichmentSuggestion(
                suggestion_type="Content Diversity",
                description="Add diverse perspectives and sources",
                priority="Medium",
                specific_actions=[
                    "Upload documents from different authors or sources",
                    "Add alternative viewpoints or approaches",
                    "Include beginner and advanced level content"
                ]
            ))
        
        # Remove duplicates and limit suggestions
        unique_suggestions = []
        seen_types = set()
        for suggestion in suggestions:
            if suggestion.suggestion_type not in seen_types:
                unique_suggestions.append(suggestion)
                seen_types.add(suggestion.suggestion_type)
        
        return unique_suggestions[:3]  # Limit to top 3 suggestions
    
    def _create_error_response(self, error_message: str) -> RAGResponse:
        """Create error response."""
        return RAGResponse(
            answer=f"Sorry, I encountered an error while processing your question: {error_message}",
            confidence=0.0,
            search_results=[],
            completeness_analysis=CompletenessAnalysis(
                is_complete=False,
                missing_aspects=["System error occurred"],
                confidence_level="Very Low",
                coverage_score=0.0
            ),
            enrichment_suggestions=[
                EnrichmentSuggestion(
                    suggestion_type="System Recovery",
                    description="System encountered an error",
                    priority="High",
                    specific_actions=[
                        "Try rephrasing your question",
                        "Check if documents are properly uploaded",
                        "Contact support if the issue persists"
                    ]
                )
            ],
            timestamp=datetime.now().isoformat()
        )