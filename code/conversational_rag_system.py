# conversational_rag_system.py

import logging
from typing import Dict, List, Any, Optional
from datetime import datetime 
from dataclasses import dataclass
from enum import Enum
import os 

# Import our new consolidated components
from dspy_modules import setup_dspy_system, UnifiedMedicalRAGPipeline 
from memory_handler import setup_memory_system, create_session_id, MedicalConversationMemory, MemoryPersistence
from rag_pipeline import RAGPipeline 
from config import Config # <--- NEW: Import the Config class

class QueryType(Enum):
    """Simple query type enumeration."""
    GENERAL = "general"
    TRAUMA_EXPERIENCE = "trauma_experience"

@dataclass
class RAGResponse:
    """Standardized response from the RAG system."""
    answer: str
    confidence: float
    sources: List[str] # Now stores the page_content of the retrieved docs
    reasoning: str # From DSPy's ChainOfThought rationale
    query_type: QueryType
    session_id: str
    timestamp: str
    metadata: Dict[str, Any]
    guidance_for_next_steps: Optional[str] = None
    relevant_information: Optional[str] = None

class ResponseProcessor:
    """Clean response processor with safety and quality checks."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def process_response(self, dspy_response, classification_info: Dict, 
                         sources: List[str], session_id: str) -> RAGResponse:
        """Process DSPy response into standardized RAG response."""
        
        # Extract response fields based on type
        answer, reasoning, guidance, relevant_info = self._extract_fields(dspy_response)
        
        # Calculate confidence
        confidence = self._calculate_confidence(dspy_response, classification_info, sources, answer)
        
        # Determine query type
        query_type = QueryType.TRAUMA_EXPERIENCE if classification_info["predicted_category"] == "trauma_experience" else QueryType.GENERAL
        
        # Build metadata
        metadata = {
            "is_followup": classification_info["is_followup"],
            "is_personal": classification_info["is_personal"],
            "classification_confidence": classification_info["confidence"],
            "source_count": len(sources),
            "response_length": len(answer.split()),
            "has_professional_guidance": guidance is not None,
            "processing_timestamp": datetime.now().isoformat()
        }
        
        return RAGResponse(
            answer=answer,
            confidence=confidence,
            sources=sources[:3],  # Top 3 sources (assuming MedicalRetriever returns content strings)
            reasoning=reasoning,
            query_type=query_type,
            session_id=session_id,
            timestamp=datetime.now().isoformat(),
            metadata=metadata,
            guidance_for_next_steps=guidance,
            relevant_information=relevant_info
        )
    
    def _extract_fields(self, dspy_response):
        """Extract fields from DSPy response based on its structure."""
        answer = ""
        reasoning = ""
        guidance = None
        relevant_info = None
        
        # Handle different response types based on signature outputs
        if hasattr(dspy_response, 'answer'):
            answer = dspy_response.answer
        
        if hasattr(dspy_response, 'relevant_information'):
            relevant_info = dspy_response.relevant_information
            # For trauma responses, relevant_info becomes the primary "answer"
            answer = relevant_info 
        
        if hasattr(dspy_response, 'guidance_for_next_steps'):
            guidance = dspy_response.guidance_for_next_steps
        
        # Extract reasoning (DSPy's ChainOfThought output is typically 'rationale')
        if hasattr(dspy_response, 'rationale'):
            reasoning = dspy_response.rationale.strip()
        
        return answer, reasoning, guidance, relevant_info
    
    def _calculate_confidence(self, dspy_response, classification_info: Dict, 
                             sources: List[str], answer: str) -> float:
        """Calculate response confidence score."""
        base_confidence = 0.6
        
        # Classification confidence factor
        classification_conf = classification_info.get("confidence", 0.7)
        confidence = base_confidence * classification_conf
        
        # Source availability boost
        if sources: # Sources are now list of strings (page_content)
            confidence += 0.15
        
        # Response completeness
        word_count = len(answer.split())
        if word_count >= 30:
            confidence += 0.15
        elif word_count >= 15:
            confidence += 0.1
        
        # Professional guidance presence for personal experiences
        is_personal = classification_info.get("is_personal", False)
        has_guidance = hasattr(dspy_response, 'guidance_for_next_steps')
        
        if is_personal and has_guidance:
            confidence += 0.1
        elif is_personal and not has_guidance:
            confidence -= 0.1  # Penalty for missing guidance on personal queries
        
        return min(confidence, 1.0)

class UnifiedRAGSystem:
    """Main integrated RAG system - single system that does everything well."""
    
    # Changed llm_config: Dict to config: Config to pass the full config object
    def __init__(self, rag_pipeline_instance: RAGPipeline, config: Config): 
        """Initialize the unified RAG system."""
        self.rag_pipeline_instance = rag_pipeline_instance 
        self.config = config # Store the full config object
        
        # Initialize DSPy pipeline by passing all required arguments from the config
        self.dspy_pipeline = setup_dspy_system(
            rag_pipeline_instance=self.rag_pipeline_instance,
            llm_model_name=self.config.llm.model,
            llm_api_key=self.config.llm.api_key,
            retriever_top_k=self.config.rag_settings.top_k_retrieval,
            retriever_score_threshold=self.config.rag_settings.score_threshold, # Now correctly accessed
            qa_context_docs_limit=self.config.rag_settings.qa_context_docs_limit # Now correctly accessed
        )
        
        # Initialize memory system with values from config
        self.memory_handler, self.persistence = setup_memory_system(
            max_messages=self.config.memory.max_messages_per_session, 
            enable_persistence=self.config.memory.enable_memory_persistence,
            storage_path=self.config.memory.storage_path
        )
        
        # Initialize processor
        self.response_processor = ResponseProcessor()
        
        # Setup logging
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)
    
    def process_query(self, query: str, session_id: str = None) -> RAGResponse:
        """
        Process a user query through the unified RAG system.
        
        Args:
            query (str): User query
            session_id (str, optional): Session identifier
            
        Returns:
            RAGResponse: Processed response
        """
        # Generate session ID if not provided
        if not session_id:
            session_id = create_session_id()
            self.logger.info(f"New session created: {session_id}")
        
        try:
            # Get conversation context
            conversation_context = self.memory_handler.get_conversation_context(session_id, last_n=5)
            self.logger.debug(f"Conversation context for DSPy: {conversation_context}")
            
            # Process through DSPy pipeline
            dspy_response, classification_info, sources = self.dspy_pipeline.forward(
                user_input=query,
                conversation_context=conversation_context
            )
            
            # Get sources from the DSPy retriever
            # The _get_sources method will use dspy_pipeline.retriever, which wraps MedicalRetriever
            # MedicalRetriever now directly queries the ChromaDB client
            #sources = self._get_sources(query, classification_info["predicted_category"])
            
            # Process response
            rag_response = self.response_processor.process_response(
                dspy_response, classification_info, sources, session_id
            )
            
            # Update memory
            self.memory_handler.add_exchange(
                session_id=session_id,
                user_query=query,
                ai_response=rag_response.answer, # Use the final answer from RAGResponse
                query_type=classification_info["predicted_category"],
                metadata=rag_response.metadata
            )
            
            # Save session if persistence is enabled (persistence is now self.memory_handler.persistence)
            if self.config.memory.enable_memory_persistence: # Access from config
                self.persistence.save_session(session_id, self.memory_handler)
            
            # Log
            self.logger.info(
                f"Processed query | Type: {classification_info['predicted_category']} | "
                f"Confidence: {rag_response.confidence:.2f} | Personal: {classification_info['is_personal']}"
            )
            
            return rag_response
            
        except Exception as e:
            self.logger.error(f"Error processing query for session {session_id}: {e}", exc_info=True)
            # Return error response
            return RAGResponse(
                answer=f"I apologize, but I encountered an error processing your query. Please try again or contact support. Error: {str(e)}",
                confidence=0.0,
                sources=[],
                reasoning="System error occurred",
                query_type=QueryType.GENERAL,
                session_id=session_id,
                timestamp=datetime.now().isoformat(),
                metadata={"error": str(e)}
            )
    
    def get_session_summary(self, session_id: str) -> Dict:
        """Get summary of a conversation session."""
        return self.memory_handler.get_session_summary(session_id)
    
    def clear_session(self, session_id: str):
        """Clear a conversation session."""
        self.memory_handler.clear_session(session_id)
        if self.config.memory.enable_memory_persistence and self.persistence: # Access from config
            # Optionally delete saved file too
            file_path = os.path.join(self.persistence.storage_path, f"{session_id}.json")
            if os.path.exists(file_path):
                os.remove(file_path)
                self.logger.info(f"Deleted persisted session file: {session_id}.json")

        self.logger.info(f"Cleared session: {session_id}")
    
    def list_active_sessions(self) -> List[str]:
        """List all active session IDs."""
        return self.memory_handler.list_sessions()
    
    def load_session(self, session_id: str) -> bool:
        """Load a session from persistence."""
        if self.config.memory.enable_memory_persistence and self.persistence: # Access from config
            success = self.persistence.load_session(session_id, self.memory_handler)
            if success:
                self.logger.info(f"Loaded session: {session_id}")
            return success
        return False
    
    def get_conversation_history(self, session_id: str, last_n: int = 10) -> str:
        """Get formatted conversation history for a session."""
        return self.memory_handler.get_conversation_context(session_id, last_n)
    
    def get_system_stats(self) -> Dict:
        """Get system statistics."""
        return {
            "active_sessions": len(self.memory_handler.list_sessions()),
            "total_sessions": len(self.memory_handler.sessions),
            "llm_model": self.config.llm.model, # Access directly from config
            "memory_max_messages": self.memory_handler.max_messages,
            "system_status": "operational"
        }

def create_rag_system(rag_pipeline_instance: RAGPipeline, config: Config) -> UnifiedRAGSystem: # <--- Changed llm_config to config
    """
    Factory function to create the unified RAG system.
    
    Args:
        rag_pipeline_instance: An initialized instance of your RAGPipeline from rag_pipeline.py
        config (Config): The full configuration object (instead of just llm_config)
        
    Returns:
        UnifiedRAGSystem: Ready-to-use RAG system
    """
    return UnifiedRAGSystem(
        rag_pipeline_instance=rag_pipeline_instance,
        config=config # <--- Pass the full config object
    )