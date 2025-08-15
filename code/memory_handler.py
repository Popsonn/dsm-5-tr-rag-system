# memory_handler.py
"""Clean Medical Conversation Memory - Simple and effective."""

from typing import Dict, List, Optional, Tuple
from datetime import datetime
import json
import uuid
import os

class MedicalConversationMemory:
    """Simplified memory handler for medical conversations."""
    
    def __init__(self, max_messages_per_session: int = 20):
        self.max_messages = max_messages_per_session
        self.sessions = {}
    
    def add_exchange(self, session_id: str, user_query: str, ai_response: str, 
                     query_type: str = None, metadata: Dict = None):
        """Add a complete conversation exchange."""
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "created_at": datetime.now().isoformat(),
                "messages": [],
                "query_types": set(),
                "message_count": 0
            }
        
        session = self.sessions[session_id]
        
        exchange = {
            "timestamp": datetime.now().isoformat(),
            "user_query": user_query,
            "ai_response": ai_response,
            "query_type": query_type,
            "metadata": metadata or {}
        }
        
        session["messages"].append(exchange)
        session["message_count"] += 1
        
        if query_type:
            session["query_types"].add(query_type)
        
        # Keep only recent messages
        if len(session["messages"]) > self.max_messages:
            session["messages"] = session["messages"][-self.max_messages:]
    
    def get_conversation_context(self, session_id: str, last_n: int = 5) -> str:
        """Get recent conversation context as formatted string."""
        if session_id not in self.sessions:
            return ""
        
        messages = self.sessions[session_id]["messages"][-last_n:]
        
        context_parts = []
        for msg in messages:
            context_parts.append(f"User: {msg['user_query']}")
            context_parts.append(f"Assistant: {msg['ai_response']}")
        
        return "\n\n".join(context_parts)
    
    def get_session_summary(self, session_id: str) -> Dict:
        """Get session summary information."""
        if session_id not in self.sessions:
            return {}
        
        session = self.sessions[session_id]
        return {
            "session_id": session_id,
            "created_at": session["created_at"],
            "message_count": session["message_count"],
            "query_types": list(session["query_types"]),
            "recent_topics": self._extract_recent_topics(session_id)
        }
    
    def _extract_recent_topics(self, session_id: str) -> List[str]:
        """Extract topics from recent queries."""
        if session_id not in self.sessions:
            return []
        
        recent_queries = [msg["user_query"].lower() 
                          for msg in self.sessions[session_id]["messages"][-5:]]
        
        medical_keywords = ["ptsd", "depression", "anxiety", "trauma", "grief", 
                            "stress", "adjustment", "disorder", "symptom"]
        
        found_topics = []
        for query in recent_queries:
            for keyword in medical_keywords:
                if keyword in query and keyword not in found_topics:
                    found_topics.append(keyword)
        
        return found_topics
    
    def clear_session(self, session_id: str):
        """Clear a specific session."""
        if session_id in self.sessions:
            del self.sessions[session_id]
    
    def list_sessions(self) -> List[str]:
        """Get all session IDs."""
        return list(self.sessions.keys())

class MemoryPersistence:
    """Simple persistence for conversation memories."""
    
    def __init__(self, storage_path: str = "./medical_conversations"): # DEFAULT HERE
        self.storage_path = storage_path
        os.makedirs(storage_path, exist_ok=True)
    
    def save_session(self, session_id: str, memory: MedicalConversationMemory):
        """Save session to disk."""
        if session_id not in memory.sessions:
            return False
        
        file_path = os.path.join(self.storage_path, f"{session_id}.json")
        
        try:
            session_data = memory.sessions[session_id].copy()
            # Convert set to list for JSON serialization
            if "query_types" in session_data:
                session_data["query_types"] = list(session_data["query_types"])
            
            with open(file_path, 'w') as f:
                json.dump(session_data, f, indent=2)
            return True
        except Exception as e:
            print(f"Error saving session {session_id}: {e}")
            return False
    
    def load_session(self, session_id: str, memory: MedicalConversationMemory):
        """Load session from disk."""
        file_path = os.path.join(self.storage_path, f"{session_id}.json")
        
        if not os.path.exists(file_path):
            return False
        
        try:
            with open(file_path, 'r') as f:
                session_data = json.load(f)
            
            # Convert query_types back to set
            if "query_types" in session_data:
                session_data["query_types"] = set(session_data["query_types"])
            
            memory.sessions[session_id] = session_data
            return True
            
        except Exception as e:
            print(f"Error loading session {session_id}: {e}")
            return False

def setup_memory_system(
    max_messages: int,         # This parameter will come from config
    enable_persistence: bool,  # This parameter will come from config
    storage_path: str          # This parameter will come from config
) -> Tuple[MedicalConversationMemory, Optional[MemoryPersistence]]:
    """
    Setup memory system.
    
    Args:
        max_messages (int): Maximum number of messages to retain in a session.
        enable_persistence (bool): Whether to enable disk persistence for sessions.
        storage_path (str): Directory to store persistent conversation data.
        
    Returns:
        Tuple[MedicalConversationMemory, Optional[MemoryPersistence]]:
            The memory object and an optional persistence object.
    """
    memory = MedicalConversationMemory(max_messages)
    persistence = MemoryPersistence(storage_path) if enable_persistence else None # Pass storage_path here
    return memory, persistence

def create_session_id() -> str:
    """Generate unique session ID."""
    return str(uuid.uuid4())