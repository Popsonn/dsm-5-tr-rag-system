# app.py (Final Streamlit Web Interface)

import streamlit as st
import uuid
from typing import Optional, Dict, Any

# Import the core RAG system creation function and RAGResponse/QueryType
from main import create_rag_system # This function returns the UnifiedRAGSystem
from conversational_rag_system import RAGResponse, QueryType # Import RAGResponse and QueryType Enum

class StreamlitInterface:
    """Clean Streamlit interface with single responsibility: UI only."""

    def __init__(self):
        # The actual RAG system instance will be stored in Streamlit's cache_resource
        pass 

    def run(self):
        """Main Streamlit app entry point."""
        # Page configuration
        st.set_page_config(
            page_title="Medical RAG Assistant",
            page_icon="🏥",
            layout="wide",
            initial_sidebar_state="expanded"
        )

        # Ensure RAG system is initialized and cached
        # This will call create_rag_system() from your main.py only once.
        self._load_and_cache_rag_system()

        # If system initialization failed, display error and stop.
        if st.session_state.get("rag_system_ready") is not True:
            st.error("RAG System failed to initialize. Please check console/terminal for details from main.py.")
            st.stop() # Stops the script execution

        # Main interface
        self._render_main_interface()

    @st.cache_resource(show_spinner=False) # Use Streamlit's caching for heavy resources
    def _load_and_cache_rag_system(_self):
        """Initializes and caches the RAG system using create_rag_system from main.py."""
        if "rag_system_instance" not in st.session_state:
            with st.spinner("Initializing Medical RAG System... This might take a moment."):
                rag_system = create_rag_system() # Call your main.py's function
                if rag_system:
                    st.session_state.rag_system_instance = rag_system
                    st.session_state.rag_system_ready = True
                    st.success("System initialized successfully!")
                else:
                    st.session_state.rag_system_instance = None
                    st.session_state.rag_system_ready = False
                    st.error("Failed to initialize system. Check configuration and console/terminal for details.")
        return st.session_state.rag_system_instance # Return the cached instance


    def _render_main_interface(self):
        """Render the main chat interface."""
        st.title("🏥 Medical RAG Assistant")
        st.markdown("Ask questions about mental health conditions, trauma, and related topics.")

        # Sidebar
        self._render_sidebar()

        # Main chat interface layout
        col1, col2 = st.columns([3, 1])

        with col1:
            self._render_chat_interface()

        with col2:
            self._render_info_panel()

    def _render_sidebar(self):
        """Render sidebar with session management."""
        with st.sidebar:
            st.header("Session Management")

            # Current session info
            if "session_id" not in st.session_state:
                st.session_state.session_id = str(uuid.uuid4())

            st.info(f"Current Session: {st.session_state.session_id[:8]}...")

            # New session button
            if st.button("Start New Session", help="Clear chat history and start a new conversation."):
                st.session_state.session_id = str(uuid.uuid4())
                st.session_state.messages = []
                st.rerun()

            # Simplified System Status (since main.py doesn't expose detailed stats)
            st.header("System Status")
            if st.session_state.get("rag_system_ready"):
                st.success("✅ RAG System Operational")
            else:
                st.error("❌ RAG System Offline")


            # Usage guidelines
            st.header("Usage Guidelines")
            st.markdown("""
            **This system provides:**
            - Educational information about mental health
            - DSM-5-TR based explanations
            - Professional guidance recommendations

            **Important:**
            - Not a substitute for professional care
            - Always consult healthcare providers
            - For emergencies, contact crisis services
            """)

    def _render_chat_interface(self):
        """Render the main chat interface."""
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []
            # Add a welcome message from the assistant on first load
            st.session_state.messages.append({"role": "assistant", "content": "Hello! How can I assist you today regarding medical information?"})

        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                # Show metadata for assistant messages
                if message["role"] == "assistant" and "metadata" in message:
                    self._render_response_metadata(message["metadata"])

        # Chat input
        if prompt := st.chat_input("Ask your medical question...", disabled=not st.session_state.get("rag_system_ready")):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})

            with st.chat_message("user"):
                st.markdown(prompt)

            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    # Retrieve the cached RAG system instance
                    rag_system = st.session_state.rag_system_instance
                    response = self._get_rag_response(prompt, rag_system)

                if response:
                    # Determine the main content to display based on response type
                    main_content = response.answer
                    if response.relevant_information and response.query_type == QueryType.TRAUMA_EXPERIENCE:
                        main_content = response.relevant_information # For trauma, relevant_info is the main content

                    st.markdown(main_content)

                    # Display professional guidance if present and appropriate
                    if response.guidance_for_next_steps:
                        st.info(f"**Professional Guidance:** {response.guidance_for_next_steps}")

                    # Display sources in an expander
                    if response.sources:
                        with st.expander("Sources"):
                            for i, source_content in enumerate(response.sources[:5], 1): # Show up to 5 sources
                                st.markdown(f"**Source {i}:**")
                                # Consider extracting metadata from sources if available and display
                                st.text(source_content[:250] + "...") # Show a snippet of the content
                                # If you eventually want to show source_file or Section, your `MedicalRetriever`
                                # would need to return the full Langchain Document object or a dict with metadata.
                                # For now, it returns only page_content strings.

                    # Add to session state
                    assistant_message = {
                        "role": "assistant",
                        "content": main_content, # Store the actual displayed content
                        "metadata": {
                            "confidence": getattr(response, 'confidence', None),
                            "query_type": getattr(response, 'query_type', None), # This will be the QueryType enum
                            "timestamp": getattr(response, 'timestamp', None),
                            "sources_count": len(getattr(response, 'sources', [])),
                            "guidance_provided": bool(getattr(response, 'guidance_for_next_steps', None)), # Simple bool
                            "is_personal_query": response.metadata.get('is_personal', False) # Extract from RAGResponse metadata
                        }
                    }
                    st.session_state.messages.append(assistant_message)

                    # Show response metadata
                    self._render_response_metadata(assistant_message["metadata"])
                else:
                    st.error("Failed to generate response. Please try again.")

    def _render_response_metadata(self, metadata: Dict[str, Any]):
        """Render response metadata in expandable section."""
        with st.expander("Response Details", expanded=False):
            col1, col2, col3 = st.columns(3)

            with col1:
                confidence = metadata.get('confidence')
                st.metric("Confidence", f"{confidence:.1%}" if confidence is not None else "N/A")

            with col2:
                query_type_enum = metadata.get('query_type')
                # If query_type_enum is an Enum, get its value for display
                display_query_type = query_type_enum.value if isinstance(query_type_enum, QueryType) else query_type_enum
                st.metric("Query Type", display_query_type if display_query_type else 'Unknown')

            with col3:
                st.metric("Sources", metadata.get('sources_count', 0))

            if metadata.get('guidance_provided'): # Changed key to match what's stored
                st.markdown("**Professional Guidance Provided:** ✅")
            if metadata.get('is_personal_query'): # New metric
                st.markdown("**Personal Query:** ✅")
            
            # Optional: Display more internal metadata for debugging
            # st.json(metadata)


    def _render_info_panel(self):
        """Render information panel."""
        st.header("Quick Info")

        # Response types explanation
        with st.expander("Response Types"):
            st.markdown("""
            **General Queries:**
            - Educational information
            - Clinical explanations
            - Factual responses

            **Personal Experiences:**
            - Relevant criteria information
            - Professional guidance
            - Support resources
            """)

        # Emergency resources
        with st.expander("Emergency Resources"):
            st.markdown("""
            **Crisis Support:**
            - National Suicide Prevention Lifeline: 988
            - Crisis Text Line: Text HOME to 741741
            - Emergency Services: 911

            **Professional Help:**
            - Psychology Today: Find therapists
            - SAMHSA Treatment Locator
            - Your primary care provider
            """)

        # Recent session activity
        if len(st.session_state.get("messages", [])) > 0:
            st.header("Session Summary")
            st.info(f"Total Messages: {len(st.session_state.messages) - 1}") # Subtract 1 for initial welcome message

            # Count query types from assistant messages
            query_types_from_history = []
            for msg in st.session_state.messages:
                if msg["role"] == "assistant" and "metadata" in msg:
                    qt = msg["metadata"].get("query_type")
                    if isinstance(qt, QueryType): # Check if it's the Enum type
                        query_types_from_history.append(qt.value)
                    elif qt: # If it's already a string/value (fallback)
                        query_types_from_history.append(qt)

            if query_types_from_history:
                general_count = query_types_from_history.count(QueryType.GENERAL.value)
                personal_count = query_types_from_history.count(QueryType.TRAUMA_EXPERIENCE.value)

                st.markdown(f"""
                - General queries: {general_count}
                - Personal experiences: {personal_count}
                """)
            else:
                st.markdown("No categorized queries yet.")


    def _get_rag_response(self, query: str, rag_system_instance: Any) -> Optional[RAGResponse]:
        """Get response from RAG system."""
        try:
            if rag_system_instance:
                return rag_system_instance.process_query(
                    query=query,
                    session_id=st.session_state.session_id # Pass current session ID for memory
                )
            st.error("RAG system not available in session state.")
            return None
        except Exception as e:
            st.error(f"Error processing query: {e}")
            # For debugging in console, you might uncomment this:
            # import traceback
            # traceback.print_exc()
            return None

def main():
    """Main entry point for Streamlit app."""
    interface = StreamlitInterface()
    interface.run()

if __name__ == "__main__":
    main()

