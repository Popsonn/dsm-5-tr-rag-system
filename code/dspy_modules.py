# dspy_modules.py
"""Clean DSPy Components System for Medical RAG - Fixed logic for differential diagnosis."""

import dspy
from typing import Optional, Dict, List, Literal, Tuple

# ===================================
# SIGNATURE DEFINITIONS
# ===================================

class EnhancedIntentSignature(dspy.Signature):
    """Enhanced intent classification that handles all query types and context."""
    
    user_input = dspy.InputField(desc="The user's raw input text (question, symptom description, or concern)")
    conversation_context = dspy.InputField(desc="Previous conversation exchanges for context, can be empty string if no context")
    
    predicted_category: Literal['general', 'trauma_experience'] = dspy.OutputField(
        desc="Classification category. Must be exactly 'general' for educational questions or 'trauma_experience' for personal symptom descriptions."
    )
    is_followup: bool = dspy.OutputField(
        desc="True if this query is following up on previous conversation, False for new topics"
    )
    is_personal: bool = dspy.OutputField(
        desc="True if describing personal experiences/symptoms, False for general information seeking"
    )
    confidence: float = dspy.OutputField(
        desc="Confidence score 0.0-1.0 for the classification"
    )
    requires_differential_diagnosis: bool = dspy.OutputField(
        desc="True if the query implies a need to explore multiple potential disorders "
             "based on presented questions, symptoms or concerns or explicitly asks for differentiation/alternatives. "
             "False if the query is seeking information on a single, specific disorder."
    )

class MedicalQASignature(dspy.Signature):
    """Answers medical questions grounded in DSM-5-TR. Does not provide diagnoses."""
    
    context = dspy.InputField(desc="Relevant medical context from DSM-5-TR, Trauma- and Stressor-Related Disorders chapter.")
    user_input = dspy.InputField(desc="Medical question or query.")
    
    answer = dspy.OutputField(desc="Comprehensive and factual answer, grounded in the provided context. Avoids diagnostic statements for personal queries. If the question implies a personal diagnosis, explain relevant criteria and strongly advise professional consultation.")

class TraumaGuidanceSignature(dspy.Signature):
    """Provides information on trauma criteria and professional guidance for personal experiences."""
    
    context = dspy.InputField(desc="DSM-5-TR criteria and descriptions for Trauma- and Stressor-Related Disorders.")
    user_input = dspy.InputField(desc="A user's description of their personal experiences, symptoms, or concerns.")
    
    relevant_information = dspy.OutputField(desc="Information extracted from DSM-5-TR criteria that is relevant to the user's described experience. This *does not* state if the user meets criteria or has a disorder, but explains what criteria are generally associated with such experiences according to the DSM-5-TR. Maintain a neutral, informative tone.")
    guidance_for_next_steps = dspy.OutputField(desc="Clear, empathetic guidance advising the user to seek consultation with a qualified mental health professional for proper evaluation and personalized support, and explaining *why* professional assessment is necessary.")

class DisorderExtractionSignature(dspy.Signature):
    """
    Extracts all specific mental health disorder names from the user's query,
    if explicitly mentioned or clearly implied, from the DSM-5-TR.
    """
    user_query = dspy.InputField(desc="The user's input question or statement.")
    extracted_disorder_names: List[str] = dspy.OutputField(
        desc="A list of exact names of specific mental health disorders from the DSM-5-TR "
             "(e.g., ['Acute Stress Disorder', 'Posttraumatic Stress Disorder']). "
             "Return an empty list if no specific disorder is clearly mentioned or implied in the query. "
             "Ensure names match the 'Main Title' metadata exactly."
    )

class ClinicalIndicatorSignature(dspy.Signature):
    """
    Extract clinical indicators from user query to support disorder-aware retrieval filtering.
    Considers all 6 trauma/stressor-related disorders and their key differentiating features.
    """
    user_query = dspy.InputField(desc="User's question about trauma or behavioral symptoms.")
    
    # Timeframe extraction - critical for Acute Stress vs PTSD
    timeframe_mentioned: Optional[str] = dspy.OutputField(
        desc="Any time reference like '3 weeks ago', '6 months', 'recently', or 'since childhood'."
    )
    timeframe_category: Literal['recent', 'extended', 'chronic', 'developmental', 'unspecified'] = dspy.OutputField(
        desc="'recent' for under 1 month, 'extended' for 1+ months, 'chronic' for ongoing/years, 'developmental' for early childhood/before age 5, 'unspecified' if none given."
    )
    
    # Symptom pattern extraction
    symptom_categories: List[str] = dspy.OutputField(
        desc="Mentioned symptom types from: intrusive, avoidance, arousal, dissociative, mood, behavioral, attachment, social."
    )
    
    # Context indicators
    trauma_type: Optional[str] = dspy.OutputField(
        desc="Type of trauma if present: accident, abuse, violence, death, medical, natural disaster, etc."
    )
    
    # Developmental/attachment indicators - critical for RAD/DSED
    developmental_context: Optional[str] = dspy.OutputField(
        desc="Signs of developmental stage or caregiver issues: 'early childhood', 'before age 5', 'doesn't seek comfort', 'indiscriminate attachment', 'overly friendly with strangers', 'caregiver neglect'."
    )
    
    # Adjustment context - for Adjustment Disorders
    stressor_context: Optional[str] = dspy.OutputField(
        desc="Non-traumatic life stressors mentioned: job loss, divorce, moving, relationship issues, academic stress, etc."
    )

# ===================================
# RETRIEVER CLASS
# ===================================

class MedicalRetriever:
    """Medical document retriever using the underlying vector store directly for dynamic filtering."""
    
    def __init__(self, vector_store_client, top_k: int = 5, score_threshold: Optional[float] = None):
        self.vector_store = vector_store_client
        self.top_k = top_k
        self.score_threshold = score_threshold
    
    def retrieve(self, query: str, metadata_filter: Optional[Dict] = None) -> List[str]:
        """
        Retrieve relevant documents for query with optional metadata filtering.
        Applies score threshold if provided.
        """
        try:
            if self.score_threshold is not None:
                # Use similarity search with score threshold
                results_with_scores = self.vector_store.similarity_search_with_score(
                    query, k=self.top_k, filter=metadata_filter
                )
                docs = [doc for doc, score in results_with_scores if score >= self.score_threshold]
            elif metadata_filter:
                # Use similarity search with filter but no score threshold
                docs = self.vector_store.similarity_search(query, k=self.top_k, filter=metadata_filter)
            else:
                # Regular similarity search
                docs = self.vector_store.similarity_search(query, k=self.top_k)

            if docs:
                return [doc.page_content for doc in docs]
            return []
            
        except Exception as e:
            print(f"Retrieval error in MedicalRetriever: {e}")
            return []

# ===================================
# MODULE DEFINITIONS  
# ===================================

class EnhancedIntentClassifier(dspy.Module):
    """Single intent classifier that handles all classification needs."""
    
    def __init__(self):
        super().__init__()
        self.classifier = dspy.ChainOfThought(EnhancedIntentSignature)
    
    def forward(self, user_input: str, conversation_context: str = "") -> Tuple[str, bool, bool, float, bool]:
        """
        Classify query with full context awareness.
        
        Returns:
            Tuple of (predicted_category, is_followup, is_personal, confidence, requires_differential_diagnosis)
        """
        try:
            result = self.classifier(
                user_input=user_input,
                conversation_context=conversation_context
            )
            
            return (
                result.predicted_category,
                result.is_followup,
                result.is_personal,
                result.confidence,
                result.requires_differential_diagnosis  # FIXED: Added missing comma
            )
        except Exception as e:
            print(f"Classification error: {e}")
            # Fallback values in case of error
            return ("general", False, False, 0.5, False)

class MedicalQAModule(dspy.Module):
    """General medical Q&A module."""
    
    def __init__(self, retriever: MedicalRetriever, context_docs_limit: int = 3):
        super().__init__()
        self.retriever = retriever
        self.qa_chain = dspy.ChainOfThought(MedicalQASignature)
        self.context_docs_limit = context_docs_limit
    
    def forward(self, user_input: str, metadata_filter: Optional[Dict] = None):
        """Generate answer for medical question with context retrieval."""
        print(f"\n--- MedicalQAModule Retrieval ---")
        print(f"Query for retrieval: '{user_input}'")
        print(f"Metadata filter applied: {metadata_filter}")

        context_docs = self.retriever.retrieve(user_input, metadata_filter)
        
        print(f"Retrieved {len(context_docs)} documents for MedicalQAModule.")
        if context_docs:
            print(f"First context doc (start): {context_docs[0][:200]}...")
        else:
            print("No context documents retrieved internally by MedicalQAModule!")

        context = "\n\n".join(context_docs[:self.context_docs_limit])
        dspy_output = self.qa_chain(context=context, user_input=user_input)
        print(f"Context passed to LLM (length {len(context)}): {context[:200]}...")
        print(f"--- End MedicalQAModule Retrieval ---\n")
        
        return dspy_output,context_docs

class TraumaGuidanceModule(dspy.Module):
    """Specialized module for trauma-related personal experiences."""
    
    def __init__(self, retriever: MedicalRetriever, context_docs_limit: int = 3):
        super().__init__()
        self.retriever = retriever
        self.guidance_chain = dspy.ChainOfThought(TraumaGuidanceSignature)
        self.context_docs_limit = context_docs_limit
    
    def forward(self, user_input: str, metadata_filter: Optional[Dict] = None):
        """Provide trauma-related information and professional guidance."""
        # Default to trauma-related documents if no specific filter is provided
        print(f"\n--- TraumaGuidanceModule Retrieval ---")
        print(f"Query for retrieval: '{user_input}'")
        print(f"Metadata filter applied: {metadata_filter}")
        
        context_docs = self.retriever.retrieve(user_input, metadata_filter)

        print(f"Retrieved {len(context_docs)} documents for TraumaGuidanceModule.")
        if context_docs:
            print(f"First context doc (start): {context_docs[0][:200]}...")
        else:
            print("No context documents retrieved internally by TraumaGuidanceModule!")

        context = "\n\n".join(context_docs[:self.context_docs_limit])
        dspy_output = self.guidance_chain(context=context, user_input=user_input)
        print(f"Context passed to LLM (length {len(context)}): {context[:200]}...")
        print(f"--- End TraumaGuidanceModule Retrieval ---\n")
        
        return dspy_output, context_docs # <--- ADDED context_docs

class DisorderExtractor(dspy.Module):
    """
    Module to extract specific disorder names from a user query using an LLM.
    """
    def __init__(self, known_disorders: List[str]):
        super().__init__()
        self.extractor = dspy.ChainOfThought(DisorderExtractionSignature)
        self.known_disorders_lower = {d.lower() for d in known_disorders}
        self.known_disorders_map = {d.lower(): d for d in known_disorders}

    def forward(self, user_query: str) -> List[str]:
        prediction = self.extractor(user_query=user_query)
        
        valid_disorders = []
        if prediction.extracted_disorder_names:
            for extracted_name in prediction.extracted_disorder_names:
                cleaned_name = extracted_name.strip()
                if cleaned_name.lower() in self.known_disorders_lower:
                    valid_disorders.append(self.known_disorders_map[cleaned_name.lower()])
        
        return valid_disorders

class ClinicalIndicatorExtractor(dspy.Module):
    """Enhanced extractor for clinical indicators across all 6 trauma/stressor disorders."""
    
    def __init__(self):
        super().__init__()
        self.extractor = dspy.ChainOfThought(ClinicalIndicatorSignature)
    
    def forward(self, user_query: str) -> Dict[str, any]:
        """Extract comprehensive clinical indicators from query."""
        try:
            result = self.extractor(user_query=user_query)
            return {
                'timeframe_mentioned': result.timeframe_mentioned,
                'timeframe_category': result.timeframe_category,
                'symptom_categories': result.symptom_categories,
                'trauma_type': result.trauma_type,
                'developmental_context': result.developmental_context,
                'stressor_context': result.stressor_context
            }
        except Exception as e:
            print(f"Clinical indicator extraction error: {e}")
            return {
                'timeframe_mentioned': None,
                'timeframe_category': 'unspecified',
                'symptom_categories': [],
                'trauma_type': None,
                'developmental_context': None,
                'stressor_context': None
            }

# Known disorders list
known_disorders = [
    "Acute Stress Disorder",
    "Posttraumatic Stress Disorder", 
    "Prolonged Grief Disorder",
    "Adjustment Disorders",
    "Reactive Attachment Disorder",
    "Disinhibited Social Engagement Disorder"
]
class UnifiedMedicalRAGPipeline(dspy.Module):
    """Single unified pipeline that routes to appropriate modules."""
    
    def __init__(self, retriever: MedicalRetriever, context_docs_limit: int = 3):
        super().__init__()
        self.retriever = retriever
        self.intent_classifier = EnhancedIntentClassifier()
        self.disorder_extractor = DisorderExtractor(known_disorders)
        self.clinical_extractor = ClinicalIndicatorExtractor()
        self.medical_qa = MedicalQAModule(retriever, context_docs_limit)
        self.trauma_guidance = TraumaGuidanceModule(retriever, context_docs_limit)
    
    def forward(self, user_input: str, conversation_context: str = ""):
        """
        Process query through unified pipeline with automatic routing.
        
        Returns:
            Tuple of (dspy_response, classification_info)
        """
        # Get classification
        predicted_category, is_followup, is_personal, confidence, requires_differential_diagnosis = self.intent_classifier.forward(
            user_input, conversation_context
        )
        
        # Enhanced input for follow-ups
        enhanced_input = user_input
        if is_followup and conversation_context:
            last_response = self._extract_last_response(conversation_context)
            if last_response:
                enhanced_input = f"Previous Assistant Response: {last_response[:200]}...\n\nFollow-up: {user_input}"

        # Extract disorder names and clinical indicators
        extracted_disorder_names = self.disorder_extractor.forward(user_query=user_input)
        clinical_indicators = self.clinical_extractor.forward(user_query=user_input)
        
        # ENHANCED: Smart filtering logic using all clinical indicators
        # --- START OF REFINED FILTERING LOGIC ---

        # 1. Initialize candidate_disorders list
        candidate_disorders = []

        # 2. Populate candidate_disorders based on diagnosis requirements
        if requires_differential_diagnosis:
            # Start with explicitly mentioned disorders
            if extracted_disorder_names:
                candidate_disorders.extend(extracted_disorder_names)
            
            # Add disorders based on clinical indicators (your existing logic)
            timeframe_cat = clinical_indicators['timeframe_category']
            developmental_ctx = clinical_indicators['developmental_context']
            stressor_ctx = clinical_indicators['stressor_context']
            symptom_cats = clinical_indicators['symptom_categories']
            
            # Timeframe-based suggestions
            if timeframe_cat == 'recent':
                candidate_disorders.extend(["Acute Stress Disorder", "Posttraumatic Stress Disorder"])
            elif timeframe_cat == 'extended':
                candidate_disorders.extend(["Posttraumatic Stress Disorder", "Acute Stress Disorder"])
            elif timeframe_cat == 'developmental':
                candidate_disorders.extend(["Reactive Attachment Disorder", "Disinhibited Social Engagement Disorder"])
            
            # Developmental context suggestions
            if developmental_ctx and any(keyword in developmental_ctx.lower() for keyword in 
                ['before age 5', 'early childhood', 'caregiver', 'attachment', 'comfort']):
                candidate_disorders.extend(["Reactive Attachment Disorder", "Disinhibited Social Engagement Disorder"])
            
            # Stressor context suggestions
            if stressor_ctx:
                candidate_disorders.append("Adjustment Disorders")
            
            # Symptom-based suggestions
            if 'attachment' in symptom_cats:
                candidate_disorders.extend(["Reactive Attachment Disorder", "Disinhibited Social Engagement Disorder"])
            if 'dissociative' in symptom_cats:
                candidate_disorders.extend(["Acute Stress Disorder", "Posttraumatic Stress Disorder"])
            
            # Remove duplicates and limit to known disorders after populating
            candidate_disorders = list(set(candidate_disorders))
            candidate_disorders = [d for d in candidate_disorders if d in known_disorders]
        else:
            # If not differential diagnosis, and we have extracted names, use them directly
            if extracted_disorder_names:
                candidate_disorders.extend(extracted_disorder_names) # Use extend to maintain consistency with list
            # No need for duplicates/known_disorders check if extracted_disorder_names is already clean
            # but good practice to ensure it if coming from an outside source
            candidate_disorders = list(set(candidate_disorders)) # Still good to deduplicate
            candidate_disorders = [d for d in candidate_disorders if d in known_disorders]


        # 3. Build ChromaDB-compatible filter step by step using filter_conditions list
        filter_conditions = []
        
        # Add chapter condition for trauma
        if predicted_category == "trauma_experience":
            filter_conditions.append({"chapter_title": {"$eq": "Trauma and Stressor-Related Disorder"}})
        
        # Add disorder conditions
        if candidate_disorders: # This list is now consistently populated
            if len(candidate_disorders) == 1:
                filter_conditions.append({"Main Title": {"$eq": candidate_disorders[0]}})
            else:
                filter_conditions.append({"Main Title": {"$in": candidate_disorders}})
        
        # Create final filter
        if len(filter_conditions) == 1:
            final_retrieval_filter = filter_conditions[0]
        elif len(filter_conditions) > 1:
            final_retrieval_filter = {"$and": filter_conditions}
        else:
            final_retrieval_filter = None
        
        # --- END OF REFINED FILTERING LOGIC ---

        print(f"\n=== RETRIEVAL STRATEGY ===")
        print(f"Query: {user_input}")
        print(f"Category: {predicted_category}")
        print(f"Requires differential: {requires_differential_diagnosis}")
        print(f"Extracted disorders: {extracted_disorder_names}")
        print(f"Clinical indicators: {clinical_indicators}")
        print(f"Final filter: {final_retrieval_filter}") # This print will now show the correct $and structure
        print(f"=========================\n")

        # Route to appropriate module
        if predicted_category == "trauma_experience":
            dspy_response, retrieved_sources = self.trauma_guidance(user_input=enhanced_input, metadata_filter=final_retrieval_filter)
        else:
            dspy_response, retrieved_sources = self.medical_qa(user_input=enhanced_input, metadata_filter=final_retrieval_filter)
        
        # Return response with classification info
        classification_info = {
            "predicted_category": predicted_category,
            "is_followup": is_followup,
            "is_personal": is_personal,
            "confidence": confidence,
            "requires_differential_diagnosis": requires_differential_diagnosis,
            "extracted_disorders": extracted_disorder_names,
            "clinical_indicators": clinical_indicators
        }
        
        return dspy_response, classification_info, retrieved_sources
    
    def _extract_last_response(self, conversation_context: str) -> str:
        """Extract last assistant response from conversation context."""
        lines = conversation_context.split('\n')
        for line in reversed(lines):
            if line.startswith("Assistant:"):
                return line.replace("Assistant:", "").strip()
        return ""
# ===================================
# SYSTEM SETUP
# ===================================

def setup_dspy_system(
    rag_pipeline_instance,
    llm_model_name: str,
    llm_api_key: str,
    retriever_top_k: int,
    retriever_score_threshold: Optional[float],
    qa_context_docs_limit: int
):
    """
    Setup complete unified DSPy system.
    
    Args:
        rag_pipeline_instance: An initialized RAGPipeline object (containing the vectorstore).
        llm_model_name (str): Name of the LLM model to use (e.g., 'llama-3.1-8b-instant').
        llm_api_key (str): API key for the LLM provider.
        retriever_top_k (int): Number of top documents to retrieve.
        retriever_score_threshold (Optional[float]): Minimum similarity score for retrieved documents.
        qa_context_docs_limit (int): Number of retrieved documents to use as context for QA/guidance.
    
    Returns:
        UnifiedMedicalRAGPipeline: Configured pipeline ready to use
    """
    # Configure DSPy with LLM
    lm = dspy.LM(model=llm_model_name, api_key=llm_api_key)
    
    if not hasattr(dspy, "_already_configured"):
        try:
            dspy.configure(lm=lm)
            dspy._already_configured = True
            print(f"✅ DSPy configured successfully with model: {llm_model_name}")
        except RuntimeError as e:
            if "can only be changed by the thread" in str(e):
                print("ℹ️ DSPy already configured in another thread")
                dspy._already_configured = True
            else:
                raise e
    else:
        print(f"ℹ️ DSPy already configured")
    
    # Initialize retriever with configurable top_k and score_threshold
    retriever = MedicalRetriever(
        rag_pipeline_instance.vectorstore,
        top_k=retriever_top_k,
        score_threshold=retriever_score_threshold
    )
    
    # Initialize pipeline with configurable context_docs_limit
    pipeline = UnifiedMedicalRAGPipeline(retriever, qa_context_docs_limit)
    
    return pipeline