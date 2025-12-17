"""
Coverage Analyzer
=================
Analyzes if downloaded content covers the user's query sufficiently.

HOW IT WORKS:
1. Extract key topics from original query
2. Check if downloaded content mentions these topics
3. Calculate coverage score
4. Identify gaps (missing topics)

EXAMPLE:
Query: "quantum computing applications in healthcare"
Topics: [quantum computing, applications, healthcare]

Downloaded content:
- Doc 1: Quantum computing basics ✅
- Doc 2: Quantum algorithms ✅
- Doc 3: Quantum hardware ✅
- Doc 4: General applications ✅
- Doc 5: More algorithms ✅

Coverage check:
- "quantum computing" → Found in 5/5 docs ✅ (100%)
- "applications" → Found in 1/5 docs ⚠️ (20%)
- "healthcare" → Found in 0/5 docs ❌ (0%)

Overall coverage: 40% → NEED ROUND 2!
Gap: "healthcare applications"
"""

from typing import List, Dict, Set
import logging
from sentence_transformers import SentenceTransformer
import numpy as np

# Import config
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import COVERAGE_THRESHOLD, MIN_SOURCES_REQUIRED

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CoverageAnalyzer:
    """
    Analyzes content coverage for a query.
    
    Usage:
        analyzer = CoverageAnalyzer()
        
        coverage = analyzer.analyze(
            query="quantum computing in healthcare",
            documents=[doc1, doc2, doc3]
        )
        
        if not coverage['is_complete']:
            print("Gaps:", coverage['gaps'])
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize analyzer.
        
        Args:
            model_name: Sentence transformer model for semantic matching
        """
        logger.info("🔧 Initializing CoverageAnalyzer...")
        self.embedding_model = SentenceTransformer(model_name)
        logger.info("✅ CoverageAnalyzer initialized")
    
    
    def analyze(self, query: str, documents: List[Dict]) -> Dict:
        """
        Analyze coverage of documents for query.
        
        Args:
            query: Original user query
            documents: List of parsed documents from parser
                      Each doc has: {"text": "...", "title": "...", "paragraphs": [...]}
        
        Returns:
            {
                "coverage_score": 0.85,        # 0-1 (how much is covered)
                "is_complete": True/False,     # Above threshold?
                "topics_covered": ["quantum", "computing"],
                "topics_missing": ["healthcare"],
                "gaps": ["healthcare applications"],
                "doc_topic_matrix": {...}      # Which docs cover which topics
            }
        """
        logger.info(f"📊 Analyzing coverage for query: '{query}'")
        
        # Filter successful documents
        successful_docs = [doc for doc in documents if doc.get('success', False)]
        
        if len(successful_docs) < MIN_SOURCES_REQUIRED:
            logger.warning(f"⚠️  Only {len(successful_docs)} documents (need {MIN_SOURCES_REQUIRED})")
            return self._insufficient_sources_result(query, successful_docs)
        
        # Step 1: Extract key topics from query
        query_topics = self._extract_query_topics(query)
        logger.info(f"   Query topics: {query_topics}")
        
        # Step 2: Check which documents cover which topics
        doc_topic_coverage = self._check_topic_coverage(query_topics, successful_docs)
        
        # Step 3: Calculate coverage scores
        topic_scores = {}
        for topic in query_topics:
            docs_covering = sum(1 for doc_id, topics in doc_topic_coverage.items() if topic in topics)
            score = docs_covering / len(successful_docs)
            topic_scores[topic] = score
        
        # Step 4: Determine overall coverage
        overall_score = sum(topic_scores.values()) / len(query_topics) if query_topics else 0
        
        # Step 5: Identify gaps
        topics_covered = [topic for topic, score in topic_scores.items() if score >= 0.3]
        topics_missing = [topic for topic, score in topic_scores.items() if score < 0.3]
        
        # Step 6: Generate gap descriptions
        gaps = self._generate_gap_descriptions(query, topics_missing)
        
        is_complete = overall_score >= COVERAGE_THRESHOLD and len(topics_missing) == 0
        
        logger.info(f"   Coverage score: {overall_score:.2f}")
        logger.info(f"   Topics covered: {topics_covered}")
        logger.info(f"   Topics missing: {topics_missing}")
        logger.info(f"   Is complete: {is_complete}")
        
        return {
            "coverage_score": overall_score,
            "is_complete": is_complete,
            "topics_covered": topics_covered,
            "topics_missing": topics_missing,
            "topic_scores": topic_scores,
            "gaps": gaps,
            "doc_topic_matrix": doc_topic_coverage,
            "num_documents": len(successful_docs)
        }
    
    
    def _extract_query_topics(self, query: str) -> List[str]:
        """
        Extract key topics from query.
        
        Strategy:
        - Split into words
        - Remove stop words
        - Keep important terms (nouns, verbs)
        - Combine meaningful phrases
        
        Example:
        "quantum computing applications in healthcare"
        → ["quantum computing", "applications", "healthcare"]
        """
        # Simple approach: split and filter
        stop_words = {
            'in', 'on', 'at', 'to', 'for', 'of', 'the', 'a', 'an', 'and', 'or', 
            'but', 'is', 'are', 'was', 'were', 'what', 'how', 'why', 'when', 'where'
        }
        
        words = query.lower().split()
        
        # Remove stop words
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        
        # Look for meaningful phrases (2-3 word combinations)
        topics = []
        
        # Add bigrams (2-word phrases)
        for i in range(len(keywords) - 1):
            phrase = f"{keywords[i]} {keywords[i+1]}"
            topics.append(phrase)
        
        # Add individual keywords
        topics.extend(keywords)
        
        # Remove duplicates, keep order
        seen = set()
        unique_topics = []
        for topic in topics:
            if topic not in seen:
                seen.add(topic)
                unique_topics.append(topic)
        
        return unique_topics[:10]  # Limit to top 10 topics
    
    
    def _check_topic_coverage(self, topics: List[str], documents: List[Dict]) -> Dict:
        """
        Check which documents cover which topics.
        
        Uses semantic similarity (not just keyword matching).
        
        Returns:
            {
                "doc_0": ["quantum computing", "applications"],
                "doc_1": ["quantum computing"],
                "doc_2": ["healthcare"],
                ...
            }
        """
        doc_topic_matrix = {}
        
        # Encode topics
        topic_embeddings = self.embedding_model.encode(topics)
        
        for doc_id, doc in enumerate(documents):
            text = doc.get('text', '')
            
            if not text:
                doc_topic_matrix[f"doc_{doc_id}"] = []
                continue
            
            # Split into chunks (avoid length limits)
            max_length = 500  # words
            words = text.split()
            chunks = []
            for i in range(0, len(words), max_length):
                chunk = ' '.join(words[i:i+max_length])
                chunks.append(chunk)
            
            # Encode chunks
            chunk_embeddings = self.embedding_model.encode(chunks)
            
            # Check which topics are covered
            covered_topics = []
            
            for topic_idx, topic in enumerate(topics):
                topic_emb = topic_embeddings[topic_idx]
                
                # Check similarity with each chunk
                similarities = []
                for chunk_emb in chunk_embeddings:
                    sim = self._cosine_similarity(topic_emb, chunk_emb)
                    similarities.append(sim)
                
                # If any chunk has high similarity, topic is covered
                max_sim = max(similarities) if similarities else 0
                
                if max_sim > 0.5:  # Threshold for "covered"
                    covered_topics.append(topic)
            
            doc_topic_matrix[f"doc_{doc_id}"] = covered_topics
        
        return doc_topic_matrix
    
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm_a = np.linalg.norm(vec1)
        norm_b = np.linalg.norm(vec2)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot_product / (norm_a * norm_b)
    
    
    def _generate_gap_descriptions(self, query: str, missing_topics: List[str]) -> List[str]:
        """
        Generate human-readable gap descriptions (UNIQUE only).
        
        Example:
        Query: "quantum computing in healthcare"
        Missing: ["healthcare", "healthcare applications", "medical"]
        → Gaps: ["healthcare applications", "medical applications"] (deduplicated)
        """
        gaps = []
        seen = set()
        
        for topic in missing_topics:
            # Skip very generic single words
            if len(topic.split()) == 1 and len(topic) < 5:
                continue
            
            # Create gap phrase
            gap = f"{topic}"  # Keep it simple, don't repeat entire query
            
            # Add only if not seen before
            if gap.lower() not in seen:
                seen.add(gap.lower())
                gaps.append(gap)
        
        # Limit to top 5 most important gaps
        return gaps[:5]

    
    
    def _insufficient_sources_result(self, query: str, documents: List[Dict]) -> Dict:
        """Return result when insufficient sources."""
        return {
            "coverage_score": 0.0,
            "is_complete": False,
            "topics_covered": [],
            "topics_missing": self._extract_query_topics(query),
            "topic_scores": {},
            "gaps": [f"Insufficient sources for: {query}"],
            "doc_topic_matrix": {},
            "num_documents": len(documents)
        }
