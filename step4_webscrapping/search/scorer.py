"""
Result Scorer
=============
Scores search results to determine which ones to download.

SCORING DIMENSIONS (5):
1. Authority: How trustworthy is the domain?
2. Recency: How recent is the content?
3. Semantic Match: Does it match the query intent?
4. Diversity: Do we need more variety?
5. Geo-Relevance: Is geographic location relevant?

WHY SCORE BEFORE DOWNLOADING:
- Saves bandwidth (don't download junk)
- Saves time (only process quality sources)
- Improves accuracy (better sources = better answers)
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
from sentence_transformers import SentenceTransformer
import logging

# Import config
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SCORING_WEIGHTS, get_domain_authority

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ResultScorer:
    """
    Scores search results using 5 dimensions.
    
    Usage:
        scorer = ResultScorer()
        
        # Score a single result
        score = scorer.score_result(result, query="quantum computing")
        
        # Score and rank multiple results
        ranked = scorer.score_and_rank(results, query="quantum computing")
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the scorer.
        
        Args:
            model_name: Sentence transformer model for semantic matching
                       (default: all-MiniLM-L6-v2 - fast and accurate)
        """
        logger.info(f"🔧 Initializing ResultScorer...")
        logger.info(f"   Loading embedding model: {model_name}")
        
        # Load sentence transformer for semantic matching
        self.embedding_model = SentenceTransformer(model_name)
        
        # Cache for query embeddings (avoid recomputing)
        self.query_embedding_cache = {}
        
        # Track seen domains for diversity scoring
        self.seen_domains = {}
        
        logger.info("✅ ResultScorer initialized")
    
    
    def score_result(self, result: Dict, query: str, 
                    query_location: Optional[str] = None) -> float:
        """
        Calculate overall score for a single result.
        
        Args:
            result: Search result dict with keys: url, title, description, domain, published_date
            query: Original search query
            query_location: Optional location constraint (e.g., "India", "California")
            
        Returns:
            Final score between 0.0 and 1.0 (higher = better)
            
        How it works:
            1. Calculate each dimension score
            2. Apply weights from config
            3. Return weighted sum
        """
        # Calculate individual dimension scores
        authority_score = self._score_authority(result)
        recency_score = self._score_recency(result)
        semantic_score = self._score_semantic_match(result, query)
        diversity_score = self._score_diversity(result)
        geo_score = self._score_geo_relevance(result, query_location)
        
        # Apply weights and calculate final score
        final_score = (
            SCORING_WEIGHTS['authority'] * authority_score +
            SCORING_WEIGHTS['recency'] * recency_score +
            SCORING_WEIGHTS['semantic_match'] * semantic_score +
            SCORING_WEIGHTS['diversity'] * diversity_score +
            SCORING_WEIGHTS['geo_relevance'] * geo_score
        )
        
        # Log scoring breakdown (debug level)
        logger.debug(f"Score breakdown for {result.get('domain', 'unknown')}:")
        logger.debug(f"  Authority: {authority_score:.2f}")
        logger.debug(f"  Recency: {recency_score:.2f}")
        logger.debug(f"  Semantic: {semantic_score:.2f}")
        logger.debug(f"  Diversity: {diversity_score:.2f}")
        logger.debug(f"  Geo: {geo_score:.2f}")
        logger.debug(f"  → Final: {final_score:.2f}")
        
        return final_score
    
    
    def score_and_rank(self, results: List[Dict], query: str,
                       query_location: Optional[str] = None) -> List[Tuple[Dict, float]]:
        """
        Score all results and return them ranked by score.
        
        Args:
            results: List of search results
            query: Search query
            query_location: Optional location constraint
            
        Returns:
            List of (result, score) tuples, sorted by score descending
            
        Example:
            ranked = scorer.score_and_rank(results, "quantum computing")
            for result, score in ranked[:5]:  # Top 5
                print(f"{score:.2f} - {result['title']}")
        """
        logger.info(f"📊 Scoring {len(results)} results for query: '{query}'")
        
        # Reset diversity tracking for new scoring session
        self.seen_domains = {}
        
        # Score each result
        scored_results = []
        for result in results:
            score = self.score_result(result, query, query_location)
            scored_results.append((result, score))
        
        # Sort by score (highest first)
        ranked = sorted(scored_results, key=lambda x: x[1], reverse=True)
        
        logger.info(f"✅ Scoring complete. Top score: {ranked[0][1]:.2f}, Lowest: {ranked[-1][1]:.2f}")
        
        return ranked
    
    
    # ========================================================================
    # DIMENSION 1: AUTHORITY SCORE
    # ========================================================================
    
    def _score_authority(self, result: Dict) -> float:
        """
        Score based on domain authority.
        
        Uses pre-configured domain authority scores from config.py
        
        Returns:
            Score between 0.0 and 1.0
        """
        url = result.get('url', '')
        if not url:
            return 0.5  # Neutral score if no URL
        
        # Get authority from config (handles .gov, .edu patterns automatically)
        authority = get_domain_authority(url)
        
        return authority
    
    
    # ========================================================================
    # DIMENSION 2: RECENCY SCORE
    # ========================================================================
    
    def _score_recency(self, result: Dict) -> float:
        """
        Score based on how recent the content is.
        
        Scoring logic:
        - Content < 1 month old: 1.0 (excellent)
        - Content < 6 months old: 0.9 (very good)
        - Content < 1 year old: 0.8 (good)
        - Content < 2 years old: 0.6 (okay)
        - Content 2-5 years old: 0.4 (dated)
        - Content > 5 years old: 0.2 (very old)
        - No date available: 0.5 (neutral)
        
        Returns:
            Score between 0.0 and 1.0
        """
        published_date = result.get('published_date')
        
        if not published_date:
            return 0.5  # Neutral if no date
        
        try:
            # Parse date (format: YYYY-MM-DD)
            if isinstance(published_date, str):
                pub_date = datetime.strptime(published_date, "%Y-%m-%d")
            else:
                pub_date = published_date
            
            # Calculate age
            now = datetime.now()
            age = now - pub_date
            age_days = age.days
            
            # Score based on age
            if age_days < 30:  # Less than 1 month
                return 1.0
            elif age_days < 180:  # Less than 6 months
                return 0.9
            elif age_days < 365:  # Less than 1 year
                return 0.8
            elif age_days < 730:  # Less than 2 years
                return 0.6
            elif age_days < 1825:  # Less than 5 years
                return 0.4
            else:  # More than 5 years
                return 0.2
                
        except Exception as e:
            logger.debug(f"Date parsing failed: {e}")
            return 0.5  # Neutral on error
    
    
    # ========================================================================
    # DIMENSION 3: SEMANTIC MATCH SCORE
    # ========================================================================
    
    def _score_semantic_match(self, result: Dict, query: str) -> float:
        """
        Score based on semantic similarity between query and result.
        
        Uses sentence embeddings to measure how well the result matches
        the query intent (not just keyword matching).
        
        Args:
            result: Search result
            query: Search query
            
        Returns:
            Score between 0.0 and 1.0
        """
        # Get or compute query embedding
        if query not in self.query_embedding_cache:
            self.query_embedding_cache[query] = self.embedding_model.encode(query)
        query_embedding = self.query_embedding_cache[query]
        
        # Combine title and description for result text
        result_text = f"{result.get('title', '')} {result.get('description', '')}"
        
        if not result_text.strip():
            return 0.5  # Neutral if no text
        
        # Compute result embedding
        result_embedding = self.embedding_model.encode(result_text)
        
        # Calculate cosine similarity
        similarity = self._cosine_similarity(query_embedding, result_embedding)
        
        # Similarity is between -1 and 1, normalize to 0-1
        score = (similarity + 1) / 2
        
        return score
    
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Formula: cos(θ) = (A·B) / (||A|| × ||B||)
        
        Returns:
            Similarity score between -1 and 1
        """
        dot_product = np.dot(vec1, vec2)
        norm_a = np.linalg.norm(vec1)
        norm_b = np.linalg.norm(vec2)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot_product / (norm_a * norm_b)
    
    
    # ========================================================================
    # DIMENSION 4: DIVERSITY SCORE
    # ========================================================================
    
    def _score_diversity(self, result: Dict) -> float:
        """
        Score based on source diversity.
        
        Penalizes multiple results from the same domain to ensure variety.
        
        Logic:
        - First result from domain: 1.0 (full score)
        - Second result from domain: 0.7
        - Third result: 0.5
        - Fourth+ result: 0.3
        
        Returns:
            Score between 0.0 and 1.0
        """
        domain = result.get('domain', '')
        
        if not domain:
            return 1.0  # No penalty if no domain
        
        # Track how many times we've seen this domain
        count = self.seen_domains.get(domain, 0)
        self.seen_domains[domain] = count + 1
        
        # Apply diversity penalty
        if count == 0:
            return 1.0  # First result from this domain
        elif count == 1:
            return 0.7  # Second result
        elif count == 2:
            return 0.5  # Third result
        else:
            return 0.3  # Fourth+ result
    
    
    # ========================================================================
    # DIMENSION 5: GEO-RELEVANCE SCORE
    # ========================================================================
    
    def _score_geo_relevance(self, result: Dict, 
                            query_location: Optional[str] = None) -> float:
        """
        Score based on geographic relevance.
        
        Checks if result URL or content mentions the query location.
        
        Args:
            result: Search result
            query_location: Expected location (e.g., "India", "California")
            
        Returns:
            Score between 0.0 and 1.0
            
        Examples:
            Query: "restaurants in Mumbai"
            → query_location = "Mumbai"
            → Results mentioning Mumbai get higher scores
        """
        if not query_location:
            return 0.5  # Neutral if no location constraint
        
        location_lower = query_location.lower()
        
        # Check URL
        url = result.get('url', '').lower()
        if location_lower in url:
            return 1.0  # Perfect match in URL
        
        # Check title
        title = result.get('title', '').lower()
        if location_lower in title:
            return 0.9  # Very good match in title
        
        # Check description
        description = result.get('description', '').lower()
        if location_lower in description:
            return 0.7  # Good match in description
        
        # No location match
        return 0.5  # Neutral
    
    
    # ========================================================================
    # UTILITY METHODS
    # ========================================================================
    
    def reset_diversity_tracking(self):
        """
        Reset diversity tracking.
        
        Call this between different query batches to start fresh.
        """
        self.seen_domains = {}
        logger.debug("🔄 Diversity tracking reset")