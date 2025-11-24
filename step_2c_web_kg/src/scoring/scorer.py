"""
Main multi-factor scorer orchestrator
"""

from typing import List, Dict
import logging

from ..models.search import RawSearchResult, ScoredSearchResult
from ..models.inputs import Step2CInput
from .authority import AuthorityScorer
from .recency import RecencyScorer
from .semantic import SemanticScorer
from .geo import GeoProximityScorer
from .diversity import DiversityScorer
import tldextract

logger = logging.getLogger(__name__)


class MultiFactorScorer:
    """
    Orchestrates multi-factor scoring of search results.
    Combines: authority, recency, semantic, geo-proximity, and diversity.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize multi-factor scorer.
        
        Args:
            config: Configuration dict with weights and component configs
        """
        self.config = config
        
        # Scoring weights (must sum to 1.0)
        self.weights = config.get('weights', {
            'authority': 0.25,
            'recency': 0.20,
            'semantic': 0.25,
            'geo_proximity': 0.15,
            'diversity': 0.15
        })
        
        # Validate weights sum to 1.0
        weight_sum = sum(self.weights.values())
        if abs(weight_sum - 1.0) > 0.01:
            logger.warning(f"Weights sum to {weight_sum}, normalizing to 1.0")
            # Normalize
            for key in self.weights:
                self.weights[key] /= weight_sum
        
        # Initialize component scorers
        self.authority_scorer = AuthorityScorer(config.get('authority', {}))
        self.recency_scorer = RecencyScorer(config.get('recency', {}))
        self.semantic_scorer = SemanticScorer(config.get('semantic', {}))
        self.geo_scorer = GeoProximityScorer(config.get('geo_proximity', {}))
        self.diversity_scorer = DiversityScorer(config.get('diversity', {}))
        
        logger.info("MultiFactorScorer initialized")
        logger.info(f"Weights: {self.weights}")
    
    def score_results(
        self,
        raw_results: List[RawSearchResult],
        step2c_input: Step2CInput
    ) -> List[ScoredSearchResult]:
        """
        Score all search results.
        
        Args:
            raw_results: List of raw search results
            step2c_input: Input from previous steps (for query text, user location, etc.)
        
        Returns:
            List of ScoredSearchResult with all scoring details
        """
        logger.info(f"Scoring {len(raw_results)} search results")
        
        # Reset diversity scorer for this batch
        self.diversity_scorer.reset()
        
        scored_results = []
        
        for raw_result in raw_results:
            scored = self._score_single_result(raw_result, step2c_input)
            scored_results.append(scored)
        
        logger.info(f"Scored {len(scored_results)} results")
        
        # Log statistics
        avg_score = sum(r.final_score for r in scored_results) / len(scored_results) if scored_results else 0
        logger.info(f"Average score: {avg_score:.3f}")
        
        return scored_results
    
    def _score_single_result(
        self,
        raw_result: RawSearchResult,
        step2c_input: Step2CInput
    ) -> ScoredSearchResult:
        """
        Score a single search result.
        
        Args:
            raw_result: Raw search result
            step2c_input: Input from previous steps
        
        Returns:
            ScoredSearchResult with all scores
        """
        # Extract domain information
        extracted = tldextract.extract(raw_result.url)
        domain = f"{extracted.domain}.{extracted.suffix}"
        tld = extracted.suffix
        
        # Get query text (from the query that produced this result)
        query_text = self._get_query_text(raw_result.query_id, step2c_input)
        
        # 1. Authority Score
        authority_score, authority_breakdown = self.authority_scorer.score(raw_result.url)
        
        # 2. Recency Score
        recency_score, recency_breakdown = self.recency_scorer.score(
            publish_date=raw_result.publish_date,
            url=raw_result.url,
            retrieved_at=raw_result.retrieved_at
        )
        
        # 3. Semantic Score
        semantic_score, semantic_breakdown = self.semantic_scorer.score(
            query_text=query_text,
            title=raw_result.title,
            snippet=raw_result.snippet
        )
        
        # 4. Geo-Proximity Score
        user_geo = step2c_input.session_metadata.geo
        geo_score, geo_breakdown = self.geo_scorer.score(
            user_lat=user_geo.latitude,
            user_lon=user_geo.longitude,
            result_location=None  # Could extract from metadata
        )
        
        # 5. Diversity Score
        diversity_score, diversity_breakdown = self.diversity_scorer.score(domain)
        
        # Compute weighted final score
        final_score = (
            self.weights['authority'] * authority_score +
            self.weights['recency'] * recency_score +
            self.weights['semantic'] * semantic_score +
            self.weights['geo_proximity'] * geo_score +
            self.weights['diversity'] * diversity_score
        )
        
        # Build score breakdown
        score_breakdown = {
            'weights': self.weights,
            'authority': authority_breakdown,
            'recency': recency_breakdown,
            'semantic': semantic_breakdown,
            'geo_proximity': geo_breakdown,
            'diversity': diversity_breakdown
        }
        
        # Create ScoredSearchResult
        scored_result = ScoredSearchResult(
            raw_result=raw_result,
            authority_score=authority_score,
            recency_score=recency_score,
            semantic_score=semantic_score,
            geo_score=geo_score,
            diversity_score=diversity_score,
            final_score=final_score,
            score_breakdown=score_breakdown,
            domain=domain,
            tld=tld
        )
        return scored_result

def _get_query_text(self, query_id: str, step2c_input: Step2CInput) -> str:
    """
    Get query text by query ID.
    
    Args:
        query_id: Query identifier
        step2c_input: Input from previous steps
    
    Returns:
        Query text string
    """
    for query in step2c_input.search_queries.search_queries:
        if query.query_id == query_id:
            return query.query_text
    
    # Fallback to original query
    return step2c_input.search_queries.original_query