"""
Diversity scoring component to penalize over-representation
"""

from typing import Dict, Set, Tuple
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class DiversityScorer:
    """
    Scores results to promote diversity across domains.
    Penalizes results from over-represented domains.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize diversity scorer.
        
        Args:
            config: Configuration dict with max_results_per_domain and penalty_factor
        """
        self.max_results_per_domain = config.get('max_results_per_domain', 3)
        self.penalty_factor = config.get('penalty_factor', 0.5)
        
        # Track domain counts
        self.domain_counts: Dict[str, int] = defaultdict(int)
        
        logger.info(
            f"DiversityScorer initialized: max {self.max_results_per_domain} per domain"
        )
    
    def score(self, domain: str) -> Tuple[float, Dict]:
        """
        Compute diversity score for a result from given domain.
        
        The more results we've already seen from this domain,
        the lower the diversity score.
        
        Args:
            domain: Domain of the result (e.g., "example.com")
        
        Returns:
            Tuple of (score, breakdown_dict)
            - score: Diversity score [0, 1]
            - breakdown: Dict with scoring details
        """
        current_count = self.domain_counts[domain]
        
        breakdown = {
            'domain': domain,
            'current_count': current_count,
            'max_allowed': self.max_results_per_domain,
            'penalty_applied': False
        }
        
        if current_count >= self.max_results_per_domain:
            # Apply penalty for over-represented domains
            penalty_multiplier = self.penalty_factor ** (current_count - self.max_results_per_domain + 1)
            score = penalty_multiplier
            breakdown['penalty_applied'] = True
            breakdown['penalty_multiplier'] = penalty_multiplier
        else:
            # No penalty yet
            score = 1.0
        
        # Increment count for next time
        self.domain_counts[domain] += 1
        
        return score, breakdown
    
    def reset(self):
        """Reset domain counts (for new round)"""
        self.domain_counts.clear()
    
    def get_domain_counts(self) -> Dict[str, int]:
        """Get current domain count statistics"""
        return dict(self.domain_counts)