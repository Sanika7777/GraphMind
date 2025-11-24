"""
Domain authority scoring component
"""

import tldextract
from typing import Dict, Set
import logging

logger = logging.getLogger(__name__)


class AuthorityScorer:
    """
    Scores URLs based on domain authority.
    Uses domain reputation, TLD, and whitelist matching.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize authority scorer.
        
        Args:
            config: Configuration dict with whitelist and default scores
        """
        self.config = config
        
        # Parse whitelist into dict: domain -> score
        self.domain_whitelist = {}
        for entry in config.get('domain_whitelist', []):
            domain = entry['domain']
            score = entry['score']
            self.domain_whitelist[domain] = score
        
        self.default_score = config.get('default_score', 0.5)
        
        logger.info(f"AuthorityScorer initialized with {len(self.domain_whitelist)} whitelisted domains")
    
    def score(self, url: str) -> tuple[float, Dict]:
        """
        Compute authority score for a URL.
        
        Args:
            url: URL to score
        
        Returns:
            Tuple of (score, breakdown_dict)
            - score: Authority score [0, 1]
            - breakdown: Dict with scoring details
        """
        # Extract domain components
        extracted = tldextract.extract(url)
        domain = f"{extracted.domain}.{extracted.suffix}"
        tld = extracted.suffix
        subdomain = extracted.subdomain
        
        breakdown = {
            'domain': domain,
            'tld': tld,
            'subdomain': subdomain,
            'matched_rule': None,
            'base_score': self.default_score
        }
        
        # Check for exact domain match in whitelist
        if domain in self.domain_whitelist:
            score = self.domain_whitelist[domain]
            breakdown['matched_rule'] = f'whitelist:{domain}'
            breakdown['base_score'] = score
            return score, breakdown
        
        # Check for TLD-level rules (e.g., ".edu", ".gov")
        tld_key = f".{tld}"
        if tld_key in self.domain_whitelist:
            score = self.domain_whitelist[tld_key]
            breakdown['matched_rule'] = f'tld:{tld_key}'
            breakdown['base_score'] = score
            return score, breakdown
        
        # Check for subdomain + domain match (e.g., "blog.example.com")
        if subdomain:
            full_domain = f"{subdomain}.{domain}"
            if full_domain in self.domain_whitelist:
                score = self.domain_whitelist[full_domain]
                breakdown['matched_rule'] = f'subdomain:{full_domain}'
                breakdown['base_score'] = score
                return score, breakdown
        
        # Apply TLD-based heuristics for unknown domains
        score = self._heuristic_score(tld, domain)
        breakdown['matched_rule'] = 'heuristic'
        breakdown['base_score'] = score
        
        return score, breakdown
    
    def _heuristic_score(self, tld: str, domain: str) -> float:
        """
        Apply heuristic scoring for unknown domains.
        
        Args:
            tld: Top-level domain (e.g., "com", "org")
            domain: Full domain (e.g., "example.com")
        
        Returns:
            Heuristic authority score [0, 1]
        """
        # High-trust TLDs
        if tld in ['edu', 'gov', 'mil']:
            return 0.85
        
        # Medium-trust TLDs
        if tld in ['org', 'ac', 'int']:
            return 0.7
        
        # Common TLDs - check for known patterns
        if tld in ['com', 'net', 'info']:
            # Penalize very short domains (often spam)
            domain_name = domain.split('.')[0]
            if len(domain_name) < 4:
                return 0.3
            
            # Penalize domains with numbers (often spam)
            if any(char.isdigit() for char in domain_name):
                return 0.4
            
            return self.default_score
        
        # Country-code TLDs - moderate trust
        if len(tld) == 2:  # Country codes are 2 letters
            return 0.55
        
        # Unknown/new TLDs - lower trust
        return 0.4