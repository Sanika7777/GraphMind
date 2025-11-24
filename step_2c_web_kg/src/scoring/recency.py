"""
Recency scoring component using exponential decay
"""

import math
from datetime import datetime
from typing import Optional, Dict, Tuple
import logging
import re

logger = logging.getLogger(__name__)


class RecencyScorer:
    """
    Scores content based on publish date using exponential decay.
    Implements: score = exp(-age_in_months / half_life_months)
    """
    
    def __init__(self, config: Dict):
        """
        Initialize recency scorer.
        
        Args:
            config: Configuration dict with half_life_months
        """
        self.half_life_months = config.get('half_life_months', 12)
        logger.info(f"RecencyScorer initialized with {self.half_life_months} month half-life")
    
    def score(
        self,
        publish_date: Optional[datetime] = None,
        url: Optional[str] = None,
        retrieved_at: Optional[datetime] = None
    ) -> Tuple[float, Dict]:
        """
        Compute recency score.
        
        Args:
            publish_date: Actual publish date (if known)
            url: URL to extract date from (fallback)
            retrieved_at: When the result was retrieved
        
        Returns:
            Tuple of (score, breakdown_dict)
            - score: Recency score [0, 1]
            - breakdown: Dict with scoring details
        """
        breakdown = {
            'publish_date': None,
            'age_months': None,
            'extraction_method': None,
            'default_used': False
        }
        
        # Try to get publish date
        date = publish_date
        
        if not date and url:
            # Try to extract date from URL
            date = self._extract_date_from_url(url)
            if date:
                breakdown['extraction_method'] = 'url_pattern'
        
        if not date:
            # No date available - use moderate default score
            breakdown['default_used'] = True
            return 0.5, breakdown
        
        # Compute age in months
        now = retrieved_at or datetime.utcnow()
        age_days = (now - date).days
        age_months = age_days / 30.0
        
        # Apply exponential decay
        score = math.exp(-age_months / self.half_life_months)
        
        # Clamp to [0, 1]
        score = max(0.0, min(1.0, score))
        
        breakdown['publish_date'] = date.isoformat()
        breakdown['age_months'] = age_months
        breakdown['extraction_method'] = breakdown.get('extraction_method', 'provided')
        
        return score, breakdown
    
    def _extract_date_from_url(self, url: str) -> Optional[datetime]:
        """
        Try to extract publish date from URL patterns.
        
        Common patterns:
        - /2024/11/23/article-title
        - /article-2024-11-23.html
        - ?date=2024-11-23
        
        Args:
            url: URL to parse
        
        Returns:
            Extracted datetime or None
        """
        # Pattern 1: /YYYY/MM/DD/
        pattern1 = r'/(\d{4})/(\d{1,2})/(\d{1,2})/'
        match = re.search(pattern1, url)
        if match:
            try:
                year, month, day = match.groups()
                return datetime(int(year), int(month), int(day))
            except ValueError:
                pass
        
        # Pattern 2: /YYYY-MM-DD-
        pattern2 = r'/(\d{4})-(\d{1,2})-(\d{1,2})'
        match = re.search(pattern2, url)
        if match:
            try:
                year, month, day = match.groups()
                return datetime(int(year), int(month), int(day))
            except ValueError:
                pass
        
        # Pattern 3: /YYYYMMDD/
        pattern3 = r'/(\d{8})/'
        match = re.search(pattern3, url)
        if match:
            try:
                date_str = match.group(1)
                year = int(date_str[:4])
                month = int(date_str[4:6])
                day = int(date_str[6:8])
                return datetime(year, month, day)
            except ValueError:
                pass
        
        # Pattern 4: Just year in URL
        pattern4 = r'/(\d{4})/'
        match = re.search(pattern4, url)
        if match:
            try:
                year = int(match.group(1))
                # If year is reasonable (2000-2030), use January 1st
                if 2000 <= year <= 2030:
                    return datetime(year, 1, 1)
            except ValueError:
                pass
        
        return None