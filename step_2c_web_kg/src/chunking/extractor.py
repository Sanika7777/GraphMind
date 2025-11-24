"""
Content extraction from HTML (boilerplate removal)
"""

import trafilatura
from readability import Document as ReadabilityDocument
from bs4 import BeautifulSoup
from typing import Optional, Tuple
import logging

from ..models.content import DownloadedContent, ExtractedContent

logger = logging.getLogger(__name__)


class ContentExtractor:
    """
    Extracts clean text from HTML.
    Uses multiple strategies with fallbacks.
    """
    
    def __init__(self):
        """Initialize content extractor"""
        self.extraction_stats = {
            'trafilatura': 0,
            'readability': 0,
            'beautifulsoup': 0,
            'failed': 0
        }
    
    def extract(self, downloaded: DownloadedContent) -> Optional[ExtractedContent]:
        """
        Extract clean content from downloaded HTML.
        
        Args:
            downloaded: Downloaded content with raw HTML
        
        Returns:
            ExtractedContent or None if extraction fails
        """
        if downloaded.status.value != 'success':
            logger.debug(f"Skipping extraction for failed download: {downloaded.url}")
            return None
        
        if not downloaded.html:
            logger.warning(f"Empty content for {downloaded.url}")
            return None
        
        # Try extraction strategies in order
        strategies = [
            ('trafilatura', self._extract_with_trafilatura),
            ('readability', self._extract_with_readability),
            ('beautifulsoup', self._extract_with_beautifulsoup)
        ]
        
        for method_name, method in strategies:
            try:
                extracted = method(downloaded)
                if extracted and len(extracted.text) >= 200:  # Minimum viable length
                    self.extraction_stats[method_name] += 1
                    logger.debug(f"Extracted {len(extracted.text)} chars using {method_name}")
                    return extracted
            except Exception as e:
                logger.debug(f"{method_name} extraction failed: {e}")
        
        # All strategies failed
        self.extraction_stats['failed'] += 1
        logger.warning(f"All extraction methods failed for {downloaded.url}")
        return None
    
    def _extract_with_trafilatura(self, downloaded: DownloadedContent) -> Optional[ExtractedContent]:
        """Extract using trafilatura (best for articles)"""
        result = trafilatura.extract(
            downloaded.html,
            include_comments=False,
            include_tables=False,
            no_fallback=False,
            url=downloaded.url,
            output_format='json',
            with_metadata=True
        )
        
        if not result:
            return None
        
        import json
        data = json.loads(result)
        
        text = data.get('text', '')
        if len(text) < 200:
            return None
        
        # Extract metadata
        title = data.get('title', '') or self._extract_title_fallback(downloaded.html)
        author = data.get('author')
        date_str = data.get('date')
        
        # Parse date