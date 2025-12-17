"""
DuckDuckGo Search Client
========================
Handles searching with DuckDuckGo search engine.
"""

from typing import List, Dict
import logging
from ddgs import DDGS

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DuckDuckGoClient:
    """
    DuckDuckGo search client.
    
    Usage:
        client = DuckDuckGoClient()
        results = client.search(["quantum computing", "AI"])
    """
    
    def __init__(self, max_results_per_query: int = 10):
        """Initialize DuckDuckGo client."""
        self.max_results_per_query = max_results_per_query
        self.ddgs = DDGS()
        logger.info("✅ DuckDuckGo client initialized")
    
    
    def search(self, keywords: List[str], max_results_per_keyword: int = None) -> List[Dict]:
        """
        Search DuckDuckGo with multiple keywords.
        
        Args:
            keywords: List of search keywords OR single string
                     Examples: 
                       ["quantum computing", "AI"]
                       "quantum computing"
            max_results_per_keyword: Max results per keyword
            
        Returns:
            List of search results
        """
        if max_results_per_keyword is None:
            max_results_per_keyword = self.max_results_per_query
        
        all_results = []
        
        # Safety: Convert single string to list
        if isinstance(keywords, str):
            keywords = [keywords]
        
        # Safety: Ensure keywords is actually a list
        if not isinstance(keywords, list):
            logger.error(f"❌ Invalid keywords type: {type(keywords)}")
            return []
        
        for keyword in keywords:
            # Safety: If keyword is a list, extract first element
            if isinstance(keyword, list):
                if not keyword:
                    continue
                keyword = keyword[0]
            
            # Skip empty or non-string keywords
            if not keyword or not isinstance(keyword, str):
                continue
            
            keyword = keyword.strip()
            
            if not keyword:
                continue
            
            logger.info(f"🔍 Searching DuckDuckGo: '{keyword}' (count={max_results_per_keyword})")
            
            try:
                # Search with ddgs
                results = self.ddgs.text(
                    keyword,
                    max_results=max_results_per_keyword
                )
                
                # Convert generator to list
                results_list = list(results)
                
                logger.info(f"   ✅ Found {len(results_list)} results for '{keyword}'")
                
                # Format results
                for result in results_list:
                    formatted = {
                        "title": result.get("title", ""),
                        "url": result.get("href", ""),
                        "description": result.get("body", ""),
                        "source": "duckduckgo",
                        "keyword": keyword
                    }
                    all_results.append(formatted)
            
            except Exception as e:
                logger.error(f"❌ DuckDuckGo search failed for '{keyword}': {str(e)}")
                continue
        
        logger.info(f"✅ Total results from all keywords: {len(all_results)}")
        
        return all_results
