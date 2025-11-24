"""
Bing Web Search API adapter
"""

import aiohttp
from typing import List, Optional
from datetime import datetime
import logging

from .base import SearchAdapter
from ...models.search import RawSearchResult, SearchSource

logger = logging.getLogger(__name__)


class BingSearchAdapter(SearchAdapter):
    """
    Adapter for Bing Web Search API.
    Requires: API key (Ocp-Apim-Subscription-Key)
    """
    
    BASE_URL = "https://api.bing.microsoft.com/v7.0/search"
    
    def __init__(self, api_key: str, **kwargs):
        """
        Initialize Bing Search adapter.
        
        Args:
            api_key: Bing API subscription key
            **kwargs: Additional configuration
        """
        super().__init__(api_key, **kwargs)
    
    async def search(
        self,
        query: str,
        query_id: str,
        max_results: int = 15,
        **kwargs
    ) -> List[RawSearchResult]:
        """
        Execute Bing Web Search.
        
        Args:
            query: Search query text
            query_id: Unique identifier for this query
            max_results: Maximum number of results (max 50 per request)
            **kwargs: Additional parameters (mkt, freshness, etc.)
        
        Returns:
            List of RawSearchResult objects
        """
        results = []
        
        # Bing can return up to 50 results per request
        # For pagination, we use offset
        count_per_request = min(50, max_results)
        num_requests = (max_results + count_per_request - 1) // count_per_request
        
        async with aiohttp.ClientSession() as session:
            for page in range(num_requests):
                offset = page * count_per_request
                
                # Build request parameters
                params = {
                    'q': query,
                    'count': min(count_per_request, max_results - len(results)),
                    'offset': offset,
                    'textDecorations': False,
                    'textFormat': 'Raw'
                }
                
                # Add optional parameters
                if 'market' in kwargs:
                    params['mkt'] = kwargs['market']
                if 'freshness' in kwargs:
                    params['freshness'] = kwargs['freshness']
                if 'safe_search' in kwargs:
                    params['safeSearch'] = kwargs['safe_search']
                
                # Build headers
                headers = {
                    'Ocp-Apim-Subscription-Key': self.api_key
                }
                
                try:
                    async with session.get(
                        self.BASE_URL,
                        params=params,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=10)
                    ) as response:
                        
                        if response.status != 200:
                            self.logger.error(
                                f"Bing API error: {response.status} - {await response.text()}"
                            )
                            break
                        
                        data = await response.json()
                        
                        # Bing returns results in 'webPages' > 'value'
                        web_pages = data.get('webPages', {})
                        items = web_pages.get('value', [])
                        
                        if not items:
                            self.logger.info(f"No more results for query: {query}")
                            break
                        
                        # Parse results
                        for idx, item in enumerate(items):
                            result = self._parse_result(
                                item,
                                query_id,
                                offset + idx + 1,  # Rank starts at 1
                                datetime.utcnow()
                            )
                            if result:
                                results.append(result)
                        
                        # Check if we have enough results
                        if len(results) >= max_results:
                            break
                        
                        # Check if there are more results available
                        total_estimated = web_pages.get('totalEstimatedMatches', 0)
                        if offset + len(items) >= total_estimated:
                            break
                
                except aiohttp.ClientError as e:
                    self.logger.error(f"Bing search request failed: {e}")
                    break
                except Exception as e:
                    self.logger.error(f"Unexpected error during Bing search: {e}")
                    break
        
        self.logger.info(
            f"Bing search completed: {len(results)} results for '{query}'"
        )
        return results
    
    def _parse_result(
        self,
        item: dict,
        query_id: str,
        rank: int,
        retrieved_at: datetime
    ) -> Optional[RawSearchResult]:
        """
        Parse a single Bing search result item.
        
        Args:
            item: Raw result item from Bing API
            query_id: Query identifier
            rank: Position in search results
            retrieved_at: Timestamp of retrieval
        
        Returns:
            RawSearchResult or None if parsing fails
        """
        try:
            result_id = f"{query_id}_bing_{rank}"
            
            # Extract basic fields
            url = item.get('url', '')
            title = item.get('name', '')
            snippet = item.get('snippet', '')
            display_url = item.get('displayUrl', '')
            
            # Extract metadata
            metadata = {}
            
            # Date last crawled (if available)
            if 'dateLastCrawled' in item:
                metadata['date_last_crawled'] = item['dateLastCrawled']
            
            # Language
            if 'language' in item:
                metadata['language'] = item['language']
            
            # Deep links (if available)
            if 'deepLinks' in item:
                metadata['deep_links'] = [
                    {'name': dl.get('name'), 'url': dl.get('url')}
                    for dl in item['deepLinks']
                ]
            
            # Create result object
            return RawSearchResult(
                result_id=result_id,
                query_id=query_id,
                url=url,
                title=title,
                snippet=snippet,
                rank=rank,
                source=SearchSource.BING,
                retrieved_at=retrieved_at,
                display_url=display_url,
                metadata=metadata
            )
        
        except Exception as e:
            self.logger.error(f"Failed to parse Bing result: {e}")
            return None
    
    def get_source_name(self) -> str:
        """Get source name"""
        return "bing"