"""
Google Custom Search API adapter
"""

import aiohttp
from typing import List, Optional
from datetime import datetime
import logging

from .base import SearchAdapter
from ...models.search import RawSearchResult, SearchSource

logger = logging.getLogger(__name__)


class GoogleSearchAdapter(SearchAdapter):
    """
    Adapter for Google Custom Search API.
    Requires: API key and Custom Search Engine ID (cx)
    """
    
    BASE_URL = "https://www.googleapis.com/customsearch/v1"
    
    def __init__(self, api_key: str, cx: str, **kwargs):
        """
        Initialize Google Search adapter.
        
        Args:
            api_key: Google API key
            cx: Custom Search Engine ID
            **kwargs: Additional configuration
        """
        super().__init__(api_key, **kwargs)
        self.cx = cx
        
        if not self.cx:
            raise ValueError("Google Custom Search requires 'cx' parameter")
    
    async def search(
        self,
        query: str,
        query_id: str,
        max_results: int = 15,
        **kwargs
    ) -> List[RawSearchResult]:
        """
        Execute Google Custom Search.
        
        Args:
            query: Search query text
            query_id: Unique identifier for this query
            max_results: Maximum number of results (max 100)
            **kwargs: Additional parameters (dateRestrict, gl, lr, etc.)
        
        Returns:
            List of RawSearchResult objects
        """
        results = []
        
        # Google API returns max 10 results per request
        # We need to paginate for more results
        num_requests = (max_results + 9) // 10  # Ceiling division
        
        async with aiohttp.ClientSession() as session:
            for page in range(num_requests):
                start_index = page * 10 + 1
                
                # Build request parameters
                params = {
                    'key': self.api_key,
                    'cx': self.cx,
                    'q': query,
                    'start': start_index,
                    'num': min(10, max_results - len(results))
                }
                
                # Add optional parameters
                if 'date_restrict' in kwargs:
                    params['dateRestrict'] = kwargs['date_restrict']
                if 'country' in kwargs:
                    params['gl'] = kwargs['country']
                if 'language' in kwargs:
                    params['lr'] = kwargs['language']
                
                try:
                    async with session.get(
                        self.BASE_URL,
                        params=params,
                        timeout=aiohttp.ClientTimeout(total=10)
                    ) as response:
                        
                        if response.status != 200:
                            self.logger.error(
                                f"Google API error: {response.status} - {await response.text()}"
                            )
                            break
                        
                        data = await response.json()
                        items = data.get('items', [])
                        
                        if not items:
                            self.logger.info(f"No more results for query: {query}")
                            break
                        
                        # Parse results
                        for idx, item in enumerate(items):
                            result = self._parse_result(
                                item,
                                query_id,
                                start_index + idx,
                                datetime.utcnow()
                            )
                            if result:
                                results.append(result)
                        
                        # Check if we have enough results
                        if len(results) >= max_results:
                            break
                        
                        # If we got fewer than 10 results, no more pages exist
                        if len(items) < 10:
                            break
                
                except aiohttp.ClientError as e:
                    self.logger.error(f"Google search request failed: {e}")
                    break
                except Exception as e:
                    self.logger.error(f"Unexpected error during Google search: {e}")
                    break
        
        self.logger.info(
            f"Google search completed: {len(results)} results for '{query}'"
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
        Parse a single Google search result item.
        
        Args:
            item: Raw result item from Google API
            query_id: Query identifier
            rank: Position in search results
            retrieved_at: Timestamp of retrieval
        
        Returns:
            RawSearchResult or None if parsing fails
        """
        try:
            result_id = f"{query_id}_google_{rank}"
            
            # Extract basic fields
            url = item.get('link', '')
            title = item.get('title', '')
            snippet = item.get('snippet', '')
            display_url = item.get('displayLink', '')
            
            # Extract metadata
            metadata = {}
            
            # Try to extract publish date from pagemap
            if 'pagemap' in item:
                pagemap = item['pagemap']
                
                # Check metatags for date
                if 'metatags' in pagemap and pagemap['metatags']:
                    metatags = pagemap['metatags'][0]
                    date_fields = [
                        'article:published_time',
                        'og:updated_time',
                        'datePublished',
                        'publishdate'
                    ]
                    for field in date_fields:
                        if field in metatags:
                            metadata['publish_date_str'] = metatags[field]
                            break
                
                # Extract thumbnail
                if 'cse_thumbnail' in pagemap and pagemap['cse_thumbnail']:
                    metadata['thumbnail'] = pagemap['cse_thumbnail'][0].get('src')
            
            # Create result object
            return RawSearchResult(
                result_id=result_id,
                query_id=query_id,
                url=url,
                title=title,
                snippet=snippet,
                rank=rank,
                source=SearchSource.GOOGLE,
                retrieved_at=retrieved_at,
                display_url=display_url,
                metadata=metadata
            )
        
        except Exception as e:
            self.logger.error(f"Failed to parse Google result: {e}")
            return None
    
    def get_source_name(self) -> str:
        """Get source name"""
        return "google"
    
    def validate_config(self) -> bool:
        """Validate configuration"""
        if not super().validate_config():
            return False
        
        if not self.cx:
            self.logger.error("Google Custom Search requires 'cx' parameter")
            return False
        
        return True