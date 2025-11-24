"""
Base search adapter interface.
All search engine adapters must implement this interface.
"""

from abc import ABC, abstractmethod
from typing import List
import logging

from ...models.search import RawSearchResult

logger = logging.getLogger(__name__)


class SearchAdapter(ABC):
    """
    Base class for search engine adapters.
    Each search API (Google, Bing, Brave, etc.) should implement this interface.
    """
    
    def __init__(self, api_key: str, **kwargs):
        """
        Initialize search adapter.
        
        Args:
            api_key: API key for the search service
            **kwargs: Additional configuration
        """
        self.api_key = api_key
        self.config = kwargs
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
    
    @abstractmethod
    async def search(
        self,
        query: str,
        query_id: str,
        max_results: int = 15,
        **kwargs
    ) -> List[RawSearchResult]:
        """
        Execute a search query.
        
        Args:
            query: Search query text
            query_id: Unique identifier for this query
            max_results: Maximum number of results to return
            **kwargs: Additional search parameters (filters, location, etc.)
        
        Returns:
            List of RawSearchResult objects
        """
        pass
    
    @abstractmethod
    def get_source_name(self) -> str:
        """Get the name of this search source (e.g., 'google', 'bing')"""
        pass
    
    def validate_config(self) -> bool:
        """
        Validate adapter configuration.
        
        Returns:
            True if configuration is valid
        """
        if not self.api_key:
            self.logger.error("API key is required")
            return False
        return True