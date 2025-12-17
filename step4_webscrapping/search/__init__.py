"""
Search module - handles all search engines.
"""

from .duckduckgo_client import DuckDuckGoClient
from .scorer import ResultScorer

#   from search.brave_client import BraveSearchClient
#   from search.searxng_client import SearXNGClient

__all__ = ['DuckDuckGoClient', 'ResultScorer']
