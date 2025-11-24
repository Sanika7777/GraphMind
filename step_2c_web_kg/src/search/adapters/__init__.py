"""
Search adapters for different search engines
"""

from .base import SearchAdapter
from .google import GoogleSearchAdapter
from .bing import BingSearchAdapter

__all__ = [
    'SearchAdapter',
    'GoogleSearchAdapter',
    'BingSearchAdapter'
]