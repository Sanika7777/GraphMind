"""
Search module for Step 2C
"""

from .executor import SearchExecutor
from .adapters import SearchAdapter, GoogleSearchAdapter, BingSearchAdapter

__all__ = [
    'SearchExecutor',
    'SearchAdapter',
    'GoogleSearchAdapter',
    'BingSearchAdapter'
]