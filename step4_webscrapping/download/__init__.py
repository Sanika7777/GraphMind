"""
Download module - fetches and parses web content.
"""

from .fetcher import ContentFetcher
from .parser import ContentParser

__all__ = ['ContentFetcher', 'ContentParser']
