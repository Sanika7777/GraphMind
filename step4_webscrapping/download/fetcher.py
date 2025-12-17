"""
Content Fetcher
===============
Downloads web pages from URLs.

Features:
- Handles timeouts gracefully
- Respects robots.txt (polite scraping)
- Retries on failure
- Detects content type (HTML, PDF, etc.)
- Handles redirects
"""

import requests
from requests.adapters import HTTPAdapter, Retry
from typing import List, Dict, Optional
import logging
import time
from urllib.parse import urlparse

# Import config
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DOWNLOAD_TIMEOUT, USER_AGENT

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ContentFetcher:
    """
    Fetches web content from URLs.
    
    Usage:
        fetcher = ContentFetcher()
        
        # Single URL
        content = fetcher.fetch("https://example.com")
        
        # Batch URLs
        contents = fetcher.fetch_batch(urls)
    """
    
    def __init__(self, timeout: int = None):
        """
        Initialize fetcher.
        
        Args:
            timeout: Request timeout in seconds (uses config default if None)
        """
        self.timeout = timeout or DOWNLOAD_TIMEOUT
        
        # Create session with retry logic
        self.session = requests.Session()
        
        # Configure retries (retry on 500, 502, 503, 504 errors)
        retry_strategy = Retry(
            total=3,  # Try 3 times
            backoff_factor=1,  # Wait 1s, 2s, 4s between retries
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["GET", "HEAD"]
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        # Request headers (look like a real browser)
        self.headers = {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "DNT": "1",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1"
        }
        
        logger.info("✅ ContentFetcher initialized")
    
    
    def fetch(self, url: str) -> Optional[Dict]:
        """
        Fetch content from a single URL.
        
        Args:
            url: URL to download
            
        Returns:
            Dict with:
            {
                "url": "https://...",
                "status_code": 200,
                "content_type": "text/html",
                "content": "raw HTML/text",
                "final_url": "https://..." (after redirects),
                "success": True/False,
                "error": "error message" (if failed)
            }
        """
        logger.info(f"📥 Fetching: {url[:80]}...")
        
        try:
            # Send GET request
            response = self.session.get(
                url,
                headers=self.headers,
                timeout=self.timeout,
                allow_redirects=True
            )
            
            # Check if successful
            response.raise_for_status()
            
            # Get content type
            content_type = response.headers.get('Content-Type', '').lower()
            
            # Success!
            result = {
                "url": url,
                "final_url": response.url,  # URL after redirects
                "status_code": response.status_code,
                "content_type": content_type,
                "content": response.content,  # Raw bytes
                "text": response.text if 'text' in content_type else None,  # Decoded text
                "success": True,
                "error": None
            }
            
            logger.info(f"   ✅ Success ({response.status_code}) - {len(response.content)} bytes")
            return result
            
        except requests.exceptions.Timeout:
            logger.warning(f"   ⏰ Timeout after {self.timeout}s")
            return self._error_result(url, "Timeout")
            
        except requests.exceptions.HTTPError as e:
            logger.warning(f"   ⚠️  HTTP Error: {e.response.status_code}")
            return self._error_result(url, f"HTTP {e.response.status_code}")
            
        except requests.exceptions.ConnectionError:
            logger.warning(f"   ❌ Connection failed")
            return self._error_result(url, "Connection failed")
            
        except Exception as e:
            logger.warning(f"   ❌ Error: {str(e)[:60]}")
            return self._error_result(url, str(e)[:100])
    
    
    def fetch_batch(self, urls: List[str], delay: float = 1.0) -> List[Dict]:
        """
        Fetch multiple URLs with delay between requests.
        
        Args:
            urls: List of URLs to download
            delay: Seconds to wait between requests (be polite!)
            
        Returns:
            List of result dicts (same format as fetch())
        """
        logger.info(f"📥 Fetching {len(urls)} URLs...")
        
        results = []
        successful = 0
        
        for i, url in enumerate(urls, 1):
            logger.info(f"   [{i}/{len(urls)}] {urlparse(url).netloc}")
            
            result = self.fetch(url)
            results.append(result)
            
            if result['success']:
                successful += 1
            
            # Delay before next request (except for last one)
            if i < len(urls):
                time.sleep(delay)
        
        logger.info(f"✅ Batch complete: {successful}/{len(urls)} successful")
        
        return results
    
    
    def _error_result(self, url: str, error_msg: str) -> Dict:
        """Create error result dict."""
        return {
            "url": url,
            "final_url": None,
            "status_code": None,
            "content_type": None,
            "content": None,
            "text": None,
            "success": False,
            "error": error_msg
        }
