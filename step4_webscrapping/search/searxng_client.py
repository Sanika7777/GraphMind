"""
SearXNG Search Client (Bot-Friendly Version)
=============================================
Updated to work with stricter public instances.
Uses realistic browser headers to avoid 403 errors.
"""

import requests
import time
from typing import List, Dict, Optional
import logging
import random

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SearXNGClient:
    """Client for SearXNG metasearch with anti-bot protection handling."""
    
    def __init__(self, instances: Optional[List[str]] = None, timeout: int = 15):
        """
        Initialize SearXNG client.
        
        Args:
            instances: List of SearXNG instance URLs
            timeout: Request timeout (increased to 15 seconds)
        """
        # Updated default instances (more bot-friendly)
        self.instances = instances or [
            "https://paulgo.io",
            "https://searx.work",
            "https://search.sapti.me",
            "https://searx.fmac.xyz",
            "https://search.ononoki.org",
        ]
        
        self.timeout = timeout
        self.current_instance_index = 0
        self.last_request_time = 0
        self.min_request_interval = 1.0  # Increased to 1 second (more polite)
        
        # Session for connection pooling (more efficient)
        self.session = requests.Session()
        
        logger.info(f"✅ SearXNG client initialized with {len(self.instances)} instances")
    
    def search(self, query: str, count: int = 10, 
               categories: str = "general", language: str = "en") -> List[Dict]:
        """Execute search with automatic fallback."""
        logger.info(f"🔍 Searching SearXNG: '{query}' (count={count})")
        
        self._rate_limit()
        
        # Try each instance
        for attempt in range(len(self.instances)):
            instance_url = self._get_current_instance()
            
            try:
                results = self._query_instance(
                    instance_url, query, count, categories, language
                )
                
                if results:
                    logger.info(f"✅ Found {len(results)} results from {instance_url}")
                    return results
                else:
                    logger.warning(f"⚠️  No results from {instance_url}")
                    self._rotate_instance()
                    time.sleep(1)  # Wait before trying next instance
                    
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 403:
                    logger.warning(f"⚠️  {instance_url} returned 403 (Forbidden) - trying next")
                elif e.response.status_code == 429:
                    logger.warning(f"⚠️  {instance_url} rate limited (429) - trying next")
                else:
                    logger.warning(f"⚠️  {instance_url} HTTP error: {e.response.status_code}")
                self._rotate_instance()
                time.sleep(2)  # Wait longer after errors
                
            except requests.exceptions.Timeout:
                logger.warning(f"⚠️  {instance_url} timeout - trying next")
                self._rotate_instance()
                
            except Exception as e:
                logger.warning(f"⚠️  {instance_url} failed: {str(e)[:60]}")
                self._rotate_instance()
        
        logger.error("❌ All SearXNG instances failed")
        return []
    
    def _query_instance(self, instance_url: str, query: str, 
                       count: int, categories: str, language: str) -> List[Dict]:
        """
        Query instance with realistic browser headers.
        
        KEY CHANGES:
        - Uses realistic User-Agent (looks like Chrome browser)
        - Adds Accept headers (what browsers send)
        - Uses session for connection reuse
        - Longer timeout
        """
        search_url = f"{instance_url}/search"
        
        params = {
            "q": query,
            "format": "json",
            "categories": categories,
            "language": language,
            "pageno": 1,
        }
        
        # Realistic browser headers (avoids 403 Forbidden)
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/json, text/javascript, */*; q=0.01",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "DNT": "1",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Cache-Control": "max-age=0",
        }
        
        # Use session for better connection handling
        response = self.session.get(
            search_url,
            params=params,
            headers=headers,
            timeout=self.timeout,
            allow_redirects=True
        )
        
        response.raise_for_status()
        
        data = response.json()
        results = self._parse_results(data, count)
        
        return results
    
    def _parse_results(self, data: Dict, max_results: int) -> List[Dict]:
        """Parse SearXNG response."""
        results = []
        raw_results = data.get("results", [])
        
        for item in raw_results[:max_results]:
            from urllib.parse import urlparse
            domain = urlparse(item.get("url", "")).netloc
            published_date = self._parse_date(item.get("publishedDate"))
            
            result = {
                "url": item.get("url", ""),
                "title": item.get("title", ""),
                "description": item.get("content", ""),
                "published_date": published_date,
                "domain": domain,
                "engine": item.get("engine", "unknown"),
                "raw_data": item
            }
            results.append(result)
        
        return results
    
    def _parse_date(self, date_obj) -> Optional[str]:
        """Parse date to YYYY-MM-DD."""
        if not date_obj:
            return None
        
        try:
            from datetime import datetime
            
            if isinstance(date_obj, str):
                dt = datetime.fromisoformat(date_obj.replace("Z", "+00:00"))
            elif hasattr(date_obj, "strftime"):
                dt = date_obj
            else:
                return None
            
            return dt.strftime("%Y-%m-%d")
        except:
            return None
    
    def _get_current_instance(self) -> str:
        """Get current instance URL."""
        return self.instances[self.current_instance_index]
    
    def _rotate_instance(self):
        """Switch to next instance."""
        self.current_instance_index = (self.current_instance_index + 1) % len(self.instances)
        logger.info(f"🔄 Rotating to: {self._get_current_instance()}")
    
    def _rate_limit(self):
        """Rate limiting - increased to 1 second between requests."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_request_interval:
            sleep_time = self.min_request_interval - time_since_last
            # Add small random delay to avoid patterns
            sleep_time += random.uniform(0, 0.5)
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    def batch_search(self, queries: List[str], count: int = 10) -> Dict[str, List[Dict]]:
        """Execute batch search with delays."""
        logger.info(f"🔄 Batch search: {len(queries)} queries")
        
        results = {}
        for i, query in enumerate(queries, 1):
            logger.info(f"   [{i}/{len(queries)}] {query}")
            results[query] = self.search(query, count=count)
            
            # Extra delay between queries in batch
            if i < len(queries):
                time.sleep(1)
        
        total = sum(len(r) for r in results.values())
        logger.info(f"✅ Batch complete: {total} total results")
        return results
    
    def health_check(self) -> Dict[str, bool]:
        """Check instance health with realistic headers."""
        logger.info("🏥 Health check...")
        
        health_status = {}
        
        for instance in self.instances:
            try:
                url = f"{instance}/search"
                params = {"q": "test", "format": "json"}
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Accept": "application/json"
                }
                
                response = self.session.get(url, params=params, headers=headers, timeout=10)
                
                if response.status_code == 200:
                    health_status[instance] = True
                    logger.info(f"   ✅ {instance} - Healthy")
                else:
                    health_status[instance] = False
                    logger.warning(f"   ⚠️  {instance} - HTTP {response.status_code}")
                    
                time.sleep(1)  # Delay between health checks
                    
            except Exception as e:
                health_status[instance] = False
                logger.warning(f"   ❌ {instance} - Failed")
        
        healthy = sum(health_status.values())
        logger.info(f"✅ Health check: {healthy}/{len(self.instances)} healthy")
        return health_status


if __name__ == "__main__":
    print("="*80)
    print("SEARXNG CLIENT TEST (BOT-FRIENDLY VERSION)")
    print("="*80)
    
    client = SearXNGClient()
    
    print("\n" + "="*80)
    print("TEST 1: Health Check")
    print("="*80)
    health = client.health_check()
    
    if any(health.values()):
        print("\n" + "="*80)
        print("TEST 2: Single Search")
        print("="*80)
        results = client.search("Python programming", count=5)
        
        if results:
            print(f"\n✅ Found {len(results)} results:")
            for i, result in enumerate(results[:3], 1):
                print(f"\n  Result {i}:")
                print(f"    Title: {result['title'][:70]}...")
                print(f"    URL: {result['url']}")
                print(f"    Domain: {result['domain']}")
                print(f"    Engine: {result['engine']}")
        else:
            print("   ❌ No results")
        
        print("\n" + "="*80)
        print("TEST 3: Batch Search")
        print("="*80)
        batch_results = client.batch_search(["AI", "quantum"], count=3)
        
        print(f"\n✅ Batch: {len(batch_results)} queries")
        for query, results in batch_results.items():
            print(f"   '{query}': {len(results)} results")
    else:
        print("\n⚠️  All instances down - see alternative solution below")
    
    print("\n" + "="*80)
    print("✅ TEST COMPLETE")
    print("="*80)
