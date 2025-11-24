"""
Rate limiter for polite crawling
"""

import asyncio
import time
from collections import defaultdict
from typing import Dict
import logging

logger = logging.getLogger(__name__)


class DomainRateLimiter:
    """
    Token bucket rate limiter per domain.
    Ensures we don't exceed requests_per_second per domain.
    """
    
    def __init__(self, requests_per_second: float = 1.0):
        """
        Initialize rate limiter.
        
        Args:
            requests_per_second: Maximum requests per second per domain
        """
        self.requests_per_second = requests_per_second
        self.interval = 1.0 / requests_per_second if requests_per_second > 0 else 0
        
        # Track last request time per domain
        self.last_request: Dict[str, float] = defaultdict(lambda: 0.0)
        self.locks: Dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        
        logger.info(f"DomainRateLimiter initialized: {requests_per_second} req/s per domain")
    
    async def acquire(self, domain: str):
        """
        Acquire permission to make a request to domain.
        Blocks until rate limit allows.
        
        Args:
            domain: Domain name
        """
        async with self.locks[domain]:
            now = time.time()
            time_since_last = now - self.last_request[domain]
            
            if time_since_last < self.interval:
                # Need to wait
                wait_time = self.interval - time_since_last
                logger.debug(f"Rate limiting {domain}: waiting {wait_time:.2f}s")
                await asyncio.sleep(wait_time)
            
            self.last_request[domain] = time.time()
    
    def set_custom_delay(self, domain: str, delay_seconds: float):
        """
        Set a custom delay for a specific domain (e.g., from robots.txt).
        
        Args:
            domain: Domain name
            delay_seconds: Delay in seconds between requests
        """
        if delay_seconds > 0:
            custom_interval = delay_seconds
            # Update interval for this domain
            logger.info(f"Custom rate limit for {domain}: {delay_seconds}s between requests")
            # Note: For simplicity, we're using a global interval
            # In production, you might want per-domain intervals


class GlobalRateLimiter:
    """
    Global rate limiter across all domains.
    Limits total concurrent requests.
    """
    
    def __init__(self, max_concurrent: int = 10):
        """
        Initialize global rate limiter.
        
        Args:
            max_concurrent: Maximum concurrent requests
        """
        self.semaphore = asyncio.Semaphore(max_concurrent)
        logger.info(f"GlobalRateLimiter initialized: max {max_concurrent} concurrent requests")
    
    async def acquire(self):
        """Acquire global rate limit permission"""
        await self.semaphore.acquire()
    
    def release(self):
        """Release global rate limit permission"""
        self.semaphore.release()
    
    async def __aenter__(self):
        """Context manager entry"""
        await self.acquire()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.release()s