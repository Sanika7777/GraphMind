"""
Robots.txt parser and checker
"""

import asyncio
from urllib.robotparser import RobotFileParser
from urllib.parse import urlparse
from typing import Dict, Optional
import logging
import aiohttp

logger = logging.getLogger(__name__)


class RobotsChecker:
    """
    Handles robots.txt checking and caching.
    Thread-safe for async operations.
    """
    
    def __init__(self, user_agent: str):
        """
        Initialize robots.txt checker.
        
        Args:
            user_agent: User agent string to check against
        """
        self.user_agent = user_agent
        self.cache: Dict[str, RobotFileParser] = {}
        self.lock = asyncio.Lock()
        
        logger.info(f"RobotsChecker initialized for user-agent: {user_agent}")
    
    async def is_allowed(self, url: str) -> tuple[bool, Optional[str]]:
        """
        Check if URL is allowed by robots.txt.
        
        Args:
            url: URL to check
        
        Returns:
            Tuple of (is_allowed, robots_txt_url)
            - is_allowed: True if crawling is allowed
            - robots_txt_url: URL of the robots.txt file
        """
        parsed = urlparse(url)
        domain = parsed.netloc
        robots_url = f"{parsed.scheme}://{domain}/robots.txt"
        
        # Check cache
        async with self.lock:
            if domain not in self.cache:
                await self._fetch_robots(domain, robots_url)
        
        # Get parser from cache
        parser = self.cache.get(domain)
        
        if parser is None:
            # No robots.txt or fetch failed - allow by default
            logger.debug(f"No robots.txt for {domain}, allowing by default")
            return True, robots_url
        
        # Check if URL is allowed
        allowed = parser.can_fetch(self.user_agent, url)
        
        if not allowed:
            logger.info(f"Blocked by robots.txt: {url}")
        
        return allowed, robots_url
    
    async def _fetch_robots(self, domain: str, robots_url: str):
        """
        Fetch and parse robots.txt for a domain.
        
        Args:
            domain: Domain name
            robots_url: Full URL to robots.txt
        """
        parser = RobotFileParser()
        parser.set_url(robots_url)
        
        try:
            # Fetch robots.txt content
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    robots_url,
                    timeout=aiohttp.ClientTimeout(total=5),
                    allow_redirects=True
                ) as response:
                    
                    if response.status == 200:
                        content = await response.text()
                        
                        # Parse content
                        # RobotFileParser.parse() expects a list of lines
                        lines = content.splitlines()
                        parser.parse(lines)
                        
                        self.cache[domain] = parser
                        logger.debug(f"Loaded robots.txt for {domain}")
                    else:
                        # No robots.txt (404) or error - allow by default
                        logger.debug(f"No robots.txt for {domain} (status {response.status})")
                        self.cache[domain] = None
        
        except asyncio.TimeoutError:
            logger.warning(f"Timeout fetching robots.txt for {domain}")
            self.cache[domain] = None
        except Exception as e:
            logger.warning(f"Failed to fetch robots.txt for {domain}: {e}")
            self.cache[domain] = None
    
    def get_crawl_delay(self, domain: str) -> Optional[float]:
        """
        Get crawl delay for a domain from robots.txt.
        
        Args:
            domain: Domain name
        
        Returns:
            Crawl delay in seconds or None
        """
        parser = self.cache.get(domain)
        if parser:
            return parser.crawl_delay(self.user_agent)
        return None