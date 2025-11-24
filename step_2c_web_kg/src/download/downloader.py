"""
Main polite content downloader
"""

import asyncio
import aiohttp
from typing import List, Optional
from urllib.parse import urlparse
from datetime import datetime
import logging
import time

from ..models.search import ScoredSearchResult
from ..models.content import DownloadedContent, DownloadStatus
from .robots import RobotsChecker
from .rate_limiter import DomainRateLimiter, GlobalRateLimiter

logger = logging.getLogger(__name__)


class PoliteDownloader:
    """
    Polite HTTP downloader with robots.txt checking, rate limiting, and retries.
    """
    
    def __init__(self, config: dict):
        """
        Initialize downloader.
        
        Args:
            config: Configuration dict with timeouts, retries, rate limits, etc.
        """
        self.config = config
        
        # Configuration parameters
        self.max_concurrent = config.get('max_concurrent', 10)
        self.timeout_seconds = config.get('timeout_seconds', 30)
        self.max_retries = config.get('max_retries', 3)
        self.requests_per_second = config.get('requests_per_second_per_domain', 1.0)
        self.user_agent = config.get('user_agent', 'GraphMind-WebKG/1.0')
        self.respect_robots = config.get('respect_robots_txt', True)
        
        # Initialize rate limiters
        self.domain_limiter = DomainRateLimiter(self.requests_per_second)
        self.global_limiter = GlobalRateLimiter(self.max_concurrent)
        
        # Initialize robots.txt checker
        self.robots_checker = RobotsChecker(self.user_agent) if self.respect_robots else None
        
        logger.info(
            f"PoliteDownloader initialized: "
            f"max_concurrent={self.max_concurrent}, "
            f"timeout={self.timeout_seconds}s, "
            f"max_retries={self.max_retries}, "
            f"respect_robots={self.respect_robots}"
        )
    
    async def download_batch(
        self,
        scored_results: List[ScoredSearchResult]
    ) -> List[DownloadedContent]:
        """
        Download content for a batch of URLs.
        
        Args:
            scored_results: List of scored search results to download
        
        Returns:
            List of DownloadedContent (including failed downloads)
        """
        logger.info(f"Starting download of {len(scored_results)} URLs")
        
        # Create download tasks
        tasks = [
            self._download_single(result)
            for result in scored_results
        ]
        
        # Execute all downloads concurrently
        downloaded = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter and log results
        results = []
        success_count = 0
        failed_count = 0
        robots_blocked_count = 0
        
        for item in downloaded:
            if isinstance(item, Exception):
                logger.error(f"Download task raised exception: {item}")
                failed_count += 1
            elif isinstance(item, DownloadedContent):
                results.append(item)
                if item.status == DownloadStatus.SUCCESS:
                    success_count += 1
                elif item.status == DownloadStatus.ROBOTS_BLOCKED:
                    robots_blocked_count += 1
                else:
                    failed_count += 1
        
        logger.info(
            f"Download complete: {success_count} success, "
            f"{robots_blocked_count} robots blocked, "
            f"{failed_count} failed"
        )
        
        return results
    
    async def _download_single(
        self,
        scored_result: ScoredSearchResult
    ) -> DownloadedContent:
        """
        Download content for a single URL with retries and politeness.
        
        Args:
            scored_result: Scored search result to download
        
        Returns:
            DownloadedContent object
        """
        url = scored_result.raw_result.url
        result_id = scored_result.raw_result.result_id
        domain = urlparse(url).netloc
        
        # Check robots.txt
        if self.robots_checker:
            allowed, robots_url = await self.robots_checker.is_allowed(url)
            if not allowed:
                return self._create_error_download(
                    result_id=result_id,
                    url=url,
                    status=DownloadStatus.ROBOTS_BLOCKED,
                    error_message="Blocked by robots.txt",
                    robots_allowed=False,
                    robots_txt_url=robots_url
                )
        
        # Apply rate limiting
        await self.domain_limiter.acquire(domain)
        
        # Retry loop with exponential backoff
        last_error = None
        
        for attempt in range(self.max_retries):
            try:
                async with self.global_limiter:
                    downloaded = await self._fetch_content(url, result_id)
                    
                    if downloaded.status == DownloadStatus.SUCCESS:
                        return downloaded
                    
                    # If non-retryable error, return immediately
                    if downloaded.http_status in [400, 401, 403, 404, 410]:
                        return downloaded
                    
                    last_error = downloaded.error_message
            
            except asyncio.TimeoutError:
                last_error = "Request timeout"
                logger.warning(f"Timeout downloading {url} (attempt {attempt + 1}/{self.max_retries})")
            
            except aiohttp.ClientError as e:
                last_error = str(e)
                logger.warning(f"Client error downloading {url} (attempt {attempt + 1}/{self.max_retries}): {e}")
            
            except Exception as e:
                last_error = str(e)
                logger.error(f"Unexpected error downloading {url}: {e}")
                break  # Don't retry on unexpected errors
            
            # Wait before retry (exponential backoff with jitter)
            if attempt < self.max_retries - 1:
                wait_time = (2 ** attempt) + (time.time() % 1)
                await asyncio.sleep(wait_time)
        
        # All retries failed
        return self._create_error_download(
            result_id=result_id,
            url=url,
            status=DownloadStatus.FAILED,
            error_message=f"Failed after {self.max_retries} retries: {last_error}"
        )
    
    async def _fetch_content(
        self,
        url: str,
        result_id: str
    ) -> DownloadedContent:
        """
        Perform the actual HTTP fetch.
        
        Args:
            url: URL to fetch
            result_id: Result identifier
        
        Returns:
            DownloadedContent object
        """
        start_time = time.time()
        
        headers = {
            'User-Agent': self.user_agent,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'DNT': '1'  # Do Not Track
        }
        
        timeout = aiohttp.ClientTimeout(
            total=self.timeout_seconds,
            connect=10,
            sock_read=self.timeout_seconds
        )
        
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(
                url,
                headers=headers,
                allow_redirects=True,
                max_redirects=3
            ) as response:
                
                # Calculate download time
                download_time_ms = int((time.time() - start_time) * 1000)
                
                # Read content
                content = await response.read()
                
                # Get final URL (after redirects)
                final_url = str(response.url)
                
                # Determine status
                if response.status == 200:
                    status = DownloadStatus.SUCCESS
                    error_message = None
                else:
                    status = DownloadStatus.FAILED
                    error_message = f"HTTP {response.status}"
                
                # Get encoding
                encoding = response.charset or 'utf-8'
                
                # Check if content is valid HTML
                content_type = response.content_type or ''
                is_valid_html = 'text/html' in content_type or 'application/xhtml' in content_type
                
                return DownloadedContent(
                    result_id=result_id,
                    url=url,
                    final_url=final_url,
                    html=content,
                    content_type=content_type,
                    encoding=encoding,
                    http_status=response.status,
                    headers=dict(response.headers),
                    status=status,
                    error_message=error_message,
                    download_time_ms=download_time_ms,
                    downloaded_at=datetime.utcnow(),
                    robots_allowed=True,
                    content_length=len(content),
                    is_valid_html=is_valid_html
                )
    
    def _create_error_download(
        self,
        result_id: str,
        url: str,
        status: DownloadStatus,
        error_message: str,
        robots_allowed: bool = True,
        robots_txt_url: Optional[str] = None
    ) -> DownloadedContent:
        """
        Create a DownloadedContent object for a failed download.
        
        Args:
            result_id: Result identifier
            url: URL that failed
            status: Download status
            error_message: Error description
            robots_allowed: Whether robots.txt allowed crawling
            robots_txt_url: URL of robots.txt file
        
        Returns:
            DownloadedContent object representing the failure
        """
        return DownloadedContent(
            result_id=result_id,
            url=url,
            final_url=url,
            html=b'',
            content_type='',
            encoding='utf-8',
            http_status=0,
            headers={},
            status=status,
            error_message=error_message,
            download_time_ms=0,
            downloaded_at=datetime.utcnow(),
            robots_allowed=robots_allowed,
            robots_txt_url=robots_txt_url,
            content_length=0,
            is_valid_html=False
        )