"""
Example usage of PoliteDownloader
"""

import asyncio
import yaml
from pathlib import Path

from src.models.search import ScoredSearchResult
from src.download import PoliteDownloader


async def example_download():
    """Example: Download content from scored results"""
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    download_config = config['step_2c']['download']
    
    # Initialize downloader
    downloader = PoliteDownloader(download_config)
    
    # Example: Download from scored results
    # (In practice, this comes from the scorer)
    scored_results = [...]  # Your scored results here
    
    # Download batch
    print(f"Downloading {len(scored_results)} URLs...")
    downloaded = await downloader.download_batch(scored_results)
    
    # Process results
    for content in downloaded:
        if content.status == DownloadStatus.SUCCESS:
            print(f"✓ Downloaded: {content.url}")
            print(f"  Size: {content.content_length} bytes")
            print(f"  Time: {content.download_time_ms}ms")
        elif content.status == DownloadStatus.ROBOTS_BLOCKED:
            print(f"✗ Robots blocked: {content.url}")
        else:
            print(f"✗ Failed: {content.url}")
            print(f"  Error: {content.error_message}")


if __name__ == "__main__":
    asyncio.run(example_download())