"""
Configuration Module
====================
Central configuration for the web scraping pipeline.

UPDATED: SearXNG is now the default for BOTH Round 1 and Round 2
Brave API is optional - only needed if you want to use it later
"""

import os
from typing import Dict
from urllib.parse import urlparse

# ============================================================================
# SEARCH ENGINE SELECTION
# ============================================================================

# Choose which search engine to use for each round
# Options: "brave", "searxng", "duckduckgo"

ROUND_1_ENGINE = "duckduckgo" 
ROUND_2_ENGINE = "duckduckgo"  

# ============================================================================
# API CONFIGURATION
# ============================================================================

# Brave Search API (OPTIONAL - only needed if ROUND_1_ENGINE or ROUND_2_ENGINE = "brave")
# Get your API key from: https://brave.com/search/api/
# Leave empty if using SearXNG only
BRAVE_API_KEY = os.getenv("BRAVE_API_KEY", "")  # Empty = not required
BRAVE_API_URL = "https://api.search.brave.com/res/v1/web/search"

# SearXNG Configuration (FREE, no API key needed)
# Multiple instances for fallback reliability
SEARXNG_INSTANCES = [
    "https://paulgo.io",              # Very reliable, allows bots
    "https://searx.work",              # Good uptime
    "https://search.sapti.me",         # Bot-friendly
    "https://searx.fmac.xyz",          # Alternative
    "https://search.ononoki.org",      # Backup
]

# ============================================================================
# SEARCH PARAMETERS
# ============================================================================

# How many results to fetch per query
RESULTS_PER_QUERY = 15  # Top 10-15 as per requirements

# How many top results to actually download after scoring
# WHY LESS: Scoring filters out low-quality sources
TOP_N_TO_DOWNLOAD = 5

# Timeout for search API calls (seconds)
SEARCH_TIMEOUT = 10

# Timeout for content downloading (seconds)
DOWNLOAD_TIMEOUT = 30

# ============================================================================
# SCORING WEIGHTS (Must sum to 1.0)
# ============================================================================
# These determine how important each factor is in result scoring

SCORING_WEIGHTS = {
    "authority": 0.25,      # Domain reputation (is this a trusted site?)
    "recency": 0.20,        # How recent is the content?
    "semantic_match": 0.30, # Does it match our query intent?
    "diversity": 0.15,      # Do we have enough variety of sources?
    "geo_relevance": 0.10   # Is geographic location relevant?
}

# ============================================================================
# COVERAGE THRESHOLDS
# ============================================================================

# Minimum coverage score to skip Round 2 (0.0 to 1.0)
# WHY 0.85: High bar ensures quality, but allows Round 2 trigger
COVERAGE_THRESHOLD = 0.85

# Minimum number of different sources required
MIN_SOURCES_REQUIRED = 3

# Minimum confidence for accepting a triple from extraction
MIN_TRIPLE_CONFIDENCE = 0.70

# ============================================================================
# DOMAIN AUTHORITY SCORES (Trust Ratings)
# ============================================================================
# Higher score = more trustworthy source
# Scale: 0.0 (don't trust) to 1.0 (fully trust)

DOMAIN_AUTHORITY = {
    # Academic & Research Journals (0.95 = extremely trustworthy)
    "arxiv.org": 0.95,
    "nature.com": 0.95,
    "science.org": 0.95,
    "ieee.org": 0.95,
    "acm.org": 0.95,
    "springer.com": 0.95,
    "sciencedirect.com": 0.93,
    
    # Government & Official (0.90 = very trustworthy)
    "gov": 0.90,           # Any .gov domain (usa.gov, nasa.gov, etc.)
    "edu": 0.88,           # Any .edu domain (mit.edu, stanford.edu, etc.)
    "who.int": 0.90,       # World Health Organization
    "un.org": 0.90,        # United Nations
    "europa.eu": 0.90,     # European Union
    
    # Major News & Media (0.85 = highly trustworthy)
    "bbc.com": 0.85,
    "reuters.com": 0.85,
    "apnews.com": 0.85,
    "nytimes.com": 0.85,
    "theguardian.com": 0.85,
    "washingtonpost.com": 0.85,
    "economist.com": 0.85,
    
    # Technology & Industry News (0.80 = trustworthy)
    "techcrunch.com": 0.80,
    "wired.com": 0.80,
    "arstechnica.com": 0.80,
    "theverge.com": 0.80,
    "zdnet.com": 0.80,
    
    # Developer & Technical Resources (0.80 = trustworthy for tech)
    "stackoverflow.com": 0.85,
    "github.com": 0.80,
    "developer.mozilla.org": 0.85,
    
    # Wikipedia & General Reference (0.75 = good but verify)
    "wikipedia.org": 0.75,
    "britannica.com": 0.80,
    
    # Default for unknown domains (0.50 = neutral/cautious)
    "default": 0.50
}

# ============================================================================
# CHUNKING PARAMETERS (For Knowledge Graph Construction)
# ============================================================================

CHUNK_SIZE = 512        # Tokens per chunk (models have limits)
CHUNK_OVERLAP = 50      # Overlap between chunks (preserves context)

# ============================================================================
# USER AGENT (Identifies our bot to websites)
# ============================================================================
# WHY: Polite web scraping practice, some sites block requests without user agent

USER_AGENT = "WebScrapingBot/1.0 (+https://yourproject.com/bot) KnowledgeGraphBuilder"

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_domain_authority(url: str) -> float:
    """
    Get authority score for a domain.
    
    Args:
        url: Full URL like "https://nature.com/article/123"
        
    Returns:
        Authority score between 0.0 and 1.0
        
    How it works:
        1. Extract domain from URL (e.g., "nature.com")
        2. Check if it's in our DOMAIN_AUTHORITY dict
        3. Check if it matches patterns (.gov, .edu)
        4. Return score, or default (0.50) if unknown
        
    Examples:
        get_domain_authority("https://nature.com/article") → 0.95
        get_domain_authority("https://nasa.gov/mission") → 0.90
        get_domain_authority("https://randomsite.com") → 0.50
    """
    domain = urlparse(url).netloc.lower()
    
    # Remove 'www.' prefix if present
    domain = domain.replace("www.", "")
    
    # Check exact match first
    if domain in DOMAIN_AUTHORITY:
        return DOMAIN_AUTHORITY[domain]
    
    # Check if it's a .gov domain (government sites)
    if domain.endswith(".gov"):
        return DOMAIN_AUTHORITY["gov"]
    
    # Check if it's a .edu domain (educational institutions)
    if domain.endswith(".edu"):
        return DOMAIN_AUTHORITY["edu"]
    
    # Add support for Indian educational institutions (.ac.in)
    if domain.endswith(".ac.in"):
        return 0.88  # Same trust as .edu
    
    # Add support for Indian government sites (.gov.in, .nic.in)
    if domain.endswith(".gov.in") or domain.endswith(".nic.in"):
        return 0.90  # Same trust as .gov
    
    # Return default for unknown domains
    return DOMAIN_AUTHORITY["default"]


def validate_config() -> bool:
    """
    Validate that configuration is properly set up.
    
    Returns:
        True if config is valid, False otherwise
        
    Why: Catch configuration errors early before running pipeline
    
    Checks:
        - Scoring weights sum to 1.0
        - Coverage threshold is between 0.0 and 1.0
        - Brave API key is set (if using Brave engine)
    """
    errors = []
    warnings = []
    
    # Check if Brave API key is needed
    if (ROUND_1_ENGINE == "brave" or ROUND_2_ENGINE == "brave"):
        if not BRAVE_API_KEY or BRAVE_API_KEY == "YOUR_BRAVE_API_KEY_HERE":
            errors.append("Brave API key required but not set")
            errors.append("   Get one at: https://brave.com/search/api/")
    else:
        if not BRAVE_API_KEY:
            warnings.append("ℹ️  Brave API key not set (OK - using SearXNG/DuckDuckGo only)")
    
    # Check scoring weights sum to 1.0
    weight_sum = sum(SCORING_WEIGHTS.values())
    if abs(weight_sum - 1.0) > 0.01:  # Allow tiny floating point errors
        errors.append(f"  Scoring weights sum to {weight_sum:.3f}, must equal 1.0")
    
    # Check coverage threshold is valid
    if not 0.0 <= COVERAGE_THRESHOLD <= 1.0:
        errors.append(f"  Coverage threshold {COVERAGE_THRESHOLD} must be between 0.0 and 1.0")
    
    # Check min sources is reasonable
    if MIN_SOURCES_REQUIRED < 1:
        errors.append(f"  MIN_SOURCES_REQUIRED must be at least 1")
    
    # Print results
    if errors:
        print(" Configuration Errors:")
        for error in errors:
            print(f"   {error}")
        return False
    
    if warnings:
        print("  Configuration Warnings:")
        for warning in warnings:
            print(f"   {warning}")
    
    print(" Configuration validated successfully")
    print(f"   Round 1 Engine: {ROUND_1_ENGINE}")
    print(f"   Round 2 Engine: {ROUND_2_ENGINE}")
    return True


def get_search_engine_name(round_num: int) -> str:
    """
    Get the search engine name for a specific round.
    
    Args:
        round_num: 1 or 2
        
    Returns:
        Engine name: "brave" or "searxng"
    """
    if round_num == 1:
        return ROUND_1_ENGINE
    elif round_num == 2:
        return ROUND_2_ENGINE
    else:
        raise ValueError(f"Invalid round number: {round_num}. Must be 1 or 2.")


# ============================================================================
# TESTING CODE (Only runs when executing config.py directly)
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("CONFIGURATION TEST")
    print("="*80)
    
    # Test 1: Validate configuration
    print("\n1. Validating configuration...")
    is_valid = validate_config()
    
    # Test 2: Test domain authority lookup
    print("\n2. Testing domain authority scores...")
    test_urls = [
        "https://nature.com/article/quantum-computing",
        "https://www.nytimes.com/2024/news",
        "https://randomwebsite.com/page",
        "https://whitehouse.gov/press",
        "https://iitb.ac.in/research",
        "https://wikipedia.org/wiki/Python",
        "https://stackoverflow.com/questions/12345"
    ]
    
    print("\nDomain Authority Tests:")
    for url in test_urls:
        score = get_domain_authority(url)
        domain = urlparse(url).netloc
        print(f"  {domain:30s} → {score:.2f}")
    
    # Test 3: Display scoring weights
    print("\n3. Scoring Weights (must sum to 1.0):")
    total = 0.0
    for dimension, weight in SCORING_WEIGHTS.items():
        print(f"  {dimension:20s}: {weight:.2f} ({weight*100:.0f}%)")
        total += weight
    print(f"  {'TOTAL':20s}: {total:.2f}")
    
    # Test 4: Display thresholds
    print("\n4. Coverage Thresholds:")
    print(f"  Coverage threshold: {COVERAGE_THRESHOLD:.2f} ({COVERAGE_THRESHOLD*100:.0f}%)")
    print(f"  Min sources required: {MIN_SOURCES_REQUIRED}")
    print(f"  Min triple confidence: {MIN_TRIPLE_CONFIDENCE:.2f}")
    
    print("\n" + "="*80)
    if is_valid:
        print(" ALL TESTS PASSED - Configuration is ready to use!")
    else:
        print(" TESTS FAILED - Please fix configuration errors above")
    print("="*80)
