"""
Data models for search results (Round 1 and Round 2)
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from datetime import datetime
from enum import Enum


class SearchSource(Enum):
    """Search API sources"""
    GOOGLE = "google"
    BING = "bing"
    BRAVE = "brave"
    DUCKDUCKGO = "duckduckgo"


@dataclass
class RawSearchResult:
    """
    Raw search result from a search API.
    This is what we get directly from Google/Bing/etc.
    """
    result_id: str  # Unique ID for this result
    query_id: str  # Which query produced this result
    url: str
    title: str
    snippet: str  # Short description from search engine
    rank: int  # Position in search results (1-based)
    source: SearchSource  # Which search API
    retrieved_at: datetime
    
    # Optional metadata from search API
    display_url: Optional[str] = None
    publish_date: Optional[datetime] = None
    thumbnail: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredSearchResult:
    """
    Search result after multi-factor scoring.
    Contains the raw result plus all scoring details.
    """
    raw_result: RawSearchResult
    
    # Individual scoring components
    authority_score: float  # [0, 1]
    recency_score: float  # [0, 1]
    semantic_score: float  # [0, 1]
    geo_score: float  # [0, 1]
    diversity_score: float  # [0, 1]
    
    # Final composite score
    final_score: float  # [0, 1]
    
    # Scoring breakdown for explainability
    score_breakdown: Dict[str, Any] = field(default_factory=dict)
    
    # Domain information
    domain: str = ""
    tld: str = ""
    
    # Selection flags
    selected_for_download: bool = False
    selection_reason: Optional[str] = None


@dataclass
class SearchRound:
    """
    Results from a single search round (Round 1 or Round 2).
    """
    round_number: int  # 1 or 2
    queries_executed: List[str]  # Query IDs executed in this round
    raw_results: List[RawSearchResult]
    scored_results: List[ScoredSearchResult]
    
    # Round metadata
    total_results: int
    unique_urls: int
    avg_score: float
    
    # Timing
    started_at: datetime
    completed_at: datetime
    duration_seconds: float
    
    # Round-specific info
    is_gap_filling: bool = False  # True for Round 2
    gap_queries: List[str] = field(default_factory=list)  # Queries generated for gaps


@dataclass
class SearchResults:
    """
    Complete search results from all rounds.
    This is the output of the search phase.
    """
    session_id: str
    round_1: SearchRound
    round_2: Optional[SearchRound] = None
    
    # Aggregated results
    all_raw_results: List[RawSearchResult] = field(default_factory=list)
    all_scored_results: List[ScoredSearchResult] = field(default_factory=list)
    selected_for_download: List[ScoredSearchResult] = field(default_factory=list)
    
    # Search metadata
    total_queries_executed: int = 0
    total_results_fetched: int = 0
    total_unique_urls: int = 0
    total_selected: int = 0
    
    def get_result_by_url(self, url: str) -> Optional[ScoredSearchResult]:
        """Get scored result by URL"""
        for result in self.all_scored_results:
            if result.raw_result.url == url:
                return result
        return None
    
    def get_top_k_results(self, k: int) -> List[ScoredSearchResult]:
        """Get top K results by score"""
        sorted_results = sorted(
            self.all_scored_results,
            key=lambda x: x.final_score,
            reverse=True
        )
        return sorted_results[:k]
    
    def get_results_by_domain(self, domain: str) -> List[ScoredSearchResult]:
        """Get all results from a specific domain"""
        return [r for r in self.all_scored_results if r.domain == domain]