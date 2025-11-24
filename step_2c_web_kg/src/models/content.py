"""
Data models for downloaded content and passages
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from datetime import datetime
from enum import Enum


class DownloadStatus(Enum):
    """Status of content download"""
    SUCCESS = "success"
    FAILED = "failed"
    ROBOTS_BLOCKED = "robots_blocked"
    TIMEOUT = "timeout"
    ERROR = "error"


@dataclass
class DownloadedContent:
    """
    Downloaded web content (raw HTML).
    """
    result_id: str  # Links back to ScoredSearchResult
    url: str
    final_url: str  # After redirects
    
    # Content
    html: bytes
    content_type: str
    encoding: str
    
    # HTTP metadata
    http_status: int
    headers: Dict[str, str]
    
    # Download metadata
    status: DownloadStatus
    error_message: Optional[str] = None
    download_time_ms: int = 0
    downloaded_at: datetime = field(default_factory=datetime.utcnow)
    
    # Politeness checks
    robots_allowed: bool = True
    robots_txt_url: Optional[str] = None
    
    # Content quality indicators
    content_length: int = 0
    is_valid_html: bool = True


@dataclass
class ExtractedContent:
    """
    Extracted clean content from HTML.
    This is the boilerplate-stripped, readable content.
    """
    content_id: str  # Unique ID for this extracted content
    downloaded_content: DownloadedContent
    
    # Extracted text and metadata
    title: str
    text: str  # Full clean text
    text_length: int
    word_count: int
    
    # Metadata extraction
    author: Optional[str] = None
    publish_date: Optional[datetime] = None
    language: str = "unknown"
    
    # Quality metrics
    extraction_method: str = "unknown"  # "trafilatura", "readability", "fallback"
    extraction_confidence: float = 0.0
    
    # Additional extracted elements
    images: List[str] = field(default_factory=list)
    links: List[str] = field(default_factory=list)
    
    # Provenance
    extracted_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class Passage:
    """
    Chunked passage from extracted content (500-1000 tokens).
    This is what NER/RE operates on.
    """
    passage_id: str  # Unique ID: {content_id}_p{index}
    content_id: str  # Links back to ExtractedContent
    url: str  # Source URL
    
    # Passage text and position
    text: str
    token_count: int
    passage_index: int  # 0-based index in document
    
    # Character-level span in original document
    start_char: int
    end_char: int
    
    # Token-level span (if using specific tokenizer)
    start_token: Optional[int] = None
    end_token: Optional[int] = None
    
    # Context (for better NER/RE)
    previous_passage_id: Optional[str] = None
    next_passage_id: Optional[str] = None
    
    # Metadata from parent content
    title: str = ""
    author: Optional[str] = None
    publish_date: Optional[datetime] = None
    domain: str = ""
    
    # Provenance for citation
    provenance: Dict[str, Any] = field(default_factory=dict)
    
    def get_citation(self) -> str:
        """Generate citation string for this passage"""
        cite = f"{self.url}"
        if self.title:
            cite = f"{self.title} - {cite}"
        if self.passage_index > 0:
            cite += f" (Passage {self.passage_index + 1})"
        return cite


@dataclass
class PassageCollection:
    """
    Collection of passages from downloaded content.
    Output of the chunking phase.
    """
    session_id: str
    passages: List[Passage]
    
    # Collection metadata
    total_passages: int = 0
    total_tokens: int = 0
    unique_urls: int = 0
    
    # Chunking statistics
    avg_passage_length: float = 0.0
    min_passage_length: int = 0
    max_passage_length: int = 0
    
    def get_passage_by_id(self, passage_id: str) -> Optional[Passage]:
        """Get passage by ID"""
        for passage in self.passages:
            if passage.passage_id == passage_id:
                return passage
        return None
    
    def get_passages_by_url(self, url: str) -> List[Passage]:
        """Get all passages from a specific URL"""
        return [p for p in self.passages if p.url == url]
    
    def get_passages_by_content_id(self, content_id: str) -> List[Passage]:
        """Get all passages from a specific content ID"""
        return [p for p in self.passages if p.content_id == content_id]