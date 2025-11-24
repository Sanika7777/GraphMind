"""
Additional provenance tracking utilities and models
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from datetime import datetime


@dataclass
class SearchProvenance:
    """
    Tracks how a result was discovered through search.
    """
    query_id: str
    query_text: str
    query_type: str
    search_source: str  # "google", "bing", etc.
    rank: int  # Position in search results
    retrieved_at: datetime


@dataclass
class ScoringProvenance:
    """
    Tracks how a result was scored.
    """
    authority_score: float
    recency_score: float
    semantic_score: float
    geo_score: float
    diversity_score: float
    final_score: float
    score_breakdown: Dict[str, Any]


@dataclass
class ExtractionProvenance:
    """
    Tracks how entities/relations were extracted.
    """
    extraction_method: str  # "spacy", "llm", "hybrid"
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    confidence: float = 1.0
    extracted_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ProvenanceChain:
    """
    Complete provenance chain for a piece of information.
    Tracks: Query -> Search -> Download -> Extraction -> Graph Construction
    """
    # Original query
    session_id: str
    original_query: str
    
    # Search phase
    search_provenance: SearchProvenance
    
    # Scoring phase
    scoring_provenance: ScoringProvenance
    
    # Download phase
    url: str
    final_url: str
    downloaded_at: datetime
    download_status: str
    
    # Content phase
    content_id: str
    passage_id: str
    passage_index: int
    
    # Extraction phase
    extraction_provenance: ExtractionProvenance
    
    # Graph construction
    node_ids: List[str] = field(default_factory=list)
    edge_ids: List[str] = field(default_factory=list)
    
    # Timestamps
    chain_started_at: datetime = field(default_factory=datetime.utcnow)
    chain_completed_at: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'session_id': self.session_id,
            'original_query': self.original_query,
            'search': {
                'query_id': self.search_provenance.query_id,
                'query_text': self.search_provenance.query_text,
                'search_source': self.search_provenance.search_source,
                'rank': self.search_provenance.rank
            },
            'scoring': {
                'final_score': self.scoring_provenance.final_score,
                'breakdown': self.scoring_provenance.score_breakdown
            },
            'download': {
                'url': self.url,
                'final_url': self.final_url,
                'status': self.download_status
            },
            'content': {
                'content_id': self.content_id,
                'passage_id': self.passage_id,
                'passage_index': self.passage_index
            },
            'extraction': {
                'method': self.extraction_provenance.extraction_method,
                'confidence': self.extraction_provenance.confidence
            },
            'graph': {
                'node_ids': self.node_ids,
                'edge_ids': self.edge_ids
            }
        }