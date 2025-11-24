"""
Data models for coverage assessment and gap detection
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Any
from datetime import datetime


@dataclass
class EntityCoverage:
    """
    Coverage information for a single entity from the query.
    """
    entity_id: str  # From Step 1.1
    entity_text: str
    entity_type: str
    
    # Coverage flags
    found_in_search: bool = False
    found_in_passages: bool = False
    found_in_extractions: bool = False
    
    # Where was it found?
    search_result_ids: List[str] = field(default_factory=list)
    passage_ids: List[str] = field(default_factory=list)
    extracted_entity_ids: List[str] = field(default_factory=list)
    
    # Coverage metrics
    mention_count: int = 0
    avg_confidence: float = 0.0
    
    # Gap information
    is_gap: bool = False
    gap_reason: Optional[str] = None


@dataclass
class IntentCoverage:
    """
    Coverage information for a query intent.
    """
    intent: str  # "recommend", "search", "compare", etc.
    intent_type: str  # "primary" or "secondary"
    
    # Coverage assessment
    is_covered: bool = False
    coverage_score: float = 0.0  # [0, 1]
    
    # Evidence
    supporting_passages: List[str] = field(default_factory=list)
    supporting_triples: List[str] = field(default_factory=list)
    
    # Gap information
    is_gap: bool = False
    gap_reason: Optional[str] = None


@dataclass
class RelationCoverage:
    """
    Coverage for expected relations from the query.
    """
    relation_id: str  # From Step 1.1
    subject_entity_id: str
    predicate: str
    object_entity_id: str
    
    # Coverage
    found: bool = False
    extracted_triple_ids: List[str] = field(default_factory=list)
    
    # Evidence strength
    support_count: int = 0
    avg_confidence: float = 0.0


@dataclass
class ContextCoverage:
    """
    Coverage for contextual elements (geo, domain signals, etc.)
    """
    context_type: str  # "geo", "domain_signal", "temporal", etc.
    context_value: str
    
    # Coverage
    is_covered: bool = False
    coverage_score: float = 0.0
    
    # Evidence
    relevant_passages: List[str] = field(default_factory=list)
    relevant_search_results: List[str] = field(default_factory=list)


@dataclass
class CoverageAssessment:
    """
    Complete coverage assessment after Round 1.
    Determines if Round 2 (gap filling) is needed.
    """
    session_id: str
    assessed_at: datetime = field(default_factory=datetime.utcnow)
    
    # Entity coverage
    entity_coverages: List[EntityCoverage] = field(default_factory=list)
    total_entities: int = 0
    covered_entities: int = 0
    entity_coverage_score: float = 0.0  # [0, 1]
    
    # Intent coverage
    intent_coverages: List[IntentCoverage] = field(default_factory=list)
    total_intents: int = 0
    covered_intents: int = 0
    intent_coverage_score: float = 0.0  # [0, 1]
    
    # Relation coverage
    relation_coverages: List[RelationCoverage] = field(default_factory=list)
    total_relations: int = 0
    covered_relations: int = 0
    relation_coverage_score: float = 0.0  # [0, 1]
    
    # Context coverage
    context_coverages: List[ContextCoverage] = field(default_factory=list)
    context_coverage_score: float = 0.0  # [0, 1]
    
    # Overall coverage (weighted combination)
    overall_coverage_score: float = 0.0  # [0, 1]
    
    # Gap detection
    has_gaps: bool = False
    gap_entities: List[str] = field(default_factory=list)
    gap_intents: List[str] = field(default_factory=list)
    gap_contexts: List[str] = field(default_factory=list)
    
    # Decision
    needs_round_2: bool = False
    round_2_reason: Optional[str] = None
    
    def compute_overall_coverage(
        self,
        entity_weight: float = 0.6,
        intent_weight: float = 0.4
    ) -> float:
        """
        Compute weighted overall coverage score.
        
        Args:
            entity_weight: Weight for entity coverage (default 0.6)
            intent_weight: Weight for intent coverage (default 0.4)
        
        Returns:
            Overall coverage score [0, 1]
        """
        self.overall_coverage_score = (
            entity_weight * self.entity_coverage_score +
            intent_weight * self.intent_coverage_score
        )
        return self.overall_coverage_score
    
    def should_trigger_round_2(self, threshold: float = 0.5) -> bool:
        """
        Determine if Round 2 should be triggered based on coverage.
        
        Args:
            threshold: Coverage threshold (default 0.5)
        
        Returns:
            True if Round 2 should be triggered
        """
        self.needs_round_2 = self.overall_coverage_score < threshold
        
        if self.needs_round_2:
            reasons = []
            if self.entity_coverage_score < threshold:
                reasons.append(f"entity coverage ({self.entity_coverage_score:.2f})")
            if self.intent_coverage_score < threshold:
                reasons.append(f"intent coverage ({self.intent_coverage_score:.2f})")
            
            self.round_2_reason = f"Low coverage: {', '.join(reasons)}"
        
        return self.needs_round_2


@dataclass
class GapQuery:
    """
    A query generated to fill coverage gaps in Round 2.
    """
    query_id: str
    query_text: str
    gap_type: str  # "entity", "intent", "context"
    target_entities: List[str] = field(default_factory=list)
    target_intents: List[str] = field(default_factory=list)
    target_contexts: List[str] = field(default_factory=list)
    
    # Query metadata
    priority: float = 1.0  # Higher = more important
    generation_method: str = "template"  # "template", "llm", "expansion"
    
    # Expected improvement
    expected_coverage_gain: float = 0.0


@dataclass
class GapFillingPlan:
    """
    Plan for Round 2 gap filling.
    """
    session_id: str
    coverage_assessment: CoverageAssessment
    
    # Gap queries to execute
    gap_queries: List[GapQuery] = field(default_factory=list)
    
    # Plan metadata
    total_gap_queries: int = 0
    max_queries_allowed: int = 3
    
    # Expected outcomes
    expected_entity_coverage_gain: float = 0.0
    expected_intent_coverage_gain: float = 0.0
    expected_overall_coverage: float = 0.0
    
    # Plan creation
    created_at: datetime = field(default_factory=datetime.utcnow)