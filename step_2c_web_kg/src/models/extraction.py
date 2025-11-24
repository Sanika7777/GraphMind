"""
Data models for NER/RE extraction (triples, entities, relations)
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime
from enum import Enum


class ExtractionMethod(Enum):
    """Method used for extraction"""
    SPACY = "spacy"
    PRETRAINED = "pretrained"
    LLM = "llm"
    HYBRID = "hybrid"


@dataclass
class ExtractedEntity:
    """
    Entity extracted from a passage.
    """
    entity_id: str  # Unique ID for this entity mention
    passage_id: str  # Source passage
    
    # Entity information
    text: str
    type: str  # "PERSON", "ORG", "LOCATION", etc.
    canonical_form: Optional[str] = None  # Normalized form
    
    # Position in passage
    start_char: int
    end_char: int
    
    # Extraction metadata
    confidence: float = 1.0
    method: ExtractionMethod = ExtractionMethod.SPACY
    
    # Context
    context_sentence: str = ""  # Sentence containing the entity
    
    # Linking (if resolved)
    canonical_id: Optional[str] = None  # Links to Step 1.3 mappings
    aliases: List[str] = field(default_factory=list)


@dataclass
class ExtractedRelation:
    """
    Relation extracted from a passage (connects two entities).
    """
    relation_id: str  # Unique ID for this relation
    passage_id: str  # Source passage
    
    # Triple components
    subject_entity_id: str  # Links to ExtractedEntity
    predicate: str  # "LOCATED_IN", "CAUSES", etc.
    object_entity_id: str  # Links to ExtractedEntity
    
    # Confidence
    confidence: float = 1.0
    method: ExtractionMethod = ExtractionMethod.SPACY
    
    # Evidence
    evidence_text: str = ""  # Text snippet supporting this relation
    context_sentence: str = ""


@dataclass
class Triple:
    """
    Complete [head, relation, tail] triple with full provenance.
    This is the key output for Web-KG construction.
    """
    triple_id: str  # Unique ID
    
    # Triple components
    head: str  # Entity text (canonical form if available)
    relation: str  # Relation type
    tail: str  # Entity text (canonical form if available)
    
    # Linking to extracted entities/relations
    head_entity_id: str
    relation_id: str
    tail_entity_id: str
    
    # Confidence
    confidence: float = 1.0
    
    # Provenance (critical for Step 2C output)
    passage_id: str
    url: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    
    # Source information for citation
    title: str = ""
    author: Optional[str] = None
    publish_date: Optional[datetime] = None
    domain: str = ""
    
    # Evidence
    evidence_text: str = ""  # Exact text supporting this triple
    context: str = ""  # Broader context (full sentence/paragraph)
    
    # Position information for exact citation
    passage_index: int = 0
    char_span: Tuple[int, int] = (0, 0)  # (start, end) in passage
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'triple_id': self.triple_id,
            'head': self.head,
            'relation': self.relation,
            'tail': self.tail,
            'confidence': self.confidence,
            'passage_id': self.passage_id,
            'url': self.url,
            'timestamp': self.timestamp.isoformat(),
            'evidence_text': self.evidence_text,
            'context': self.context,
            'provenance': {
                'title': self.title,
                'author': self.author,
                'publish_date': self.publish_date.isoformat() if self.publish_date else None,
                'domain': self.domain,
                'passage_index': self.passage_index,
                'char_span': list(self.char_span)
            }
        }


@dataclass
class PassageExtraction:
    """
    Complete extraction output for a single passage.
    """
    passage_id: str
    entities: List[ExtractedEntity]
    relations: List[ExtractedRelation]
    triples: List[Triple]
    
    # Extraction metadata
    extraction_method: ExtractionMethod
    extraction_time_ms: int = 0
    extracted_at: datetime = field(default_factory=datetime.utcnow)
    
    # Quality metrics
    num_entities: int = 0
    num_relations: int = 0
    num_triples: int = 0
    avg_confidence: float = 0.0


@dataclass
class ExtractionResults:
    """
    Complete extraction results from all passages.
    Output of the extraction phase.
    """
    session_id: str
    passage_extractions: List[PassageExtraction]
    
    # Aggregated results
    all_entities: List[ExtractedEntity] = field(default_factory=list)
    all_relations: List[ExtractedRelation] = field(default_factory=list)
    all_triples: List[Triple] = field(default_factory=list)
    
    # Extraction statistics
    total_passages_processed: int = 0
    total_entities_extracted: int = 0
    total_relations_extracted: int = 0
    total_triples_extracted: int = 0
    
    # Method breakdown
    method_usage: Dict[str, int] = field(default_factory=dict)
    
    def get_entities_by_type(self, entity_type: str) -> List[ExtractedEntity]:
        """Get all entities of a specific type"""
        return [e for e in self.all_entities if e.type == entity_type]
    
    def get_triples_by_relation(self, relation: str) -> List[Triple]:
        """Get all triples with a specific relation"""
        return [t for t in self.all_triples if t.relation == relation]
    
    def get_triples_for_entity(self, entity_text: str) -> List[Triple]:
        """Get all triples involving an entity"""
        entity_lower = entity_text.lower()
        return [
            t for t in self.all_triples
            if entity_lower in t.head.lower() or entity_lower in t.tail.lower()
]