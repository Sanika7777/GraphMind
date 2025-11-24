"""
Input data models from previous steps (0, 1.1, 1.2, 1.3)
These represent the contract/interface between previous steps and Step 2C
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime
from enum import Enum
import json


# ============================================================================
# From Step 1.2: Diversified Keyword Generation
# ============================================================================

class QueryType(Enum):
    """Types of search queries generated in Step 1.2"""
    PRIMARY = "primary"
    DOMAIN_SIGNAL = "domain_signal"
    GEO_MODIFIED = "geo_modified"
    GEO_ALTERNATIVE = "geo_alternative"
    PERSPECTIVE = "perspective"
    COMPARISON = "comparison"


@dataclass
class SearchQuery:
    """Pre-generated search query from Step 1.2"""
    query_id: str
    query_text: str
    query_type: QueryType
    expansion_source: str  # "BM25", "e5_semantic", "graph_expansion", etc.
    weight: float
    context_tags: List[str] = field(default_factory=list)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SearchQuery':
        """Create from dictionary (for JSON loading)"""
        query_type = QueryType(data['query_type']) if isinstance(data['query_type'], str) else data['query_type']
        return cls(
            query_id=data['query_id'],
            query_text=data['query_text'],
            query_type=query_type,
            expansion_source=data['expansion_source'],
            weight=data['weight'],
            context_tags=data.get('context_tags', [])
        )


@dataclass
class Step1_2Output:
    """Complete output from Step 1.2: Diversified Keyword Generation"""
    session_id: str
    original_query: str
    topic: str
    search_queries: List[SearchQuery]
    metadata: Dict[str, Any]
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Step1_2Output':
        """Load from dictionary"""
        return cls(
            session_id=data['session_id'],
            original_query=data['original_query'],
            topic=data['topic'],
            search_queries=[SearchQuery.from_dict(q) for q in data['search_queries']],
            metadata=data.get('metadata', {})
        )
    
    @classmethod
    def from_json_file(cls, filepath: str) -> 'Step1_2Output':
        """Load from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)


# ============================================================================
# From Step 1.1: Entity & Relation Extraction
# ============================================================================

@dataclass
class Entity:
    """Extracted entity from query"""
    entity_id: str
    text: str
    type: str  # "PERSON", "LOCATION", "BUSINESS_TYPE", etc.
    confidence: float
    span: Tuple[int, int]  # (start, end) character positions
    source: str  # "spacy_ner", "llm_extraction"
    ambiguity: Optional[str] = None
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Entity':
        """Create from dictionary"""
        return cls(
            entity_id=data['entity_id'],
            text=data['text'],
            type=data['type'],
            confidence=data['confidence'],
            span=tuple(data['span']),
            source=data['source'],
            ambiguity=data.get('ambiguity')
        )


@dataclass
class Relation:
    """Extracted relation between entities"""
    relation_id: str
    subject: str  # entity_id
    predicate: str  # "LOCATED_IN", "PART_OF", etc.
    object: str  # entity_id
    confidence: float
    source: str
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Relation':
        """Create from dictionary"""
        return cls(
            relation_id=data['relation_id'],
            subject=data['subject'],
            predicate=data['predicate'],
            object=data['object'],
            confidence=data['confidence'],
            source=data['source']
        )


@dataclass
class Intent:
    """Query intent classification"""
    intent: str  # "recommend", "search", "compare", etc.
    confidence: float
    type: str  # "primary" or "secondary"
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Intent':
        """Create from dictionary"""
        return cls(
            intent=data['intent'],
            confidence=data['confidence'],
            type=data['type']
        )


@dataclass
class Constraint:
    """Query constraint (hard or soft)"""
    type: str
    value: Any
    entity_id: Optional[str] = None
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Constraint':
        """Create from dictionary"""
        return cls(
            type=data['type'],
            value=data['value'],
            entity_id=data.get('entity_id')
        )


@dataclass
class Step1_1Output:
    """Complete output from Step 1.1: Entity & Relation Extraction"""
    session_id: str
    query: str
    entities: List[Entity]
    relations: List[Relation]
    intents: List[Intent]
    constraints: Dict[str, List[Constraint]]  # "hard", "soft", "temporal"
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Step1_1Output':
        """Load from dictionary"""
        constraints = {}
        for constraint_type, constraint_list in data.get('constraints', {}).items():
            constraints[constraint_type] = [Constraint.from_dict(c) for c in constraint_list]
        
        return cls(
            session_id=data['session_id'],
            query=data['query'],
            entities=[Entity.from_dict(e) for e in data['entities']],
            relations=[Relation.from_dict(r) for r in data['relations']],
            intents=[Intent.from_dict(i) for i in data['intents']],
            constraints=constraints
        )
    
    @classmethod
    def from_json_file(cls, filepath: str) -> 'Step1_1Output':
        """Load from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)


# ============================================================================
# From Step 1.3: Schema Alignment
# ============================================================================

@dataclass
class CanonicalMapping:
    """Entity mapping to canonical KG schema"""
    query_text: str
    canonical_id: Optional[str]  # Wikidata Q-ID, UUID, etc.
    canonical_form: str
    type: str
    source: str  # "wikidata", "domain_ontology"
    confidence: float
    aliases: List[str] = field(default_factory=list)
    ambiguity: Optional[str] = None
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CanonicalMapping':
        """Create from dictionary"""
        return cls(
            query_text=data['query_text'],
            canonical_id=data.get('canonical_id'),
            canonical_form=data['canonical_form'],
            type=data['type'],
            source=data['source'],
            confidence=data['confidence'],
            aliases=data.get('aliases', []),
            ambiguity=data.get('ambiguity')
        )


@dataclass
class Step1_3Output:
    """Complete output from Step 1.3: Schema Alignment"""
    session_id: str
    mappings: List[CanonicalMapping]
    schema_info: Dict[str, List[str]]
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Step1_3Output':
        """Load from dictionary"""
        return cls(
            session_id=data['session_id'],
            mappings=[CanonicalMapping.from_dict(m) for m in data['mappings']],
            schema_info=data.get('schema_info', {})
        )
    
    @classmethod
    def from_json_file(cls, filepath: str) -> 'Step1_3Output':
        """Load from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)


# ============================================================================
# From Step 0: Session Metadata
# ============================================================================

@dataclass
class GeoLocation:
    """Geographic location information"""
    ip: str
    city: str
    state: str
    country: str
    latitude: float
    longitude: float
    accuracy: str  # "city", "region", "country"
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'GeoLocation':
        """Create from dictionary"""
        return cls(
            ip=data['ip'],
            city=data['city'],
            state=data['state'],
            country=data['country'],
            latitude=data['latitude'],
            longitude=data['longitude'],
            accuracy=data['accuracy']
        )


@dataclass
class SessionMetadata:
    """Session context from Step 0"""
    session_id: str
    timestamp: datetime
    user: Dict[str, Any]
    geo: GeoLocation
    device: Dict[str, Any]
    privacy: Dict[str, Any]
    language: Dict[str, Any]
    query_normalized: Dict[str, Any]
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SessionMetadata':
        """Load from dictionary"""
        timestamp = data['timestamp']
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        
        return cls(
            session_id=data['session_id'],
            timestamp=timestamp,
            user=data['user'],
            geo=GeoLocation.from_dict(data['geo']),
            device=data['device'],
            privacy=data['privacy'],
            language=data['language'],
            query_normalized=data['query_normalized']
        )
    
    @classmethod
    def from_json_file(cls, filepath: str) -> 'SessionMetadata':
        """Load from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)


# ============================================================================
# Step 2C Input Aggregator
# ============================================================================

@dataclass
class Step2CInput:
    """
    Complete input to Step 2C from all previous steps.
    This is what the Step 2C pipeline receives.
    """
    # From Step 1.2
    search_queries: Step1_2Output
    
    # From Step 1.1
    query_entities: Step1_1Output
    
    # From Step 1.3
    canonical_mappings: Step1_3Output
    
    # From Step 0
    session_metadata: SessionMetadata
    
    # Configuration (from config file or defaults)
    config: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_json_files(
        cls,
        queries_file: str,
        entities_file: str,
        mappings_file: str,
        session_file: str,
        config: Optional[Dict[str, Any]] = None
    ) -> 'Step2CInput':
        """
        Load all inputs from JSON files.
        
        Args:
            queries_file: Path to Step 1.2 output JSON
            entities_file: Path to Step 1.1 output JSON
            mappings_file: Path to Step 1.3 output JSON
            session_file: Path to Step 0 output JSON
            config: Optional configuration dictionary
        
        Returns:
            Step2CInput instance with all loaded data
        """
        return cls(
            search_queries=Step1_2Output.from_json_file(queries_file),
            query_entities=Step1_1Output.from_json_file(entities_file),
            canonical_mappings=Step1_3Output.from_json_file(mappings_file),
            session_metadata=SessionMetadata.from_json_file(session_file),
            config=config or {}
        )
    
    # ========================================================================
    # Helper Methods for Easy Access
    # ========================================================================
    
    def get_entity_by_id(self, entity_id: str) -> Optional[Entity]:
        """Get entity by ID"""
        for entity in self.query_entities.entities:
            if entity.entity_id == entity_id:
                return entity
        return None
    
    def get_entity_by_text(self, text: str) -> Optional[Entity]:
        """Get entity by text (case-insensitive)"""
        text_lower = text.lower()
        for entity in self.query_entities.entities:
            if entity.text.lower() == text_lower:
                return entity
        return None
    
    def get_canonical_mapping(self, entity_text: str) -> Optional[CanonicalMapping]:
        """Get canonical mapping for entity text"""
        for mapping in self.canonical_mappings.mappings:
            if mapping.query_text.lower() == entity_text.lower():
                return mapping
        return None
    
    def get_hard_constraints(self) -> List[Constraint]:
        """Get all hard constraints"""
        return self.query_entities.constraints.get("hard", [])
    
    def get_soft_constraints(self) -> List[Constraint]:
        """Get all soft constraints"""
        return self.query_entities.constraints.get("soft", [])
    
    def get_temporal_constraints(self) -> List[Constraint]:
        """Get all temporal constraints"""
        return self.query_entities.constraints.get("temporal", [])
    
    def get_primary_intent(self) -> Optional[Intent]:
        """Get the primary intent"""
        for intent in self.query_entities.intents:
            if intent.type == "primary":
                return intent
        return None
    
    def get_all_entity_texts(self) -> List[str]:
        """Get list of all entity texts"""
        return [e.text for e in self.query_entities.entities]
    
    def get_location_entities(self) -> List[Entity]:
        """Get all location entities"""
        return [e for e in self.query_entities.entities if e.type == "LOCATION"]
    
    def get_queries_by_type(self, query_type: QueryType) -> List[SearchQuery]:
        """Get all queries of a specific type"""
        return [q for q in self.search_queries.search_queries if q.query_type == query_type]
    
    def get_geo_location(self) -> GeoLocation:
        """Get user's geographic location"""
        return self.session_metadata.geo
    
    def get_session_id(self) -> str:
        """Get session ID"""
        return self.session_metadata.session_id