"""
Data models for Web Knowledge Graph (W-KG) construction.
This is the final output of Step 2C.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Any, Tuple
from datetime import datetime
from enum import Enum


class NodeType(Enum):
    """Types of nodes in Web-KG"""
    ENTITY = "entity"
    CONCEPT = "concept"
    LOCATION = "location"
    PERSON = "person"
    ORGANIZATION = "organization"
    PRODUCT = "product"
    EVENT = "event"
    METRIC = "metric"
    DATE = "date"
    OTHER = "other"


class EdgeType(Enum):
    """Types of edges in Web-KG"""
    RELATION = "relation"  # General relation
    LOCATED_IN = "located_in"
    PART_OF = "part_of"
    CAUSES = "causes"
    INCREASES = "increases"
    DECREASES = "decreases"
    TREATS = "treats"
    REVIEWS = "reviews"
    SELLS = "sells"
    EMPLOYS = "employs"
    SIMILAR_TO = "similar_to"
    RELATED_TO = "related_to"


@dataclass
class Mention:
    """
    A mention of an entity in a passage.
    """
    passage_id: str
    text: str  # Actual text mention
    start_char: int
    end_char: int
    context: str  # Surrounding sentence
    confidence: float = 1.0


@dataclass
class ProvenanceRecord:
    """
    Detailed provenance for a node or edge.
    Critical for citation and explainability.
    """
    # Source identification
    url: str
    domain: str
    title: str
    author: Optional[str] = None
    publish_date: Optional[datetime] = None
    
    # Passage-level provenance
    passage_id: str
    passage_index: int
    passage_text: str
    
    # Exact span in passage
    char_span: Tuple[int, int] = (0, 0)
    
    # Evidence
    evidence_text: str = ""  # Specific text supporting this
    context: str = ""  # Broader context
    
    # Timestamp
    retrieved_at: datetime = field(default_factory=datetime.utcnow)
    
    # Scoring from search phase
    authority_score: float = 0.0
    recency_score: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'url': self.url,
            'domain': self.domain,
            'title': self.title,
            'author': self.author,
            'publish_date': self.publish_date.isoformat() if self.publish_date else None,
            'passage_id': self.passage_id,
            'passage_index': self.passage_index,
            'evidence_text': self.evidence_text,
            'context': self.context,
            'char_span': list(self.char_span),
            'retrieved_at': self.retrieved_at.isoformat(),
            'authority_score': self.authority_score,
            'recency_score': self.recency_score
        }


@dataclass
class WebKGNode:
    """
    Node in the Web Knowledge Graph.
    Represents a canonical entity with all its mentions and provenance.
    """
    node_id: str  # Unique node ID
    
    # Node identity
    canonical_form: str  # Normalized entity name
    node_type: NodeType
    
    # Linking to external KGs (from Step 1.3)
    canonical_id: Optional[str] = None  # Wikidata Q-ID, etc.
    aliases: Set[str] = field(default_factory=set)
    
    # All mentions of this entity across passages
    mentions: List[Mention] = field(default_factory=list)
    
    # Provenance (all sources mentioning this entity)
    provenance: List[ProvenanceRecord] = field(default_factory=list)
    
    # Node confidence and quality
    confidence: float = 1.0
    mention_count: int = 0
    source_count: int = 0  # Number of unique sources
    
    # Scoring
    authority_score: float = 0.0  # Avg authority of sources
    recency_score: float = 0.0  # Avg recency of sources
    
    # Metadata
    attributes: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    
    def add_mention(self, mention: Mention):
        """Add a mention to this node"""
        self.mentions.append(mention)
        self.mention_count = len(self.mentions)
    
    def add_provenance(self, prov: ProvenanceRecord):
        """Add provenance record"""
        self.provenance.append(prov)
        self.source_count = len(set(p.url for p in self.provenance))
        
        # Update scores (running average)
        if self.provenance:
            self.authority_score = sum(p.authority_score for p in self.provenance) / len(self.provenance)
            self.recency_score = sum(p.recency_score for p in self.provenance) / len(self.provenance)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'node_id': self.node_id,
            'canonical_form': self.canonical_form,
            'node_type': self.node_type.value,
            'canonical_id': self.canonical_id,
            'aliases': list(self.aliases),
            'mention_count': self.mention_count,
            'source_count': self.source_count,
            'confidence': self.confidence,
            'authority_score': self.authority_score,
            'recency_score': self.recency_score,
            'provenance': [p.to_dict() for p in self.provenance],
            'attributes': self.attributes
        }


@dataclass
class TripleEvidence:
    """
    Evidence supporting an edge/relation between two nodes.
    """
    triple_id: str  # Links back to extracted triple
    evidence_text: str
    confidence: float
    provenance: ProvenanceRecord
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'triple_id': self.triple_id,
            'evidence_text': self.evidence_text,
            'confidence': self.confidence,
            'provenance': self.provenance.to_dict()
        }


@dataclass
class WebKGEdge:
    """
    Edge in the Web Knowledge Graph.
    Represents a relation between two entities with evidence.
    """
    edge_id: str  # Unique edge ID
    
    # Edge endpoints
    source_node_id: str
    target_node_id: str
    
    # Relation type
    relation: str  # Predicate (e.g., "LOCATED_IN", "CAUSES")
    edge_type: EdgeType
    
    # Evidence (all triples supporting this relation)
    evidence: List[TripleEvidence] = field(default_factory=list)
    
    # Edge confidence and quality
    confidence: float = 1.0
    support_count: int = 0  # Number of supporting triples
    source_count: int = 0  # Number of unique sources
    
    # Scoring
    authority_score: float = 0.0
    recency_score: float = 0.0
    
    # Metadata
    attributes: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    
    def add_evidence(self, evidence: TripleEvidence):
        """Add evidence to this edge"""
        self.evidence.append(evidence)
        self.support_count = len(self.evidence)
        self.source_count = len(set(e.provenance.url for e in self.evidence))
        
        # Update confidence (average of all evidence)
        if self.evidence:
            self.confidence = sum(e.confidence for e in self.evidence) / len(self.evidence)
            self.authority_score = sum(e.provenance.authority_score for e in self.evidence) / len(self.evidence)
            self.recency_score = sum(e.provenance.recency_score for e in self.evidence) / len(self.evidence)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'edge_id': self.edge_id,
            'source_node_id': self.source_node_id,
            'target_node_id': self.target_node_id,
            'relation': self.relation,
            'edge_type': self.edge_type.value,
            'confidence': self.confidence,
            'support_count': self.support_count,
            'source_count': self.source_count,
            'authority_score': self.authority_score,
            'recency_score': self.recency_score,
            'evidence': [e.to_dict() for e in self.evidence],
            'attributes': self.attributes
        }


@dataclass
class WebKGMetadata:
    """
    Metadata about the Web Knowledge Graph.
    """
    session_id: str
    
    # Graph statistics
    total_nodes: int = 0
    total_edges: int = 0
    total_mentions: int = 0
    total_provenance_records: int = 0
    
    # Node type distribution
    node_type_distribution: Dict[str, int] = field(default_factory=dict)
    
    # Edge type distribution
    edge_type_distribution: Dict[str, int] = field(default_factory=dict)
    
    # Coverage information
    coverage_score: float = 0.0
    entity_coverage_score: float = 0.0
    intent_coverage_score: float = 0.0
    
    # Search rounds
    search_rounds: int = 1
    round_1_results: int = 0
    round_2_results: int = 0
    gap_queries_executed: List[str] = field(default_factory=list)
    
    # Quality metrics
    avg_node_confidence: float = 0.0
    avg_edge_confidence: float = 0.0
    avg_authority_score: float = 0.0
    avg_recency_score: float = 0.0
    diversity_score: float = 0.0
    
    # Unique sources
    unique_domains: Set[str] = field(default_factory=set)
    unique_urls: Set[str] = field(default_factory=set)
    
    # Timing
    construction_started_at: Optional[datetime] = None
    construction_completed_at: Optional[datetime] = None
    construction_duration_seconds: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'session_id': self.session_id,
            'total_nodes': self.total_nodes,
            'total_edges': self.total_edges,
            'total_mentions': self.total_mentions,
            'total_provenance_records': self.total_provenance_records,
            'node_type_distribution': self.node_type_distribution,
            'edge_type_distribution': self.edge_type_distribution,
            'coverage_score': self.coverage_score,
            'entity_coverage_score': self.entity_coverage_score,
            'intent_coverage_score': self.intent_coverage_score,
            'search_rounds': self.search_rounds,
            'gap_queries_executed': self.gap_queries_executed,
            'avg_node_confidence': self.avg_node_confidence,
            'avg_edge_confidence': self.avg_edge_confidence,
            'avg_authority_score': self.avg_authority_score,
            'avg_recency_score': self.avg_recency_score,
            'diversity_score': self.diversity_score,
            'unique_domains': len(self.unique_domains),
            'unique_urls': len(self.unique_urls),
            'construction_duration_seconds': self.construction_duration_seconds
        }


@dataclass
class WebKG:
    """
    Complete Web Knowledge Graph - the final output of Step 2C.
    This is what gets passed to Step 2.2 (Integration and Context Graph).
    """
    session_id: str
    
    # Graph structure
    nodes: Dict[str, WebKGNode] = field(default_factory=dict)  # node_id -> node
    edges: Dict[str, WebKGEdge] = field(default_factory=dict)  # edge_id -> edge
    
    # Metadata
    metadata: WebKGMetadata = field(default_factory=WebKGMetadata)
    
    # Raw data (optional, for debugging/analysis)
    raw_passages: Optional[List[Any]] = None
    raw_triples: Optional[List[Any]] = None
    coverage_log: Optional[Any] = None
    
    def add_node(self, node: WebKGNode):
        """Add a node to the graph"""
        self.nodes[node.node_id] = node
        self.metadata.total_nodes = len(self.nodes)
    
    def add_edge(self, edge: WebKGEdge):
        """Add an edge to the graph"""
        self.edges[edge.edge_id] = edge
        self.metadata.total_edges = len(self.edges)
    
    def get_node(self, node_id: str) -> Optional[WebKGNode]:
        """Get node by ID"""
        return self.nodes.get(node_id)
    
    def get_edge(self, edge_id: str) -> Optional[WebKGEdge]:
        """Get edge by ID"""
        return self.edges.get(edge_id)
    
    def get_node_by_canonical_form(self, canonical_form: str) -> Optional[WebKGNode]:
        """Get node by canonical form"""
        canonical_lower = canonical_form.lower()
        for node in self.nodes.values():
            if node.canonical_form.lower() == canonical_lower:
                return node
        return None
    
    def get_edges_for_node(self, node_id: str) -> List[WebKGEdge]:
        """Get all edges connected to a node"""
        return [
            edge for edge in self.edges.values()
            if edge.source_node_id == node_id or edge.target_node_id == node_id
        ]
    
    def get_neighbors(self, node_id: str) -> List[str]:
        """Get IDs of all neighbor nodes"""
        neighbors = set()
        for edge in self.get_edges_for_node(node_id):
            if edge.source_node_id == node_id:
                neighbors.add(edge.target_node_id)
            else:
                neighbors.add(edge.source_node_id)
        return list(neighbors)
    
    def compute_statistics(self):
        """Compute and update metadata statistics"""
        if not self.nodes:
            return
        
        # Node statistics
        self.metadata.total_nodes = len(self.nodes)
        self.metadata.total_mentions = sum(node.mention_count for node in self.nodes.values())
        self.metadata.avg_node_confidence = sum(node.confidence for node in self.nodes.values()) / len(self.nodes)
        
        # Node type distribution
        self.metadata.node_type_distribution = {}
        for node in self.nodes.values():
            node_type = node.node_type.value
            self.metadata.node_type_distribution[node_type] = self.metadata.node_type_distribution.get(node_type, 0) + 1
        
        # Edge statistics
        if self.edges:
            self.metadata.total_edges = len(self.edges)
            self.metadata.avg_edge_confidence = sum(edge.confidence for edge in self.edges.values()) / len(self.edges)
            
            # Edge type distribution
            self.metadata.edge_type_distribution = {}
            for edge in self.edges.values():
                edge_type = edge.edge_type.value
                self.metadata.edge_type_distribution[edge_type] = self.metadata.edge_type_distribution.get(edge_type, 0) + 1
        
        # Authority and recency
        all_authority = [node.authority_score for node in self.nodes.values()] + [edge.authority_score for edge in self.edges.values()]
        all_recency = [node.recency_score for node in self.nodes.values()] + [edge.recency_score for edge in self.edges.values()]
        
        if all_authority:
            self.metadata.avg_authority_score = sum(all_authority) / len(all_authority)
        if all_recency:
            self.metadata.avg_recency_score = sum(all_recency) / len(all_recency)
        
        # Unique sources
        for node in self.nodes.values():
            for prov in node.provenance:
                self.metadata.unique_domains.add(prov.domain)
                self.metadata.unique_urls.add(prov.url)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'session_id': self.session_id,
            'nodes': {node_id: node.to_dict() for node_id, node in self.nodes.items()},
            'edges': {edge_id: edge.to_dict() for edge_id, edge in self.edges.items()},
            'metadata': self.metadata.to_dict()
        }
    
    def to_networkx(self):
        """Convert to NetworkX graph for analysis"""
        import networkx as nx
        
        G = nx.DiGraph()
        
        # Add nodes
        for node_id, node in self.nodes.items():
            G.add_node(
                node_id,
                canonical_form=node.canonical_form,
                node_type=node.node_type.value,
                confidence=node.confidence,
                mention_count=node.mention_count
            )
        
        # Add edges
        for edge_id, edge in self.edges.items():
            G.add_edge(
                edge.source_node_id,
                edge.target_node_id,
                edge_id=edge_id,
                relation=edge.relation,
                confidence=edge.confidence,
                support_count=edge.support_count
            )
        
        return G