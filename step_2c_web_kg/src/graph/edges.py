"""
Edge creation and management for Web-KG
"""

import hashlib
from typing import List, Dict
import logging

from ..models.extraction import Triple
from ..models.web_kg import WebKGEdge, EdgeType, TripleEvidence, ProvenanceRecord

logger = logging.getLogger(__name__)


class EdgeBuilder:
    """
    Builds WebKGEdge objects from extracted triples.
    """
    
    def __init__(self, config: dict):
        """
        Initialize edge builder.
        
        Args:
            config: Configuration with edge confidence threshold
        """
        self.config = config
        self.edge_confidence_threshold = config.get('edge_confidence_threshold', 0.6)
        
        logger.info(f"EdgeBuilder initialized: threshold={self.edge_confidence_threshold}")
    
    def build_edges(
        self,
        triples: List[Triple],
        node_lookup: Dict[str, str],  # canonical_form -> node_id
        passage_metadata: Dict[str, Dict]
    ) -> Dict[str, WebKGEdge]:
        """
        Build WebKGEdge objects from triples.
        
        Args:
            triples: List of extracted triples
            node_lookup: Mapping from canonical entity text to node_id
            passage_metadata: Passage metadata for provenance
        
        Returns:
            Dictionary mapping edge_id -> WebKGEdge
        """
        logger.info(f"Building edges from {len(triples)} triples")
        
        # Group triples by (source, target, relation)
        edge_groups = {}
        
        for triple in triples:
            # Skip low-confidence triples
            if triple.confidence < self.edge_confidence_threshold:
                continue
            
            # Normalize head and tail for lookup
            head_norm = triple.head.lower().strip()
            tail_norm = triple.tail.lower().strip()
            
            # Get node IDs
            source_node_id = node_lookup.get(head_norm)
            target_node_id = node_lookup.get(tail_norm)
            
            if not source_node_id or not target_node_id:
                logger.debug(
                    f"Skipping triple - missing nodes: {triple.head} -> {triple.tail}"
                )
                continue
            
            # Create edge key
            edge_key = (source_node_id, target_node_id, triple.relation)
            
            if edge_key not in edge_groups:
                edge_groups[edge_key] = []
            edge_groups[edge_key].append(triple)
        
        # Build edges
        edges = {}
        for (source_id, target_id, relation), triple_group in edge_groups.items():
            edge = self._build_edge(
                source_id,
                target_id,
                relation,
                triple_group,
                passage_metadata
            )
            edges[edge.edge_id] = edge
        
        logger.info(f"Built {len(edges)} edges")
        
        return edges
    
    def _build_edge(
        self,
        source_node_id: str,
        target_node_id: str,
        relation: str,
        triples: List[Triple],
        passage_metadata: Dict[str, Dict]
    ) -> WebKGEdge:
        """
        Build a single WebKGEdge from supporting triples.
        
        Args:
            source_node_id: Source node ID
            target_node_id: Target node ID
            relation: Relation type
            triples: Supporting triples
            passage_metadata: Passage metadata
        
        Returns:
            WebKGEdge object
        """
        # Generate edge ID
        edge_id = self._generate_edge_id(source_node_id, target_node_id, relation)
        
        # Determine edge type
        edge_type = self._map_relation_to_edge_type(relation)
        
        # Create edge
        edge = WebKGEdge(
            edge_id=edge_id,
            source_node_id=source_node_id,
            target_node_id=target_node_id,
            relation=relation,
            edge_type=edge_type
        )
        
        # Add evidence from each triple
        for triple in triples:
            metadata = passage_metadata.get(triple.passage_id, {})
            
            # Create provenance record
            provenance = ProvenanceRecord(
                url=metadata.get('url', triple.url),
                domain=metadata.get('domain', triple.domain),
                title=metadata.get('title', triple.title),
                author=metadata.get('author', triple.author),
                publish_date=metadata.get('publish_date', triple.publish_date),
                passage_id=triple.passage_id,
                passage_index=triple.passage_index,
                passage_text=triple.context[:200],
                char_span=triple.char_span,
                evidence_text=triple.evidence_text,
                context=triple.context,
                authority_score=metadata.get('authority_score', 0.5),
                recency_score=metadata.get('recency_score', 0.5)
            )
            
            # Create evidence
            evidence = TripleEvidence(
                triple_id=triple.triple_id,
                evidence_text=triple.evidence_text,
                confidence=triple.confidence,
                provenance=provenance
            )
            
            edge.add_evidence(evidence)
        
        return edge
    
    def _generate_edge_id(
        self,
        source_id: str,
        target_id: str,
        relation: str
    ) -> str:
        """Generate unique edge ID"""
        edge_str = f"{source_id}_{relation}_{target_id}"
        hash_obj = hashlib.md5(edge_str.encode('utf-8'))
        return f"edge_{hash_obj.hexdigest()[:16]}"
    
    def _map_relation_to_edge_type(self, relation: str) -> EdgeType:
        """Map relation string to EdgeType enum"""
        relation_upper = relation.upper().replace(' ', '_')
        
        # Try exact match
        try:
            return EdgeType[relation_upper]
        except KeyError:
            # Default to RELATION
            return EdgeType.RELATION