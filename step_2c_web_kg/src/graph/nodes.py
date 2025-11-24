"""
Node creation and management for Web-KG
"""

import hashlib
from typing import List, Dict, Set
from datetime import datetime
import logging

from ..models.extraction import ExtractedEntity
from ..models.web_kg import WebKGNode, NodeType, Mention, ProvenanceRecord

logger = logging.getLogger(__name__)


class NodeBuilder:
    """
    Builds WebKGNode objects from resolved entities.
    """
    
    def __init__(self):
        """Initialize node builder"""
        self.node_counter = 0
    
    def build_nodes(
        self,
        resolved_entities: Dict[str, List[ExtractedEntity]],
        canonical_mappings: Dict[str, str] = None
    ) -> Dict[str, WebKGNode]:
        """
        Build WebKGNode objects from resolved entity groups.
        
        Args:
            resolved_entities: Dictionary mapping canonical_form -> entity mentions
            canonical_mappings: Optional mappings from Step 1.3
        
        Returns:
            Dictionary mapping node_id -> WebKGNode
        """
        logger.info(f"Building nodes from {len(resolved_entities)} entity groups")
        
        nodes = {}
        
        for canonical_form, entity_mentions in resolved_entities.items():
            node = self._build_node(canonical_form, entity_mentions, canonical_mappings)
            nodes[node.node_id] = node
        
        logger.info(f"Built {len(nodes)} nodes")
        
        return nodes
    
    def _build_node(
        self,
        canonical_form: str,
        entity_mentions: List[ExtractedEntity],
        canonical_mappings: Dict[str, str] = None
    ) -> WebKGNode:
        """
        Build a single WebKGNode from entity mentions.
        
        Args:
            canonical_form: Canonical form of the entity
            entity_mentions: All mentions of this entity
            canonical_mappings: Optional canonical IDs
        
        Returns:
            WebKGNode object
        """
        # Generate node ID (hash of canonical form)
        node_id = self._generate_node_id(canonical_form)
        
        # Determine node type (from most common entity type in mentions)
        node_type = self._determine_node_type(entity_mentions)
        
        # Get canonical ID from mappings (if available)
        canonical_id = None
        if canonical_mappings:
            canonical_id = canonical_mappings.get(canonical_form.lower())
        
        # Collect aliases
        aliases = set()
        for mention in entity_mentions:
            aliases.add(mention.text)
            if mention.canonical_form:
                aliases.add(mention.canonical_form)
        
        # Remove canonical form from aliases
        aliases.discard(canonical_form)
        
        # Create node
        node = WebKGNode(
            node_id=node_id,
            canonical_form=canonical_form,
            node_type=node_type,
            canonical_id=canonical_id,
            aliases=aliases
        )
        
        # Add all mentions
        for entity_mention in entity_mentions:
            mention = Mention(
                passage_id=entity_mention.passage_id,
                text=entity_mention.text,
                start_char=entity_mention.start_char,
                end_char=entity_mention.end_char,
                context=entity_mention.context_sentence,
                confidence=entity_mention.confidence
            )
            node.add_mention(mention)
        
        # Add provenance (unique passages)
        passage_provenance = {}
        for entity_mention in entity_mentions:
            if entity_mention.passage_id not in passage_provenance:
                # Create provenance record
                # Note: We need passage metadata here, which we'll pass separately
                passage_provenance[entity_mention.passage_id] = entity_mention
        
        return node
    
    def add_provenance_to_nodes(
        self,
        nodes: Dict[str, WebKGNode],
        passage_metadata: Dict[str, Dict]
    ):
        """
        Add provenance records to nodes using passage metadata.
        
        Args:
            nodes: Dictionary of nodes
            passage_metadata: Dictionary mapping passage_id -> metadata
        """
        for node in nodes.values():
            passage_ids = set(mention.passage_id for mention in node.mentions)
            
            for passage_id in passage_ids:
                metadata = passage_metadata.get(passage_id)
                if not metadata:
                    continue
                
                # Find mentions from this passage
                passage_mentions = [m for m in node.mentions if m.passage_id == passage_id]
                
                if passage_mentions:
                    # Use first mention for evidence
                    first_mention = passage_mentions[0]
                    
                    provenance = ProvenanceRecord(
                        url=metadata['url'],
                        domain=metadata['domain'],
                        title=metadata['title'],
                        author=metadata.get('author'),
                        publish_date=metadata.get('publish_date'),
                        passage_id=passage_id,
                        passage_index=metadata['passage_index'],
                        passage_text=first_mention.context[:200],  # First 200 chars
                        char_span=(first_mention.start_char, first_mention.end_char),
                        evidence_text=first_mention.text,
                        context=first_mention.context,
                        authority_score=metadata.get('authority_score', 0.5),
                        recency_score=metadata.get('recency_score', 0.5)
                    )
                    
                    node.add_provenance(provenance)
    
    def _generate_node_id(self, canonical_form: str) -> str:
        """Generate unique node ID from canonical form"""
        # Use hash for deterministic IDs
        hash_obj = hashlib.md5(canonical_form.encode('utf-8'))
        return f"node_{hash_obj.hexdigest()[:16]}"
    
    def _determine_node_type(self, entity_mentions: List[ExtractedEntity]) -> NodeType:
        """Determine node type from entity mentions"""
        # Count entity types
        from collections import Counter
        type_counts = Counter(mention.type for mention in entity_mentions)
        
        # Get most common type
        most_common_type = type_counts.most_common(1)[0][0] if type_counts else 'OTHER'
        
        # Map to NodeType
        type_mapping = {
            'PERSON': NodeType.PERSON,
            'ORG': NodeType.ORGANIZATION,
            'ORGANIZATION': NodeType.ORGANIZATION,
            'LOCATION': NodeType.LOCATION,
            'GPE': NodeType.LOCATION,
            'LOC': NodeType.LOCATION,
            'PRODUCT': NodeType.PRODUCT,
            'CONCEPT': NodeType.CONCEPT,
            'METRIC': NodeType.METRIC,
            'DATE': NodeType.DATE,
            'EVENT': NodeType.EVENT
        }
        
        return type_mapping.get(most_common_type, NodeType.OTHER)