"""
Takes resolved triples → Creates nodes and edges → Returns graph structure
"""

from typing import List, Dict, Set
from collections import defaultdict
import logging
import hashlib

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class GraphBuilder:
    """
    Builds knowledge graph from resolved triples.
    
    Usage:
        builder = GraphBuilder()
        
        # Build graph from triples
        graph = builder.build(resolved_triples)
        
        # Access nodes and edges
        nodes = graph['nodes']
        edges = graph['edges']
    """
    
    def __init__(self):
        """Initialize graph builder."""
        logger.info("🔧 Initializing GraphBuilder...")
        
        # Entity type classifier (simple rule-based)
        self.entity_types = self._load_entity_type_rules()
        
        logger.info("✅ GraphBuilder initialized")
    
    
    def build(self, triples: List[Dict], include_metadata: bool = True) -> Dict:
        """
        Build knowledge graph from triples.
        
        Args:
            triples: Resolved triples from EntityResolver
            include_metadata: Whether to include detailed metadata
            
        Returns:
            Knowledge graph:
            {
                "nodes": [...],
                "edges": [...],
                "metadata": {...}
            }
        """
        logger.info(f"🏗️  Building knowledge graph from {len(triples)} triples...")
        
        # Step 1: Extract entities (nodes)
        nodes = self._build_nodes(triples)
        logger.info(f"   Created {len(nodes)} nodes")
        
        # Step 2: Create relationships (edges)
        edges = self._build_edges(triples)
        logger.info(f"   Created {len(edges)} edges")
        
        # Step 3: Add metadata
        metadata = {}
        if include_metadata:
            metadata = self._build_metadata(nodes, edges, triples)
        
        # Step 4: Assemble graph
        graph = {
            "nodes": nodes,
            "edges": edges,
            "metadata": metadata
        }
        
        logger.info(f"✅ Knowledge graph built successfully")
        
        return graph
    
    
    def _build_nodes(self, triples: List[Dict]) -> List[Dict]:
        """
        Create nodes from entities in triples.
        
        Each unique entity becomes a node with:
        - id: unique identifier
        - label: display name
        - type: entity type (Person, Organization, Technology, etc.)
        - properties: additional attributes
        """
        # Collect all unique entities
        entity_info = {}
        
        for triple in triples:
            subject = triple['subject']
            obj = triple['object']
            
            # Add subject
            if subject not in entity_info:
                entity_info[subject] = {
                    "mentions": 0,
                    "as_subject": 0,
                    "as_object": 0,
                    "relations": set(),
                    "sources": set()
                }
            
            entity_info[subject]["mentions"] += 1
            entity_info[subject]["as_subject"] += 1
            entity_info[subject]["relations"].add(triple['relation'])
            
            if 'source_url' in triple:
                entity_info[subject]["sources"].add(triple['source_url'])
            
            # Add object
            if obj not in entity_info:
                entity_info[obj] = {
                    "mentions": 0,
                    "as_subject": 0,
                    "as_object": 0,
                    "relations": set(),
                    "sources": set()
                }
            
            entity_info[obj]["mentions"] += 1
            entity_info[obj]["as_object"] += 1
            entity_info[obj]["relations"].add(triple['relation'])
            
            if 'source_url' in triple:
                entity_info[obj]["sources"].add(triple['source_url'])
        
        # Create nodes
        nodes = []
        
        for entity, info in entity_info.items():
            # Generate unique ID
            node_id = self._generate_node_id(entity)
            
            # Classify entity type
            entity_type = self._classify_entity_type(entity, info)
            
            # Calculate importance score
            importance = self._calculate_importance(info)
            
            # Build node
            node = {
                "id": node_id,
                "label": entity,
                "type": entity_type,
                "properties": {
                    "mentions": info["mentions"],
                    "as_subject": info["as_subject"],
                    "as_object": info["as_object"],
                    "importance": importance,
                    "source_count": len(info["sources"])
                }
            }
            
            nodes.append(node)
        
        return nodes
    
    
    def _build_edges(self, triples: List[Dict]) -> List[Dict]:
        """
        Create edges from triples.
        
        Each triple becomes an edge with:
        - source: subject node ID
        - target: object node ID
        - relation: relationship type
        - properties: confidence, source, etc.
        """
        edges = []
        
        for triple in triples:
            # Generate node IDs
            source_id = self._generate_node_id(triple['subject'])
            target_id = self._generate_node_id(triple['object'])
            
            # Build edge
            edge = {
                "source": source_id,
                "target": target_id,
                "relation": triple['relation'],
                "properties": {
                    "confidence": triple.get('confidence', 0.8),
                    "source_url": triple.get('source_url', ''),
                    "source_title": triple.get('source_title', ''),
                    "method": triple.get('method', 'unknown')
                }
            }
            
            # Add original forms if entity was resolved
            if 'subject_original' in triple:
                edge['properties']['subject_original'] = triple['subject_original']
            if 'object_original' in triple:
                edge['properties']['object_original'] = triple['object_original']
            
            edges.append(edge)
        
        return edges
    
    
    def _generate_node_id(self, entity: str) -> str:
        """
        Generate unique node ID from entity name.
        
        Uses hash to create stable, unique IDs.
        
        Example: "Messi" → "node_a3f5c9e8"
        """
        # Normalize entity
        normalized = entity.lower().strip().replace(' ', '_')
        
        # Hash for uniqueness
        hash_object = hashlib.md5(normalized.encode())
        hash_hex = hash_object.hexdigest()[:8]
        
        return f"node_{hash_hex}"
    
    
    def _classify_entity_type(self, entity: str, info: Dict) -> str:
        """
        Classify entity type using rules.
        
        Types: Person, Organization, Technology, Location, Concept, Other
        """
        entity_lower = entity.lower()
        
        # Rule-based classification
        for entity_type, keywords in self.entity_types.items():
            for keyword in keywords:
                if keyword in entity_lower:
                    return entity_type
        
        # Check relations for hints
        relations = info.get('relations', set())
        
        if any(rel in ['works_at', 'employed_by', 'created_by'] for rel in relations):
            return "Person"
        
        if any(rel in ['located_in', 'founded_in', 'headquartered_in'] for rel in relations):
            return "Organization"
        
        if any(rel in ['developed', 'invented', 'used_for'] for rel in relations):
            return "Technology"
        
        # Default
        return "Concept"
    
    
    def _load_entity_type_rules(self) -> Dict[str, List[str]]:
        """
        Load entity type classification rules.
        
        Returns dict: {entity_type: [keywords]}
        """
        return {
            "Person": ["researcher", "scientist", "professor", "dr.", "mr.", "ms."],
            "Organization": ["inc.", "corp.", "corporation", "company", "university", 
                           "institute", "lab", "laboratory", "ibm", "google", "microsoft"],
            "Technology": ["computer", "algorithm", "software", "hardware", "system", 
                         "platform", "tool", "framework", "quantum", "ai", "ml"],
            "Location": ["city", "country", "state", "region", "usa", "india", "china"],
            "Concept": ["theory", "principle", "concept", "idea", "method", "approach"],
        }
    
    
    def _calculate_importance(self, info: Dict) -> float:
        """
        Calculate entity importance score (0-1).
        
        Based on:
        - Number of mentions
        - Number of sources
        - Number of relations
        """
        mentions = info.get("mentions", 0)
        sources = len(info.get("sources", set()))
        relations = len(info.get("relations", set()))
        
        # Normalize (simple formula)
        mention_score = min(mentions / 10, 1.0)  # Cap at 10 mentions
        source_score = min(sources / 5, 1.0)     # Cap at 5 sources
        relation_score = min(relations / 5, 1.0) # Cap at 5 relations
        
        # Weighted average
        importance = (
            0.4 * mention_score +
            0.3 * source_score +
            0.3 * relation_score
        )
        
        return round(importance, 2)
    
    
    def _build_metadata(self, nodes: List[Dict], edges: List[Dict], 
                       triples: List[Dict]) -> Dict:
        """
        Build graph metadata and statistics.
        
        Returns metadata about the graph.
        """
        # Count node types
        node_type_counts = defaultdict(int)
        for node in nodes:
            node_type_counts[node['type']] += 1
        
        # Count relation types
        relation_counts = defaultdict(int)
        for edge in edges:
            relation_counts[edge['relation']] += 1
        
        # Source statistics
        sources = set()
        for triple in triples:
            if 'source_url' in triple and triple['source_url']:
                sources.add(triple['source_url'])
        
        # Calculate graph density
        num_nodes = len(nodes)
        num_edges = len(edges)
        max_possible_edges = num_nodes * (num_nodes - 1)
        density = num_edges / max_possible_edges if max_possible_edges > 0 else 0
        
        # Build metadata
        metadata = {
            "statistics": {
                "total_nodes": num_nodes,
                "total_edges": num_edges,
                "total_triples": len(triples),
                "graph_density": round(density, 4),
                "avg_degree": round(2 * num_edges / num_nodes, 2) if num_nodes > 0 else 0
            },
            "node_types": dict(node_type_counts),
            "relation_types": dict(relation_counts),
            "sources": {
                "count": len(sources),
                "urls": list(sources)
            }
        }
        
        return metadata
    
    
    def export_to_format(self, graph: Dict, format: str = "json") -> str:
        """
        Export graph to different formats.
        
        Args:
            graph: Knowledge graph
            format: "json", "cypher" (Neo4j), or "gexf" (Gephi)
            
        Returns:
            Formatted string
        """
        if format == "json":
            import json
            return json.dumps(graph, indent=2)
        
        elif format == "cypher":
            return self._export_to_cypher(graph)
        
        elif format == "gexf":
            return self._export_to_gexf(graph)
        
        else:
            raise ValueError(f"Unknown format: {format}")
    
    
    def _export_to_cypher(self, graph: Dict) -> str:
        """Export to Cypher (Neo4j) format."""
        cypher = []
        
        # Create nodes
        cypher.append("// Create Nodes")
        for node in graph['nodes']:
            props = ', '.join([f"{k}: {repr(v)}" for k, v in node['properties'].items()])
            cypher.append(
                f"CREATE (:{node['type']} {{id: '{node['id']}', label: '{node['label']}', {props}}})"
            )
        
        # Create relationships
        cypher.append("\n// Create Relationships")
        for edge in graph['edges']:
            cypher.append(
                f"MATCH (a {{id: '{edge['source']}'}}), (b {{id: '{edge['target']}'}}) "
                f"CREATE (a)-[:{edge['relation'].upper()}]->(b)"
            )
        
        return '\n'.join(cypher)
    