"""
Main Web-KG builder - orchestrates graph construction
"""

from typing import Dict, List
from datetime import datetime
import logging

from ..models.inputs import Step2CInput
from ..models.extraction import ExtractionResults
from ..models.content import PassageCollection
from ..models.web_kg import WebKG, WebKGMetadata
from .resolver import EntityResolver
from .nodes import NodeBuilder
from .edges import EdgeBuilder

logger = logging.getLogger(__name__)


class WebKGBuilder:
    """
    Builds the complete Web Knowledge Graph from extraction results.
    """
    
    def __init__(self, config: dict):
        """
        Initialize Web-KG builder.
        
        Args:
            config: Configuration dict for resolver, node, and edge builders
        """
        self.config = config
        
        # Initialize components
        self.entity_resolver = EntityResolver(config.get('entity_resolution', {}))
        self.node_builder = NodeBuilder()
        self.edge_builder = EdgeBuilder(config)
        
        logger.info("WebKGBuilder initialized")
    
    def build_graph(
        self,
        step2c_input: Step2CInput,
        extraction_results: ExtractionResults,
        passage_collection: PassageCollection,
        coverage_assessment = None
    ) -> WebKG:
        """
        Build Web Knowledge Graph from extraction results.
        
        Args:
            step2c_input: Input from previous steps
            extraction_results: Extraction results (entities, relations, triples)
            passage_collection: Passage collection for metadata
            coverage_assessment: Optional coverage assessment
        
        Returns:
            WebKG object
        """
        logger.info("=" * 70)
        logger.info("Building Web Knowledge Graph")
        logger.info("=" * 70)
        
        start_time = datetime.utcnow()
        
        # Get canonical mappings from Step 1.3
        canonical_mappings = self._build_canonical_mappings(step2c_input)
        
        # Get passage metadata
        passage_metadata = self._build_passage_metadata(passage_collection)
        
        # Step 1: Resolve entities
        logger.info("Step 1: Resolving entities...")
        resolved_entities = self.entity_resolver.resolve_entities(
            extraction_results.all_entities,
            canonical_mappings
        )
        
        # Step 2: Build nodes
        logger.info("Step 2: Building nodes...")
        nodes = self.node_builder.build_nodes(resolved_entities, canonical_mappings)
        
        # Add provenance to nodes
        self.node_builder.add_provenance_to_nodes(nodes, passage_metadata)
        
        # Step 3: Build node lookup (for edge creation)
        node_lookup = self._build_node_lookup(nodes)
        
        # Step 4: Build edges
        logger.info("Step 3: Building edges...")
        edges = self.edge_builder.build_edges(
            extraction_results.all_triples,
            node_lookup,
            passage_metadata
        )
        
        # Step 5: Create Web-KG
        logger.info("Step 4: Assembling Web-KG...")
        web_kg = WebKG(session_id=step2c_input.get_session_id())
        
        # Add all nodes
        for node in nodes.values():
            web_kg.add_node(node)
        
        # Add all edges
        for edge in edges.values():
            web_kg.add_edge(edge)
        
        # Step 6: Build metadata
        end_time = datetime.utcnow()
        web_kg.metadata = self._build_metadata(
            step2c_input,
            web_kg,
            coverage_assessment,
            start_time,
            end_time
        )
        
        # Step 7: Compute statistics
        web_kg.compute_statistics()
        
        logger.info("=" * 70)
        logger.info(f"Web-KG construction complete:")
        logger.info(f"  Nodes: {web_kg.metadata.total_nodes}")
        logger.info(f"  Edges: {web_kg.metadata.total_edges}")
        logger.info(f"  Unique domains: {len(web_kg.metadata.unique_domains)}")
        logger.info(f"  Unique URLs: {len(web_kg.metadata.unique_urls)}")
        logger.info(f"  Duration: {web_kg.metadata.construction_duration_seconds:.2f}s")
        logger.info("=" * 70)
        
        return web_kg
    
    def _build_canonical_mappings(self, step2c_input: Step2CInput) -> Dict[str, str]:
        """Build canonical mappings from Step 1.3"""
        mappings = {}
        for mapping in step2c_input.canonical_mappings.mappings:
            key = mapping.query_text.lower()
            value = mapping.canonical_id or mapping.canonical_form
            mappings[key] = value
        return mappings
    
    def _build_passage_metadata(
        self,
        passage_collection: PassageCollection
    ) -> Dict[str, Dict]:
        """Build passage metadata lookup"""
        metadata = {}
        for passage in passage_collection.passages:
            metadata[passage.passage_id] = {
                'url': passage.url,
                'domain': passage.domain,
                'title': passage.title,
                'author': passage.author,
                'publish_date': passage.publish_date,
                'passage_index': passage.passage_index,
                'authority_score': passage.provenance.get('authority_score', 0.5),
                'recency_score': passage.provenance.get('recency_score', 0.5)
            }
        return metadata
    
    def _build_node_lookup(self, nodes: Dict[str, 'WebKGNode']) -> Dict[str, str]:
        """Build lookup from canonical_form to node_id"""
        lookup = {}
        for node_id, node in nodes.items():
            # Add canonical form
            lookup[node.canonical_form.lower()] = node_id
            
            # Add aliases
            for alias in node.aliases:
                lookup[alias.lower()] = node_id
        return lookup
    
    def _build_metadata(
        self,
        step2c_input: Step2CInput,
        web_kg: WebKG,
        coverage_assessment,
        start_time: datetime,
        end_time: datetime
    ) -> WebKGMetadata:
        """Build Web-KG metadata"""
        metadata = WebKGMetadata(
            session_id=step2c_input.get_session_id(),
            construction_started_at=start_time,
            construction_completed_at=end_time,
            construction_duration_seconds=(end_time - start_time).total_seconds()
        )
        
        # Add coverage info if available
        if coverage_assessment:
            metadata.coverage_score = coverage_assessment.overall_coverage_score
            metadata.entity_coverage_score = coverage_assessment.entity_coverage_score
            metadata.intent_coverage_score = coverage_assessment.intent_coverage_score
            metadata.search_rounds = 2 if coverage_assessment.needs_round_2 else 1
        
        return metadata