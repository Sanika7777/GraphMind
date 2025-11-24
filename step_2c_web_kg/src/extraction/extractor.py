"""
Main extraction orchestrator
"""

import asyncio
import time
from typing import List
from concurrent.futures import ProcessPoolExecutor
import logging

from ..models.content import Passage, PassageCollection
from ..models.extraction import ExtractionResults, PassageExtraction
from .ner import NERExtractor, DomainNERExtractor
from .re import RelationExtractor
from .llm_fallback import LLMExtractor
from .triple_builder import TripleBuilder, PassageExtractionBuilder

logger = logging.getLogger(__name__)


class ExtractionOrchestrator:
    """
    Orchestrates NER, RE, and triple building across passages.
    Supports hybrid extraction with LLM fallback.
    """
    
    def __init__(self, config: dict):
        """
        Initialize extraction orchestrator.
        
        Args:
            config: Configuration dict with NER, RE, and LLM settings
        """
        self.config = config
        
        # Initialize extractors
        self.ner_extractor = NERExtractor(config.get('ner', {}))
        self.domain_ner_extractor = DomainNERExtractor(config.get('ner', {}))
        self.relation_extractor = RelationExtractor(config.get('re', {}))
        self.llm_extractor = LLMExtractor(config.get('llm', {}))
        self.triple_builder = TripleBuilder()
        
        logger.info("ExtractionOrchestrator initialized")
    
    async def extract_from_passages(
        self,
        passage_collection: PassageCollection
    ) -> ExtractionResults:
        """
        Extract entities, relations, and triples from all passages.
        
        Args:
            passage_collection: Collection of passages
        
        Returns:
            ExtractionResults with all extractions
        """
        logger.info(f"Starting extraction from {len(passage_collection.passages)} passages")
        
        # Extract from each passage concurrently
        tasks = [
            self._extract_from_passage(passage)
            for passage in passage_collection.passages
        ]
        
        passage_extractions = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter out exceptions
        valid_extractions = []
        for extraction in passage_extractions:
            if isinstance(extraction, Exception):
                logger.error(f"Extraction failed: {extraction}")
            elif extraction:
                valid_extractions.append(extraction)
        
        # Build ExtractionResults
        results = self._build_extraction_results(
            passage_collection.session_id,
            valid_extractions
        )
        
        logger.info(
            f"Extraction complete: {results.total_entities_extracted} entities, "
            f"{results.total_relations_extracted} relations, "
            f"{results.total_triples_extracted} triples"
        )
        
        return results
    
    async def _extract_from_passage(self, passage: Passage) -> PassageExtraction:
        """
        Extract from a single passage.
        
        Args:
            passage: Passage to extract from
        
        Returns:
            PassageExtraction object
        """
        start_time = time.time()
        
        # Step 1: Extract entities (NER)
        entities = await asyncio.to_thread(
            self.ner_extractor.extract_entities, passage
        )
        
        # Add domain-specific entities
        domain_entities = await asyncio.to_thread(
            self.domain_ner_extractor.extract_entities, passage
        )
        entities.extend(domain_entities)
        
        # Step 2: Extract relations (RE)
        relations = await asyncio.to_thread(
            self.relation_extractor.extract_relations, passage, entities
        )
        
        # Step 3: Build triples
        triples = await asyncio.to_thread(
            self.triple_builder.build_triples, passage, entities, relations
        )
        
        # Step 4: LLM fallback if low coverage
        if self.llm_extractor.enabled and len(triples) < 3:
            logger.debug(f"Low triple count for {passage.passage_id}, using LLM fallback")
            llm_triples = await self.llm_extractor.extract_triples(passage)
            triples.extend(llm_triples)
        
        extraction_time_ms = int((time.time() - start_time) * 1000)
        
        # Build PassageExtraction
        extraction = PassageExtractionBuilder.build(
            passage=passage,
            entities=entities,
            relations=relations,
            triples=triples,
            extraction_method='hybrid' if self.llm_extractor.enabled else 'spacy',
            extraction_time_ms=extraction_time_ms
        )
        
        logger.debug(
            f"Extracted from {passage.passage_id}: "
            f"{len(entities)} entities, {len(relations)} relations, {len(triples)} triples "
            f"in {extraction_time_ms}ms"
        )
        
        return extraction

    def _build_extraction_results(
        self,
        session_id: str,
        passage_extractions: List[PassageExtraction]
    ) -> ExtractionResults:
        """
        Build ExtractionResults from passage extractions.
        
        Args:
            session_id: Session identifier
            passage_extractions: List of PassageExtraction objects
        
        Returns:
            ExtractionResults object
        """
        # Aggregate all entities, relations, and triples
        all_entities = []
        all_relations = []
        all_triples = []
        
        for extraction in passage_extractions:
            all_entities.extend(extraction.entities)
            all_relations.extend(extraction.relations)
            all_triples.extend(extraction.triples)
        
        # Count method usage
        from collections import Counter
        method_usage = Counter(
            extraction.extraction_method.value
            for extraction in passage_extractions
        )
        
        return ExtractionResults(
            session_id=session_id,
            passage_extractions=passage_extractions,
            all_entities=all_entities,
            all_relations=all_relations,
            all_triples=all_triples,
            total_passages_processed=len(passage_extractions),
            total_entities_extracted=len(all_entities),
            total_relations_extracted=len(all_relations),
            total_triples_extracted=len(all_triples),
            method_usage=dict(method_usage)
        )
