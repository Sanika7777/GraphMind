"""
Main coverage assessor - evaluates entity and intent coverage
"""

from typing import List, Dict, Set
import logging

from ..models.inputs import Step2CInput, Entity, Intent
from ..models.extraction import ExtractionResults, ExtractedEntity
from ..models.coverage import (
    EntityCoverage, IntentCoverage, RelationCoverage, ContextCoverage,
    CoverageAssessment
)

logger = logging.getLogger(__name__)


class CoverageAssessor:
    """
    Assesses coverage of entities, intents, and relations from extraction results.
    Determines if Round 2 (gap filling) is needed.
    """
    
    def __init__(self, config: dict):
        """
        Initialize coverage assessor.
        
        Args:
            config: Configuration dict with thresholds and weights
        """
        self.config = config
        self.threshold = config.get('threshold', 0.5)
        self.entity_weight = config.get('entity_coverage_weight', 0.6)
        self.intent_weight = config.get('intent_coverage_weight', 0.4)
        
        logger.info(
            f"CoverageAssessor initialized: threshold={self.threshold}, "
            f"entity_weight={self.entity_weight}, intent_weight={self.intent_weight}"
        )
    
    def assess_coverage(
        self,
        step2c_input: Step2CInput,
        extraction_results: ExtractionResults
    ) -> CoverageAssessment:
        """
        Assess coverage after Round 1 extraction.
        
        Args:
            step2c_input: Input from previous steps (contains expected entities/intents)
            extraction_results: Extraction results from Round 1
        
        Returns:
            CoverageAssessment with coverage scores and gap detection
        """
        logger.info("Assessing coverage after Round 1")
        
        assessment = CoverageAssessment(
            session_id=step2c_input.get_session_id()
        )
        
        # 1. Assess entity coverage
        assessment.entity_coverages = self._assess_entity_coverage(
            step2c_input.query_entities.entities,
            extraction_results.all_entities
        )
        
        assessment.total_entities = len(step2c_input.query_entities.entities)
        assessment.covered_entities = sum(
            1 for ec in assessment.entity_coverages if not ec.is_gap
        )
        assessment.entity_coverage_score = (
            assessment.covered_entities / assessment.total_entities
            if assessment.total_entities > 0 else 1.0
        )
        
        # 2. Assess intent coverage
        assessment.intent_coverages = self._assess_intent_coverage(
            step2c_input.query_entities.intents,
            extraction_results
        )
        
        assessment.total_intents = len(step2c_input.query_entities.intents)
        assessment.covered_intents = sum(
            1 for ic in assessment.intent_coverages if ic.is_covered
        )
        assessment.intent_coverage_score = (
            assessment.covered_intents / assessment.total_intents
            if assessment.total_intents > 0 else 1.0
        )
        
        # 3. Assess relation coverage
        assessment.relation_coverages = self._assess_relation_coverage(
            step2c_input.query_entities.relations,
            extraction_results.all_triples
        )
        
        assessment.total_relations = len(step2c_input.query_entities.relations)
        assessment.covered_relations = sum(
            1 for rc in assessment.relation_coverages if rc.found
        )
        assessment.relation_coverage_score = (
            assessment.covered_relations / assessment.total_relations
            if assessment.total_relations > 0 else 1.0
        )
        
        # 4. Compute overall coverage
        assessment.compute_overall_coverage(
            entity_weight=self.entity_weight,
            intent_weight=self.intent_weight
        )
        
        # 5. Detect gaps
        assessment.gap_entities = [
            ec.entity_text for ec in assessment.entity_coverages if ec.is_gap
        ]
        assessment.gap_intents = [
            ic.intent for ic in assessment.intent_coverages if ic.is_gap
        ]
        
        assessment.has_gaps = len(assessment.gap_entities) > 0 or len(assessment.gap_intents) > 0
        
        # 6. Determine if Round 2 is needed
        assessment.should_trigger_round_2(threshold=self.threshold)
        
        logger.info(
            f"Coverage assessment complete: "
            f"overall={assessment.overall_coverage_score:.2f}, "
            f"entity={assessment.entity_coverage_score:.2f}, "
            f"intent={assessment.intent_coverage_score:.2f}, "
            f"needs_round_2={assessment.needs_round_2}"
        )
        
        return assessment
    
    def _assess_entity_coverage(
        self,
        query_entities: List[Entity],
        extracted_entities: List[ExtractedEntity]
    ) -> List[EntityCoverage]:
        """
        Assess coverage for each query entity.
        
        Args:
            query_entities: Entities from original query (Step 1.1)
            extracted_entities: Entities extracted from passages
        
        Returns:
            List of EntityCoverage objects
        """
        entity_coverages = []
        
        # Build lookup of extracted entity texts (normalized)
        extracted_texts = set(
            ent.text.lower() for ent in extracted_entities
        )
        extracted_canonical = set(
            ent.canonical_form.lower() if ent.canonical_form else ent.text.lower()
            for ent in extracted_entities
        )
        
        # Build mapping: entity_text -> list of extracted entities
        entity_mentions = {}
        for extracted in extracted_entities:
            key = extracted.text.lower()
            if key not in entity_mentions:
                entity_mentions[key] = []
            entity_mentions[key].append(extracted)
        
        for query_entity in query_entities:
            entity_text_lower = query_entity.text.lower()
            
            # Check if found
            found_in_extractions = (
                entity_text_lower in extracted_texts or
                entity_text_lower in extracted_canonical
            )
            
            # Get mentions
            mentions = entity_mentions.get(entity_text_lower, [])
            
            # Build coverage object
            coverage = EntityCoverage(
                entity_id=query_entity.entity_id,
                entity_text=query_entity.text,
                entity_type=query_entity.type,
                found_in_search=True,  # Assume yes if we got to extraction
                found_in_passages=True,
                found_in_extractions=found_in_extractions,
                passage_ids=[m.passage_id for m in mentions],
                extracted_entity_ids=[m.entity_id for m in mentions],
                mention_count=len(mentions),
                avg_confidence=sum(m.confidence for m in mentions) / len(mentions) if mentions else 0.0,
                is_gap=not found_in_extractions,
                gap_reason="Entity not found in extracted content" if not found_in_extractions else None
            )
            
            entity_coverages.append(coverage)
        
        return entity_coverages
    
    def _assess_intent_coverage(
        self,
        query_intents: List[Intent],
        extraction_results: ExtractionResults
    ) -> List[IntentCoverage]:
        """
        Assess coverage for each query intent.
        
        Args:
            query_intents: Intents from original query (Step 1.1)
            extraction_results: Extraction results
        
        Returns:
            List of IntentCoverage objects
        """
        intent_coverages = []
        
        # Intent coverage heuristics
        intent_checkers = {
            'recommend': self._check_recommend_intent,
            'search': self._check_search_intent,
            'compare': self._check_compare_intent,
            'explain': self._check_explain_intent,
            'analyse': self._check_analyse_intent
        }
        
        for query_intent in query_intents:
            intent_name = query_intent.intent.lower()
            
            # Check coverage
            checker = intent_checkers.get(intent_name, self._check_generic_intent)
            is_covered, coverage_score, evidence = checker(extraction_results)
            
            coverage = IntentCoverage(
                intent=query_intent.intent,
                intent_type=query_intent.type,
                is_covered=is_covered,
                coverage_score=coverage_score,
                supporting_passages=evidence.get('passages', []),
                supporting_triples=evidence.get('triples', []),
                is_gap=not is_covered,
                gap_reason="Intent not adequately covered" if not is_covered else None
            )
            
            intent_coverages.append(coverage)
        
        return intent_coverages
    
    def _check_recommend_intent(self, extraction_results: ExtractionResults) -> tuple:
        """Check if 'recommend' intent is covered"""
        # For recommendation, we need entities and attributes
        has_entities = len(extraction_results.all_entities) >= 3
        has_relations = len(extraction_results.all_triples) >= 2
        
        is_covered = has_entities and has_relations
        coverage_score = (
            len(extraction_results.all_entities) / 10 +  # Normalize to ~10 entities
            len(extraction_results.all_triples) / 5       # Normalize to ~5 triples
        ) / 2
        coverage_score = min(coverage_score, 1.0)
        
        evidence = {
            'passages': list(set(e.passage_id for e in extraction_results.all_entities[:5])),
            'triples': [t.triple_id for t in extraction_results.all_triples[:5]]
        }
        
        return is_covered, coverage_score, evidence
    
    def _check_search_intent(self, extraction_results: ExtractionResults) -> tuple:
        """Check if 'search' intent is covered"""
        # For search, we need decent entity coverage
        has_entities = len(extraction_results.all_entities) >= 2
        
        is_covered = has_entities
        coverage_score = min(len(extraction_results.all_entities) / 5, 1.0)
        
        evidence = {
            'passages': list(set(e.passage_id for e in extraction_results.all_entities[:3])),
            'triples': []
        }
        
        return is_covered, coverage_score, evidence
    
    def _check_compare_intent(self, extraction_results: ExtractionResults) -> tuple:
        """Check if 'compare' intent is covered"""
        # For comparison, we need multiple entities and comparative relations
        has_multiple_entities = len(set(e.text for e in extraction_results.all_entities)) >= 2
        
        # Look for comparative relations
        comparative_relations = [
            t for t in extraction_results.all_triples
            if any(keyword in t.relation.lower() for keyword in ['vs', 'versus', 'compare', 'better', 'worse'])
        ]
        
        is_covered = has_multiple_entities and len(comparative_relations) > 0
        coverage_score = (
            (1.0 if has_multiple_entities else 0.5) +
            min(len(comparative_relations) / 2, 1.0)
        ) / 2
        
        evidence = {
            'passages': list(set(e.passage_id for e in extraction_results.all_entities[:5])),
            'triples': [t.triple_id for t in comparative_relations[:3]]
        }
        
        return is_covered, coverage_score, evidence
    
    def _check_explain_intent(self, extraction_results: ExtractionResults) -> tuple:
        """Check if 'explain' intent is covered"""
        # For explanation, we need causal or descriptive relations
        explanatory_relations = [
            t for t in extraction_results.all_triples
            if t.relation in ['CAUSES', 'INCREASES', 'DECREASES', 'TREATS', 'PART_OF']
        ]
        
        is_covered = len(explanatory_relations) >= 2
        coverage_score = min(len(explanatory_relations) / 4, 1.0)
        
        evidence = {
            'passages': list(set(t.passage_id for t in explanatory_relations[:3])),
            'triples': [t.triple_id for t in explanatory_relations[:5]]
        }
        
        return is_covered, coverage_score, evidence
    
    def _check_analyse_intent(self, extraction_results: ExtractionResults) -> tuple:
        """Check if 'analyse' intent is covered"""
        # For analysis, we need comprehensive entity and relation coverage
        has_entities = len(extraction_results.all_entities) >= 5
        has_triples = len(extraction_results.all_triples) >= 3
        
        is_covered = has_entities and has_triples
        coverage_score = (
            min(len(extraction_results.all_entities) / 10, 1.0) +
            min(len(extraction_results.all_triples) / 6, 1.0)
        ) / 2
        
        evidence = {
            'passages': list(set(e.passage_id for e in extraction_results.all_entities[:5])),
            'triples': [t.triple_id for t in extraction_results.all_triples[:5]]
        }
        
        return is_covered, coverage_score, evidence
    
    def _check_generic_intent(self, extraction_results: ExtractionResults) -> tuple:
        """Generic intent coverage check"""
        has_content = len(extraction_results.all_entities) >= 2
        
        is_covered = has_content
        coverage_score = min(len(extraction_results.all_entities) / 5, 1.0)
        
        evidence = {
            'passages': list(set(e.passage_id for e in extraction_results.all_entities[:3])),
            'triples': [t.triple_id for t in extraction_results.all_triples[:3]]
        }
        
        return is_covered, coverage_score, evidence
    
    def _assess_relation_coverage(
        self,
        query_relations: List,
        extracted_triples: List
    ) -> List[RelationCoverage]:
        """
        Assess coverage for expected relations from query.
        
        Args:
            query_relations: Relations from Step 1.1
            extracted_triples: Extracted triples
        
        Returns:
            List of RelationCoverage objects
        """
        relation_coverages = []
        
        # Build mapping of extracted triples by relation type
        triples_by_relation = {}
        for triple in extracted_triples:
            rel = triple.relation
            if rel not in triples_by_relation:
                triples_by_relation[rel] = []
            triples_by_relation[rel].append(triple)
        
        for query_relation in query_relations:
            # Try to find matching triples
            matching_triples = triples_by_relation.get(query_relation.predicate, [])
            
            # Check if subject and object entities match
            exact_matches = []
            for triple in matching_triples:
                # Simplified matching (case-insensitive text comparison)
                # In production, you'd use canonical IDs from Step 1.3
                if (query_relation.subject.lower() in triple.head.lower() and
                    query_relation.object.lower() in triple.tail.lower()):
                    exact_matches.append(triple)
            
            found = len(exact_matches) > 0
            
            coverage = RelationCoverage(
                relation_id=query_relation.relation_id,
                subject_entity_id=query_relation.subject,
                predicate=query_relation.predicate,
                object_entity_id=query_relation.object,
                found=found,
                extracted_triple_ids=[t.triple_id for t in exact_matches],
                support_count=len(exact_matches),
                avg_confidence=sum(t.confidence for t in exact_matches) / len(exact_matches) if exact_matches else 0.0
            )
            
            relation_coverages.append(coverage)
        
        return relation_coverages