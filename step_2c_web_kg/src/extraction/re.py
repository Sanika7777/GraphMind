"""
Relation Extraction (RE) component
"""

import spacy
from typing import List, Optional, Tuple
import logging

from ..models.content import Passage
from ..models.extraction import ExtractedEntity, ExtractedRelation, ExtractionMethod

logger = logging.getLogger(__name__)


class RelationExtractor:
    """
    Relation extraction using dependency parsing and patterns.
    """
    
    def __init__(self, config: dict):
        """
        Initialize relation extractor.
        
        Args:
            config: Configuration dict with relation types and patterns
        """
        self.config = config
        self.method = config.get('method', 'hybrid')
        self.relation_types = set(config.get('relation_types', [
            'LOCATED_IN', 'PART_OF', 'CAUSES', 'INCREASES', 'DECREASES',
            'TREATS', 'REVIEWS', 'SELLS', 'EMPLOYS'
        ]))
        
        # Load spaCy for dependency parsing
        try:
            self.nlp = spacy.load('en_core_web_trf')
        except:
            self.nlp = spacy.load('en_core_web_sm')
        
        # Relation patterns (verb/phrase -> relation type)
        self.relation_patterns = self._build_relation_patterns()
        
        self.relation_counter = 0
        
        logger.info(f"RelationExtractor initialized with method: {self.method}")
    
    def extract_relations(
        self,
        passage: Passage,
        entities: List[ExtractedEntity]
    ) -> List[ExtractedRelation]:
        """
        Extract relations between entities in a passage.
        
        Args:
            passage: Source passage
            entities: Entities extracted from the passage
        
        Returns:
            List of ExtractedRelation objects
        """
        if len(entities) < 2:
            return []
        
        relations = []
        
        # Process text with spaCy
        doc = self.nlp(passage.text)
        
        # For each pair of entities in same sentence
        for i, ent1 in enumerate(entities):
            for ent2 in entities[i+1:]:
                # Check if entities are in same sentence
                if self._in_same_sentence(ent1, ent2, doc):
                    relation = self._extract_relation_between(
                        ent1, ent2, passage, doc
                    )
                    if relation:
                        relations.append(relation)
        
        logger.debug(f"Extracted {len(relations)} relations from passage {passage.passage_id}")
        return relations
    
    def _in_same_sentence(
        self,
        ent1: ExtractedEntity,
        ent2: ExtractedEntity,
        doc
    ) -> bool:
        """Check if two entities are in the same sentence"""
        for sent in doc.sents:
            if (ent1.start_char >= sent.start_char and ent1.end_char <= sent.end_char and
                ent2.start_char >= sent.start_char and ent2.end_char <= sent.end_char):
                return True
        return False
    
    def _extract_relation_between(
        self,
        ent1: ExtractedEntity,
        ent2: ExtractedEntity,
        passage: Passage,
        doc
    ) -> Optional[ExtractedRelation]:
        """
        Extract relation between two entities.
        
        Args:
            ent1: First entity
            ent2: Second entity
            passage: Source passage
            doc: spaCy Doc object
        
        Returns:
            ExtractedRelation or None
        """
        # Get text between entities
        start = min(ent1.end_char, ent2.end_char)
        end = max(ent1.start_char, ent2.start_char)
        
        if end > start:
            between_text = passage.text[start:end].lower()
        else:
            # Entities overlap or wrong order
            return None
        
        # Match relation patterns
        for pattern, relation_type in self.relation_patterns.items():
            if pattern in between_text:
                # Determine subject and object based on entity order
                if ent1.start_char < ent2.start_char:
                    subject, obj = ent1, ent2
                else:
                    subject, obj = ent2, ent1
                
                # Get context sentence
                context = self._get_sentence_containing_entities(subject, obj, doc)
                
                relation_id = self._generate_relation_id(passage.passage_id)
                
                return ExtractedRelation(
                    relation_id=relation_id,
                    passage_id=passage.passage_id,
                    subject_entity_id=subject.entity_id,
                    predicate=relation_type,
                    object_entity_id=obj.entity_id,
                    confidence=0.8,
                    method=ExtractionMethod.PRETRAINED,
                    evidence_text=between_text,
                    context_sentence=context
                )
        
        # Try dependency parsing for more complex relations
        relation = self._extract_via_dependencies(ent1, ent2, passage, doc)
        if relation:
            return relation
        
        return None
    
    def _extract_via_dependencies(
        self,
        ent1: ExtractedEntity,
        ent2: ExtractedEntity,
        passage: Passage,
        doc
    ) -> Optional[ExtractedRelation]:
        """Extract relation using dependency parsing"""
        # This is a simplified version
        # Production systems would use more sophisticated dependency patterns
        
        # Find tokens for entities
        ent1_tokens = [token for token in doc if token.idx >= ent1.start_char and token.idx < ent1.end_char]
        ent2_tokens = [token for token in doc if token.idx >= ent2.start_char and token.idx < ent2.end_char]
        
        if not ent1_tokens or not ent2_tokens:
            return None
        
        # Get heads of entity spans
        ent1_head = ent1_tokens[0].head
        ent2_head = ent2_tokens[0].head
        
        # Check for common patterns
        # Pattern: ent1 -> verb -> ent2
        if ent1_head == ent2_head and ent1_head.pos_ == 'VERB':
            verb = ent1_head.lemma_
            
            # Map verb to relation type
            relation_type = self._map_verb_to_relation(verb)
            if relation_type:
                relation_id = self._generate_relation_id(passage.passage_id)
                context = self._get_sentence_containing_entities(ent1, ent2, doc)
                
                return ExtractedRelation(
                    relation_id=relation_id,
                    passage_id=passage.passage_id,
                    subject_entity_id=ent1.entity_id,
                    predicate=relation_type,
                    object_entity_id=ent2.entity_id,
                    confidence=0.7,
                    method=ExtractionMethod.PRETRAINED,
                    evidence_text=verb,
                    context_sentence=context
                )
        
        return None
    
    def _build_relation_patterns(self) -> dict:
        """Build mapping of text patterns to relation types"""
        return {
            # Location relations
            ' in ': 'LOCATED_IN',
            ' at ': 'LOCATED_IN',
            ' located in ': 'LOCATED_IN',
            ' based in ': 'LOCATED_IN',
            
            # Part-of relations
            ' part of ': 'PART_OF',
            ' belongs to ': 'PART_OF',
            ' component of ': 'PART_OF',
            
            # Causal relations
            ' causes ': 'CAUSES',
            ' leads to ': 'CAUSES',
            ' results in ': 'CAUSES',
            
            # Change relations
            ' increases ': 'INCREASES',
            ' boosts ': 'INCREASES',
            ' enhances ': 'INCREASES',
            ' improves ': 'INCREASES',
            ' decreases ': 'DECREASES',
            ' reduces ': 'DECREASES',
            ' lowers ': 'DECREASES',
            
            # Medical relations
            ' treats ': 'TREATS',
            ' cures ': 'TREATS',
            
            # Business relations
            ' sells ': 'SELLS',
            ' offers ': 'SELLS',
            ' provides ': 'SELLS',
            ' employs ': 'EMPLOYS',
            ' hires ': 'EMPLOYS',
        }
    
    def _map_verb_to_relation(self, verb: str) -> Optional[str]:
        """Map verb lemma to relation type"""
        verb_mappings = {
            'locate': 'LOCATED_IN',
            'cause': 'CAUSES',
            'increase': 'INCREASES',
            'decrease': 'DECREASES',
            'treat': 'TREATS',
            'sell': 'SELLS',
            'employ': 'EMPLOYS',
            'review': 'REVIEWS',
        }
        return verb_mappings.get(verb)
    
    def _get_sentence_containing_entities(
        self,
        ent1: ExtractedEntity,
        ent2: ExtractedEntity,
        doc
    ) -> str:
        """Get sentence containing both entities"""
        for sent in doc.sents:
            if (ent1.start_char >= sent.start_char and ent1.end_char <= sent.end_char and
                ent2.start_char >= sent.start_char and ent2.end_char <= sent.end_char):
                return sent.text.strip()
        return ""
    
    def _generate_relation_id(self, passage_id: str) -> str:
        """Generate unique relation ID"""
        self.relation_counter += 1
        return f"{passage_id}_rel{self.relation_counter}"