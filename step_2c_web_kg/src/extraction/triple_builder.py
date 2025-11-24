"""
Triple builder - combines entities and relations into complete triples
"""

from typing import List, Dict
from datetime import datetime
import logging

from ..models.content import Passage
from ..models.extraction import (
    ExtractedEntity, ExtractedRelation, Triple, PassageExtraction
)

logger = logging.getLogger(__name__)


class TripleBuilder:
    """
    Builds complete triples from extracted entities and relations.
    """
    
    def __init__(self):
        """Initialize triple builder"""
        self.triple_counter = 0
    
    def build_triples(
        self,
        passage: Passage,
        entities: List[ExtractedEntity],
        relations: List[ExtractedRelation]
    ) -> List[Triple]:
        """
        Build triples from entities and relations.
        
        Args:
            passage: Source passage
            entities: Extracted entities
            relations: Extracted relations
        
        Returns:
            List of Triple objects
        """
        triples = []
        
        # Create entity lookup
        entity_map = {ent.entity_id: ent for ent in entities}
        
        # Build triple for each relation
        for relation in relations:
            subject_entity = entity_map.get(relation.subject_entity_id)
            object_entity = entity_map.get(relation.object_entity_id)
            
            if not subject_entity or not object_entity:
                logger.warning(
                    f"Missing entities for relation {relation.relation_id}: "
                    f"subject={relation.subject_entity_id}, object={relation.object_entity_id}"
                )
                continue
            
            triple = self._create_triple(
                passage=passage,
                subject=subject_entity,
                relation=relation,
                obj=object_entity
            )
            
            triples.append(triple)
        
        logger.debug(f"Built {len(triples)} triples from {len(relations)} relations")
        return triples
    
    def _create_triple(
        self,
        passage: Passage,
        subject: ExtractedEntity,
        relation: ExtractedRelation,
        obj: ExtractedEntity
    ) -> Triple:
        """
        Create a Triple object from components.
        
        Args:
            passage: Source passage
            subject: Subject entity
            relation: Relation
            obj: Object entity
        
        Returns:
            Triple object
        """
        self.triple_counter += 1
        triple_id = f"{passage.passage_id}_triple{self.triple_counter}"
        
        # Use canonical forms if available
        head = subject.canonical_form or subject.text
        tail = obj.canonical_form or obj.text
        
        # Calculate character span (from start of subject to end of object)
        char_span = (
            min(subject.start_char, obj.start_char),
            max(subject.end_char, obj.end_char)
        )
        
        return Triple(
            triple_id=triple_id,
            head=head,
            relation=relation.predicate,
            tail=tail,
            head_entity_id=subject.entity_id,
            relation_id=relation.relation_id,
            tail_entity_id=obj.entity_id,
            confidence=relation.confidence,
            passage_id=passage.passage_id,
            url=passage.url,
            evidence_text=relation.evidence_text,
            context=relation.context_sentence,
            title=passage.title,
            author=passage.author,
            publish_date=passage.publish_date,
            domain=passage.domain,
            passage_index=passage.passage_index,
            char_span=char_span
        )


class PassageExtractionBuilder:
    """
    Builds complete PassageExtraction objects from extraction results.
    """
    
    @staticmethod
    def build(
        passage: Passage,
        entities: List[ExtractedEntity],
        relations: List[ExtractedRelation],
        triples: List[Triple],
        extraction_method: str,
        extraction_time_ms: int
    ) -> PassageExtraction:
        """
        Build PassageExtraction object.
        
        Args:
            passage: Source passage
            entities: Extracted entities
            relations: Extracted relations
            triples: Built triples
            extraction_method: Method used
            extraction_time_ms: Time taken
        
        Returns:
            PassageExtraction object
        """
        from ..models.extraction import ExtractionMethod
        
        # Determine extraction method enum
        if extraction_method == 'hybrid':
            method = ExtractionMethod.HYBRID
        elif extraction_method == 'llm':
            method = ExtractionMethod.LLM
        else:
            method = ExtractionMethod.SPACY
        
        # Compute average confidence
        all_confidences = (
            [e.confidence for e in entities] +
            [r.confidence for r in relations] +
            [t.confidence for t in triples]
        )
        avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
        
        return PassageExtraction(
            passage_id=passage.passage_id,
            entities=entities,
            relations=relations,
            triples=triples,
            extraction_method=method,
            extraction_time_ms=extraction_time_ms,
            extracted_at=datetime.utcnow(),
            num_entities=len(entities),
            num_relations=len(relations),
            num_triples=len(triples),
            avg_confidence=avg_confidence
        )