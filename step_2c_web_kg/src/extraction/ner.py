"""
Named Entity Recognition (NER) component
"""

import spacy
from typing import List, Optional
import logging

from ..models.content import Passage
from ..models.extraction import ExtractedEntity, ExtractionMethod

logger = logging.getLogger(__name__)


class NERExtractor:
    """
    Named Entity Recognition using spaCy.
    Extracts entities from passages.
    """
    
    def __init__(self, config: dict):
        """
        Initialize NER extractor.
        
        Args:
            config: Configuration dict with model name and entity types
        """
        self.config = config
        self.model_name = config.get('model', 'en_core_web_trf')
        self.confidence_threshold = config.get('confidence_threshold', 0.7)
        self.entity_types = set(config.get('entity_types', [
            'PERSON', 'ORG', 'LOCATION', 'PRODUCT', 'CONCEPT',
            'METRIC', 'DATE', 'MONEY', 'GPE', 'LOC'
        ]))
        
        # Load spaCy model
        try:
            self.nlp = spacy.load(self.model_name)
            logger.info(f"Loaded spaCy model: {self.model_name}")
        except Exception as e:
            logger.warning(f"Failed to load {self.model_name}: {e}")
            logger.info("Falling back to en_core_web_sm")
            self.nlp = spacy.load('en_core_web_sm')
        
        # Entity counter for ID generation
        self.entity_counter = 0
    
    def extract_entities(self, passage: Passage) -> List[ExtractedEntity]:
        """
        Extract entities from a passage.
        
        Args:
            passage: Passage to extract entities from
        
        Returns:
            List of ExtractedEntity objects
        """
        if not passage.text:
            return []
        
        # Process text with spaCy
        doc = self.nlp(passage.text)
        
        entities = []
        
        for ent in doc.ents:
            # Filter by entity type
            if self.entity_types and ent.label_ not in self.entity_types:
                continue
            
            # Generate entity ID
            entity_id = self._generate_entity_id(passage.passage_id)
            
            # Get context sentence
            context_sentence = self._get_context_sentence(ent, doc)
            
            # Create ExtractedEntity
            entity = ExtractedEntity(
                entity_id=entity_id,
                passage_id=passage.passage_id,
                text=ent.text,
                type=ent.label_,
                canonical_form=self._canonicalize_entity(ent.text, ent.label_),
                start_char=ent.start_char,
                end_char=ent.end_char,
                confidence=1.0,  # spaCy doesn't provide confidence scores by default
                method=ExtractionMethod.SPACY,
                context_sentence=context_sentence
            )
            
            entities.append(entity)
        
        logger.debug(f"Extracted {len(entities)} entities from passage {passage.passage_id}")
        return entities
    
    def _generate_entity_id(self, passage_id: str) -> str:
        """Generate unique entity ID"""
        self.entity_counter += 1
        return f"{passage_id}_ent{self.entity_counter}"
    
    def _get_context_sentence(self, entity, doc) -> str:
        """Get the sentence containing the entity"""
        for sent in doc.sents:
            if entity.start_char >= sent.start_char and entity.end_char <= sent.end_char:
                return sent.text.strip()
        return ""
    
    def _canonicalize_entity(self, text: str, entity_type: str) -> str:
        """
        Canonicalize entity text.
        
        Args:
            text: Entity text
            entity_type: Entity type
        
        Returns:
            Canonical form
        """
        # Basic canonicalization
        canonical = text.strip()
        
        # Remove articles for organizations
        if entity_type in ['ORG', 'ORGANIZATION']:
            canonical = canonical.replace('The ', '').replace('the ', '')
        
        # Standardize case for certain types
        if entity_type in ['PRODUCT', 'CONCEPT']:
            canonical = canonical.lower()
        
        return canonical


class DomainNERExtractor:
    """
    Domain-specific entity extraction using patterns and keywords.
    Complements spaCy NER for domain-specific concepts.
    """
    
    def __init__(self, config: dict):
        """
        Initialize domain NER extractor.
        
        Args:
            config: Configuration with domain patterns
        """
        self.config = config
        self.domain_patterns = config.get('domain_patterns', {})
        self.entity_counter = 0
    
    def extract_entities(self, passage: Passage) -> List[ExtractedEntity]:
        """
        Extract domain-specific entities from passage.
        
        Args:
            passage: Passage to extract from
        
        Returns:
            List of ExtractedEntity objects
        """
        entities = []
        text = passage.text.lower()
        
        # Match domain patterns
        for entity_type, patterns in self.domain_patterns.items():
            for pattern in patterns:
                import re
                matches = re.finditer(r'\b' + re.escape(pattern.lower()) + r'\b', text)
                
                for match in matches:
                    entity_id = self._generate_entity_id(passage.passage_id)
                    
                    entity = ExtractedEntity(
                        entity_id=entity_id,
                        passage_id=passage.passage_id,
                        text=match.group(),
                        type=entity_type,
                        canonical_form=pattern.lower(),
                        start_char=match.start(),
                        end_char=match.end(),
                        confidence=0.9,
                        method=ExtractionMethod.PRETRAINED,
                        context_sentence=""
                    )
                    
                    entities.append(entity)
        
        return entities
    
    def _generate_entity_id(self, passage_id: str) -> str:
        """Generate unique entity ID"""
        self.entity_counter += 1
        return f"{passage_id}_dom_ent{self.entity_counter}"