"""
Entity resolution - merges duplicate entities across passages
"""

from typing import List, Dict, Set
import logging
from difflib import SequenceMatcher

from ..models.extraction import ExtractedEntity, Triple
from ..models.web_kg import WebKGNode, NodeType

logger = logging.getLogger(__name__)


class EntityResolver:
    """
    Resolves and merges duplicate entities across passages.
    Uses string similarity and embedding similarity.
    """
    
    def __init__(self, config: dict):
        """
        Initialize entity resolver.
        
        Args:
            config: Configuration with similarity thresholds
        """
        self.config = config
        self.method = config.get('method', 'hybrid')
        self.string_threshold = config.get('string_threshold', 0.85)
        self.embedding_threshold = config.get('embedding_threshold', 0.90)
        
        # Embedding model (lazy load)
        self.embedding_model = None
        
        logger.info(
            f"EntityResolver initialized: method={self.method}, "
            f"string_threshold={self.string_threshold}"
        )
    
    def resolve_entities(
        self,
        entities: List[ExtractedEntity],
        canonical_mappings: Dict[str, str] = None
    ) -> Dict[str, List[ExtractedEntity]]:
        """
        Resolve entities to canonical forms.
        
        Args:
            entities: List of extracted entities
            canonical_mappings: Optional mappings from Step 1.3
        
        Returns:
            Dictionary mapping canonical_id -> list of entity mentions
        """
        logger.info(f"Resolving {len(entities)} entities")
        
        # Group entities by canonical form
        entity_groups = {}
        
        for entity in entities:
            # Determine canonical form
            canonical = self._get_canonical_form(entity, canonical_mappings)
            
            if canonical not in entity_groups:
                entity_groups[canonical] = []
            entity_groups[canonical].append(entity)
        
        # Merge similar canonical forms
        merged_groups = self._merge_similar_groups(entity_groups)
        
        logger.info(f"Resolved to {len(merged_groups)} unique entities")
        
        return merged_groups
    
    def _get_canonical_form(
        self,
        entity: ExtractedEntity,
        canonical_mappings: Dict[str, str] = None
    ) -> str:
        """
        Get canonical form for an entity.
        
        Args:
            entity: Extracted entity
            canonical_mappings: Optional mappings from Step 1.3
        
        Returns:
            Canonical form string
        """
        # First, check if we have a canonical mapping from Step 1.3
        if canonical_mappings and entity.text.lower() in canonical_mappings:
            return canonical_mappings[entity.text.lower()]
        
        # Use entity's canonical_form if available
        if entity.canonical_form:
            return entity.canonical_form.lower()
        
        # Fallback to normalized text
        return self._normalize_text(entity.text)
    
    def _normalize_text(self, text: str) -> str:
        """Normalize entity text for comparison"""
        # Lowercase
        normalized = text.lower()
        
        # Remove articles
        for article in ['the ', 'a ', 'an ']:
            if normalized.startswith(article):
                normalized = normalized[len(article):]
        
        # Remove trailing punctuation
        normalized = normalized.strip('.,!?;:')
        
        return normalized
    
    def _merge_similar_groups(
        self,
        entity_groups: Dict[str, List[ExtractedEntity]]
    ) -> Dict[str, List[ExtractedEntity]]:
        """
        Merge entity groups with similar canonical forms.
        
        Args:
            entity_groups: Initial entity groups
        
        Returns:
            Merged entity groups
        """
        if self.method == 'string':
            return self._merge_by_string_similarity(entity_groups)
        elif self.method == 'embedding':
            return self._merge_by_embedding_similarity(entity_groups)
        else:  # hybrid
            # First pass: string similarity
            groups = self._merge_by_string_similarity(entity_groups)
            # Second pass: embedding similarity
            return self._merge_by_embedding_similarity(groups)
    
    def _merge_by_string_similarity(
        self,
        entity_groups: Dict[str, List[ExtractedEntity]]
    ) -> Dict[str, List[ExtractedEntity]]:
        """Merge groups using string similarity (Levenshtein)"""
        canonical_forms = list(entity_groups.keys())
        merged_groups = {}
        processed = set()
        
        for i, form1 in enumerate(canonical_forms):
            if form1 in processed:
                continue
            
            # Start a new merged group
            merged_key = form1
            merged_entities = list(entity_groups[form1])
            processed.add(form1)
            
            # Find similar forms
            for j, form2 in enumerate(canonical_forms[i+1:], i+1):
                if form2 in processed:
                    continue
                
                similarity = self._string_similarity(form1, form2)
                
                if similarity >= self.string_threshold:
                    # Merge form2 into form1's group
                    merged_entities.extend(entity_groups[form2])
                    processed.add(form2)
            
            merged_groups[merged_key] = merged_entities
        
        return merged_groups
    
    def _merge_by_embedding_similarity(
        self,
        entity_groups: Dict[str, List[ExtractedEntity]]
    ) -> Dict[str, List[ExtractedEntity]]:
        """Merge groups using embedding similarity"""
        if not self.embedding_model:
            self._load_embedding_model()
        
        if not self.embedding_model:
            # Fallback to string similarity
            return entity_groups
        
        canonical_forms = list(entity_groups.keys())
        
        # Generate embeddings
        try:
            embeddings = self.embedding_model.encode(canonical_forms)
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            return entity_groups
        
        # Compute similarity matrix and merge
        merged_groups = {}
        processed = set()
        
        for i, form1 in enumerate(canonical_forms):
            if form1 in processed:
                continue
            
            merged_key = form1
            merged_entities = list(entity_groups[form1])
            processed.add(form1)
            
            # Find similar forms using embeddings
            for j, form2 in enumerate(canonical_forms[i+1:], i+1):
                if form2 in processed:
                    continue
                
                # Cosine similarity
                similarity = self._cosine_similarity(embeddings[i], embeddings[j])
                
                if similarity >= self.embedding_threshold:
                    merged_entities.extend(entity_groups[form2])
                    processed.add(form2)
            
            merged_groups[merged_key] = merged_entities
        
        return merged_groups
    
    def _string_similarity(self, str1: str, str2: str) -> float:
        """Compute string similarity (0-1)"""
        return SequenceMatcher(None, str1, str2).ratio()
    
    def _cosine_similarity(self, vec1, vec2) -> float:
        """Compute cosine similarity between vectors"""
        import numpy as np
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def _load_embedding_model(self):
        """Lazy load embedding model"""
        try:
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Loaded embedding model for entity resolution")
        except Exception as e:
            logger.warning(f"Failed to load embedding model: {e}")
            self.embedding_model = None