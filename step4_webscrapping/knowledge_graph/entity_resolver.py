"""
Entity Resolver
===============
Merges duplicate entities to prevent redundant nodes in the graph.

THE PROBLEM:
Triple 1: (IBM, developed, quantum computer)
Triple 2: (IBM Corporation, works_on, quantum computers)
Triple 3: (International Business Machines, created, Quantum Computer)

Without resolution → 3 separate "IBM" nodes and 3 "quantum computer" nodes!
With resolution → 1 "IBM" node and 1 "quantum computer" node ✅

METHODS:
1. String matching (case-insensitive, lemmatization)
2. Semantic similarity (using embeddings)
3. Alias detection (abbreviations, full names)
"""

from typing import List, Dict, Set, Tuple
from collections import defaultdict
import logging
from sentence_transformers import SentenceTransformer
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class EntityResolver:
    """
    Resolves and merges duplicate entities.
    
    Usage:
        resolver = EntityResolver()
        
        # Resolve entities in triples
        resolved_triples = resolver.resolve(triples)
        
        # Get entity mapping
        mapping = resolver.get_entity_mapping()
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", 
                 similarity_threshold: float = 0.85):
        """
        Initialize entity resolver.
        
        Args:
            model_name: Sentence transformer for semantic matching
            similarity_threshold: Threshold for considering entities as duplicates (0-1)
        """
        logger.info("🔧 Initializing EntityResolver...")
        
        self.similarity_threshold = similarity_threshold
        self.embedding_model = SentenceTransformer(model_name)
        
        # Entity mapping: {original_entity: canonical_entity}
        self.entity_map = {}
        
        # Cluster storage: {canonical_entity: [all_aliases]}
        self.entity_clusters = defaultdict(list)
        
        logger.info(f"✅ EntityResolver initialized (threshold={similarity_threshold})")
    
    
    def resolve(self, triples: List[Dict]) -> List[Dict]:
        """
        Resolve entities in triples.
        
        Args:
            triples: List of triples from TripleExtractor
            
        Returns:
            List of triples with resolved entities
        """
        logger.info(f"🔍 Resolving entities in {len(triples)} triples...")
        
        # Step 1: Extract all unique entities
        entities = self._extract_entities(triples)
        logger.info(f"   Found {len(entities)} unique entities")
        
        # Step 2: Build entity clusters (merge duplicates)
        self._build_entity_clusters(entities)
        logger.info(f"   Clustered into {len(self.entity_clusters)} canonical entities")
        
        # Step 3: Apply resolution to triples
        resolved_triples = self._apply_resolution(triples)
        
        # Stats
        original_count = len(entities)
        resolved_count = len(self.entity_clusters)
        reduction = ((original_count - resolved_count) / original_count * 100) if original_count > 0 else 0
        
        logger.info(f"✅ Resolution complete:")
        logger.info(f"   Original entities: {original_count}")
        logger.info(f"   Resolved entities: {resolved_count}")
        logger.info(f"   Reduction: {reduction:.1f}%")
        
        return resolved_triples
    
    
    def _extract_entities(self, triples: List[Dict]) -> Set[str]:
        """Extract all unique entities from triples (subjects and objects)."""
        entities = set()
        
        for triple in triples:
            entities.add(triple['subject'])
            entities.add(triple['object'])
        
        return entities
    
    
    def _build_entity_clusters(self, entities: Set[str]):
        """
        Build clusters of duplicate entities.
        
        Strategy:
        1. Normalize entities (lowercase, strip)
        2. Group by exact match after normalization
        3. Merge similar entities using embeddings
        4. Handle special cases (acronyms, plurals)
        """
        # Convert to list for processing
        entity_list = list(entities)
        
        # Step 1: Normalize and group exact matches
        normalized_groups = defaultdict(list)
        
        for entity in entity_list:
            normalized = self._normalize_entity(entity)
            normalized_groups[normalized].append(entity)
        
        # Step 2: For each normalized group, pick canonical form
        for normalized, variants in normalized_groups.items():
            # Choose canonical: prefer longer, more specific names
            canonical = max(variants, key=len)
            
            # Map all variants to canonical
            for variant in variants:
                self.entity_map[variant] = canonical
            
            # Store cluster
            self.entity_clusters[canonical] = variants
        
        # Step 3: Merge semantically similar entities
        canonical_entities = list(self.entity_clusters.keys())
        
        if len(canonical_entities) > 1:
            self._merge_similar_entities(canonical_entities)
    
    
    def _normalize_entity(self, entity: str) -> str:
        """
        Normalize entity for comparison.
        
        Normalization:
        - Lowercase
        - Remove extra spaces
        - Remove common suffixes (Inc., Corp., Ltd.)
        - Handle plurals (computers → computer)
        """
        normalized = entity.lower().strip()
        
        # Remove company suffixes
        suffixes = [' inc.', ' inc', ' corp.', ' corp', ' ltd.', ' ltd', 
                   ' llc', ' co.', ' co', ' corporation', ' incorporated']
        for suffix in suffixes:
            if normalized.endswith(suffix):
                normalized = normalized[:-len(suffix)].strip()
        
        # Handle plurals (simple approach)
        if normalized.endswith('s') and len(normalized) > 3:
            singular = normalized[:-1]
            # Only remove 's' if it makes sense (avoid "glass" → "glas")
            if not normalized.endswith('ss'):
                normalized = singular
        
        return normalized
    
    
    def _merge_similar_entities(self, entities: List[str]):
        """
        Merge entities that are semantically similar.
        
        Uses embedding similarity to find entities that mean the same thing.
        
        Example:
        - "IBM" and "International Business Machines" → merge
        - "quantum computer" and "quantum computing system" → merge
        """
        if len(entities) < 2:
            return
        
        # Compute embeddings for all entities
        embeddings = self.embedding_model.encode(entities)
        
        # Find similar pairs
        merged = set()
        
        for i in range(len(entities)):
            if i in merged:
                continue
            
            entity_i = entities[i]
            
            for j in range(i + 1, len(entities)):
                if j in merged:
                    continue
                
                entity_j = entities[j]
                
                # Calculate similarity
                similarity = self._cosine_similarity(embeddings[i], embeddings[j])
                
                # If similar enough, merge
                if similarity >= self.similarity_threshold:
                    # Merge j into i (keep i as canonical)
                    canonical = entity_i
                    duplicate = entity_j
                    
                    # Update all mappings pointing to duplicate
                    for orig_entity, mapped_entity in list(self.entity_map.items()):
                        if mapped_entity == duplicate:
                            self.entity_map[orig_entity] = canonical
                    
                    # Merge clusters
                    self.entity_clusters[canonical].extend(self.entity_clusters[duplicate])
                    del self.entity_clusters[duplicate]
                    
                    # Mark as merged
                    merged.add(j)
                    
                    logger.debug(f"   Merged: '{duplicate}' → '{canonical}' (similarity: {similarity:.2f})")
    
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm_a = np.linalg.norm(vec1)
        norm_b = np.linalg.norm(vec2)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot_product / (norm_a * norm_b)
    
    
    def _apply_resolution(self, triples: List[Dict]) -> List[Dict]:
        """
        Apply entity resolution to triples.
        
        Replace all entity mentions with their canonical forms.
        """
        resolved_triples = []
        
        for triple in triples:
            resolved_triple = triple.copy()
            
            # Resolve subject
            subject = triple['subject']
            resolved_triple['subject'] = self.entity_map.get(subject, subject)
            
            # Resolve object
            obj = triple['object']
            resolved_triple['object'] = self.entity_map.get(obj, obj)
            
            # Add resolution metadata
            if subject in self.entity_map:
                resolved_triple['subject_original'] = subject
            if obj in self.entity_map:
                resolved_triple['object_original'] = obj
            
            resolved_triples.append(resolved_triple)
        
        return resolved_triples
    
    
    def get_entity_mapping(self) -> Dict[str, str]:
        """
        Get the entity mapping.
        
        Returns:
            Dict mapping original entities to canonical forms
        """
        return self.entity_map.copy()
    
    
    def get_entity_clusters(self) -> Dict[str, List[str]]:
        """
        Get entity clusters.
        
        Returns:
            Dict mapping canonical entities to their aliases
        """
        return dict(self.entity_clusters)
    
    
    def get_stats(self) -> Dict:
        """Get resolution statistics."""
        return {
            "total_mappings": len(self.entity_map),
            "canonical_entities": len(self.entity_clusters),
            "reduction_ratio": 1 - (len(self.entity_clusters) / len(self.entity_map)) if self.entity_map else 0,
            "avg_cluster_size": sum(len(cluster) for cluster in self.entity_clusters.values()) / len(self.entity_clusters) if self.entity_clusters else 0
        }


# ============================================================================
# TESTING CODE (INTERACTIVE)
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("ENTITY RESOLVER TEST (INTERACTIVE)")
    print("="*80)
    
    # Initialize
    print("\n🔧 Initializing entity resolver...")
    resolver = EntityResolver(similarity_threshold=0.85)
    
    # Test mode
    print("\n" + "="*80)
    print("TEST MODE")
    print("="*80)
    print("\n1. Quick test with sample triples (shows duplicate merging)")
    print("2. Test with your own entities")
    
    mode = input("\nChoose mode (1 or 2, default=1): ").strip()
    
    if mode == '2':
        # User input
        print("\n📝 USER ENTITIES MODE")
        print("="*80)
        print("\nEnter entity pairs to test merging (format: entity1, entity2)")
        print("Examples:")
        print("  • IBM, IBM Corporation")
        print("  • quantum computer, quantum computers")
        print("  • AI, artificial intelligence")
        
        entities = []
        while True:
            entity = input(f"\n  Entity {len(entities)+1} (or Enter to finish): ").strip()
            if not entity:
                break
            entities.append(entity)
        
        if len(entities) < 2:
            print("   Need at least 2 entities, using samples...")
            mode = '1'
        else:
            # Create triples from entities
            test_triples = []
            for i, entity in enumerate(entities):
                test_triples.append({
                    "subject": entity,
                    "relation": "test_relation",
                    "object": "test_object",
                    "confidence": 1.0
                })
    
    if mode == '1':
        # Sample triples with duplicates
        print("\n🎭 SAMPLE TRIPLES MODE")
        
        test_triples = [
            # IBM variations
            {"subject": "IBM", "relation": "developed", "object": "quantum computer", "confidence": 0.9},
            {"subject": "IBM Corporation", "relation": "works_on", "object": "quantum computers", "confidence": 0.85},
            {"subject": "International Business Machines", "relation": "created", "object": "Quantum Computer", "confidence": 0.8},
            
            # Google variations
            {"subject": "Google", "relation": "acquired", "object": "DeepMind", "confidence": 0.95},
            {"subject": "Google Inc.", "relation": "owns", "object": "DeepMind Technologies", "confidence": 0.9},
            
            # AI variations
            {"subject": "AI", "relation": "is_a", "object": "technology", "confidence": 0.9},
            {"subject": "artificial intelligence", "relation": "enables", "object": "machine learning", "confidence": 0.85},
            {"subject": "Artificial Intelligence", "relation": "used_for", "object": "automation", "confidence": 0.8},
            
            # Quantum variations
            {"subject": "quantum computing", "relation": "uses", "object": "qubits", "confidence": 0.9},
            {"subject": "Quantum Computing", "relation": "requires", "object": "qubit", "confidence": 0.85},
        ]
    
    print(f"\n📋 Input: {len(test_triples)} triples")
    
    # Show original entities
    original_entities = set()
    for triple in test_triples:
        original_entities.add(triple['subject'])
        original_entities.add(triple['object'])
    
    print(f"\n🔤 Original Entities ({len(original_entities)}):")
    for entity in sorted(original_entities):
        print(f"   • {entity}")
    
    # Resolve
    print("\n" + "="*80)
    print("RESOLVING ENTITIES")
    print("="*80)
    
    resolved_triples = resolver.resolve(test_triples)
    
    # Show results
    print("\n" + "="*80)
    print("RESOLUTION RESULTS")
    print("="*80)
    
    # Show entity clusters
    clusters = resolver.get_entity_clusters()
    
    print(f"\n📊 Entity Clusters ({len(clusters)} canonical entities):\n")
    for i, (canonical, aliases) in enumerate(sorted(clusters.items()), 1):
        print(f"   {i}. {canonical}")
        if len(aliases) > 1:
            print(f"      Aliases: {', '.join([a for a in aliases if a != canonical])}")
        print()
    
    # Show entity mapping
    mapping = resolver.get_entity_mapping()
    if mapping:
        print(f"\n🗺️  Entity Mappings ({len(mapping)} total):\n")
        for original, canonical in sorted(mapping.items()):
            if original != canonical:
                print(f"   '{original}' → '{canonical}'")
    
    # Show resolved triples
    print(f"\n🕸️  Resolved Triples:\n")
    for i, triple in enumerate(resolved_triples, 1):
        print(f"   {i}. ({triple['subject']}, {triple['relation']}, {triple['object']})")
        
        # Show if entities were changed
        changed = []
        if 'subject_original' in triple:
            changed.append(f"subject: '{triple['subject_original']}'")
        if 'object_original' in triple:
            changed.append(f"object: '{triple['object_original']}'")
        
        if changed:
            print(f"      Changed: {', '.join(changed)}")
        print()
    
    # Statistics
    stats = resolver.get_stats()
    
    print("\n" + "="*80)
    print("STATISTICS")
    print("="*80)
    print(f"\n📈 Resolution Statistics:")
    print(f"   Total original entities: {len(original_entities)}")
    print(f"   Canonical entities: {stats['canonical_entities']}")
    print(f"   Entities merged: {len(original_entities) - stats['canonical_entities']}")
    print(f"   Reduction: {stats['reduction_ratio']*100:.1f}%")
    print(f"   Avg cluster size: {stats['avg_cluster_size']:.1f}")
    
    print("\n" + "="*80)
    print("✅ TEST COMPLETE")
    print("="*80)
    print("\n💡 Resolved entities are now ready for graph construction!")
    print("   Next: GraphBuilder will create nodes and edges")
