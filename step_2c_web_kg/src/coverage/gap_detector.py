"""
Gap detector - identifies missing entities, intents, and contexts
"""

from typing import List, Set, Dict
import logging

from ..models.coverage import CoverageAssessment, EntityCoverage, IntentCoverage

logger = logging.getLogger(__name__)


class GapDetector:
    """
    Detects specific gaps in coverage and categorizes them.
    """
    
    def __init__(self):
        """Initialize gap detector"""
        pass
    
    def detect_gaps(self, assessment: CoverageAssessment) -> Dict[str, List[str]]:
        """
        Detect and categorize gaps from coverage assessment.
        
        Args:
            assessment: Coverage assessment from Round 1
        
        Returns:
            Dictionary with gap categories and lists of gap items
        """
        gaps = {
            'entity_gaps': [],
            'intent_gaps': [],
            'relation_gaps': [],
            'context_gaps': []
        }
        
        # 1. Entity gaps
        for entity_coverage in assessment.entity_coverages:
            if entity_coverage.is_gap:
                gap_info = {
                    'entity_text': entity_coverage.entity_text,
                    'entity_type': entity_coverage.entity_type,
                    'reason': entity_coverage.gap_reason,
                    'priority': self._compute_entity_gap_priority(entity_coverage)
                }
                gaps['entity_gaps'].append(gap_info)
        
        # 2. Intent gaps
        for intent_coverage in assessment.intent_coverages:
            if intent_coverage.is_gap:
                gap_info = {
                    'intent': intent_coverage.intent,
                    'intent_type': intent_coverage.intent_type,
                    'reason': intent_coverage.gap_reason,
                    'priority': 1.0 if intent_coverage.intent_type == 'primary' else 0.5
                }
                gaps['intent_gaps'].append(gap_info)
        
        # 3. Relation gaps
        for relation_coverage in assessment.relation_coverages:
            if not relation_coverage.found:
                gap_info = {
                    'subject': relation_coverage.subject_entity_id,
                    'predicate': relation_coverage.predicate,
                    'object': relation_coverage.object_entity_id,
                    'priority': 0.8
                }
                gaps['relation_gaps'].append(gap_info)
        
        logger.info(
            f"Detected gaps: {len(gaps['entity_gaps'])} entities, "
            f"{len(gaps['intent_gaps'])} intents, "
            f"{len(gaps['relation_gaps'])} relations"
        )
        
        return gaps
    
    def _compute_entity_gap_priority(self, entity_coverage: EntityCoverage) -> float:
        """
        Compute priority for filling an entity gap.
        
        Args:
            entity_coverage: Entity coverage object
        
        Returns:
            Priority score [0, 1] (higher = more important)
        """
        # Base priority
        priority = 0.5
        
        # Boost priority for certain entity types
        high_priority_types = ['PERSON', 'ORG', 'LOCATION', 'PRODUCT']
        if entity_coverage.entity_type in high_priority_types:
            priority += 0.3
        
        # Boost if entity was expected but not found
        if entity_coverage.found_in_search:
            priority += 0.2
        
        return min(priority, 1.0)
    
    def prioritize_gaps(self, gaps: Dict[str, List]) -> List[Dict]:
        """
        Prioritize gaps for gap query generation.
        
        Args:
            gaps: Categorized gaps
        
        Returns:
            Sorted list of gap items by priority
        """
        all_gaps = []
        
        # Collect all gaps with priorities
        for gap_category, gap_list in gaps.items():
            for gap_item in gap_list:
                all_gaps.append({
                    'category': gap_category,
                    'item': gap_item,
                    'priority': gap_item.get('priority', 0.5)
                })
        
        # Sort by priority (descending)
        all_gaps.sort(key=lambda x: x['priority'], reverse=True)
        
        return all_gaps