"""
Gap query generator - creates queries to fill coverage gaps
"""

from typing import List, Dict
import logging

from ..models.inputs import Step2CInput
from ..models.coverage import GapQuery, GapFillingPlan, CoverageAssessment

logger = logging.getLogger(__name__)


class GapQueryGenerator:
    """
    Generates search queries to fill coverage gaps.
    """
    
    def __init__(self, config: dict):
        """
        Initialize gap query generator.
        
        Args:
            config: Configuration with max queries and strategy
        """
        self.config = config
        self.max_gap_queries = config.get('max_gap_queries', 3)
        self.strategy = config.get('strategy', 'entity_focused')
        
        logger.info(
            f"GapQueryGenerator initialized: "
            f"max_queries={self.max_gap_queries}, strategy={self.strategy}"
        )
    
    def generate_gap_filling_plan(
        self,
        assessment: CoverageAssessment,
        step2c_input: Step2CInput,
        gaps: Dict[str, List]
    ) -> GapFillingPlan:
        """
        Generate a plan for gap filling (Round 2 queries).
        
        Args:
            assessment: Coverage assessment
            step2c_input: Input from previous steps
            gaps: Detected gaps
        
        Returns:
            GapFillingPlan with queries to execute
        """
        logger.info("Generating gap filling plan")
        
        # Generate gap queries based on strategy
        if self.strategy == 'entity_focused':
            gap_queries = self._generate_entity_focused_queries(gaps, step2c_input)
        elif self.strategy == 'intent_focused':
            gap_queries = self._generate_intent_focused_queries(gaps, step2c_input)
        else:  # hybrid
            gap_queries = self._generate_hybrid_queries(gaps, step2c_input)
        
        # Limit to max queries
        gap_queries = gap_queries[:self.max_gap_queries]
        
        # Build plan
        plan = GapFillingPlan(
            session_id=assessment.session_id,
            coverage_assessment=assessment,
            gap_queries=gap_queries,
            total_gap_queries=len(gap_queries),
            max_queries_allowed=self.max_gap_queries
        )
        
        # Estimate expected coverage improvement
        plan.expected_entity_coverage_gain = len(gaps.get('entity_gaps', [])) * 0.3
        plan.expected_intent_coverage_gain = len(gaps.get('intent_gaps', [])) * 0.2
        plan.expected_overall_coverage = min(
            assessment.overall_coverage_score + 
            (plan.expected_entity_coverage_gain + plan.expected_intent_coverage_gain) / 2,
            1.0
        )
        
        logger.info(
            f"Gap filling plan created: {len(gap_queries)} queries, "
            f"expected coverage improvement: {plan.expected_overall_coverage - assessment.overall_coverage_score:.2f}"
        )
        
        return plan
    
    def _generate_entity_focused_queries(
        self,
        gaps: Dict[str, List],
        step2c_input: Step2CInput
    ) -> List[GapQuery]:
        """Generate queries focused on missing entities"""
        gap_queries = []
        
        original_query = step2c_input.search_queries.original_query
        entity_gaps = gaps.get('entity_gaps', [])
        
        for i, gap in enumerate(entity_gaps[:self.max_gap_queries]):
            entity_text = gap['entity_text']
            entity_type = gap['entity_type']
            
            # Build query targeting this entity
            query_text = f"{entity_text} {original_query}"
            
            # Add context based on entity type
            if entity_type == 'LOCATION':
                query_text += " location details"
            elif entity_type == 'ORG':
                query_text += " information"
            elif entity_type == 'PRODUCT':
                query_text += " reviews features"
            
            gap_query = GapQuery(
                query_id=f"gap_entity_q{i+1}",
                query_text=query_text,
                gap_type='entity',
                target_entities=[entity_text],
                target_intents=[],
                target_contexts=[],
                priority=gap['priority'],
                generation_method='template',
                expected_coverage_gain=0.15
            )
            
            gap_queries.append(gap_query)
        
        return gap_queries
    
    def _generate_intent_focused_queries(
        self,
        gaps: Dict[str, List],
        step2c_input: Step2CInput
    ) -> List[GapQuery]:
        """Generate queries focused on missing intents"""
        gap_queries = []
        
        original_query = step2c_input.search_queries.original_query
        intent_gaps = gaps.get('intent_gaps', [])
        
        for i, gap in enumerate(intent_gaps[:self.max_gap_queries]):
            intent = gap['intent']
            
            # Build query targeting this intent
            if intent == 'recommend':
                query_text = f"best {original_query} recommendations"
            elif intent == 'compare':
                query_text = f"{original_query} comparison review"
            elif intent == 'explain':
                query_text = f"how {original_query} works explanation"
            elif intent == 'analyse':
                query_text = f"{original_query} analysis detailed"
            else:
                query_text = f"{original_query} {intent}"
            
            gap_query = GapQuery(
                query_id=f"gap_intent_q{i+1}",
                query_text=query_text,
                gap_type='intent',
                target_entities=[],
                target_intents=[intent],
                target_contexts=[],
                priority=gap['priority'],
                generation_method='template',
                expected_coverage_gain=0.20
            )
            
            gap_queries.append(gap_query)
        
        return gap_queries
    
    def _generate_hybrid_queries(
        self,
        gaps: Dict[str, List],
        step2c_input: Step2CInput
    ) -> List[GapQuery]:
        """Generate queries combining entity and intent gaps"""
        gap_queries = []
        
        original_query = step2c_input.search_queries.original_query
        entity_gaps = gaps.get('entity_gaps', [])
        intent_gaps = gaps.get('intent_gaps', [])
        
        # Prioritize gaps
        all_gaps = []
        for gap in entity_gaps:
            all_gaps.append(('entity', gap))
        for gap in intent_gaps:
            all_gaps.append(('intent', gap))
        
        # Sort by priority
        all_gaps.sort(key=lambda x: x[1]['priority'], reverse=True)
        
        # Generate queries
        for i, (gap_type, gap) in enumerate(all_gaps[:self.max_gap_queries]):
            if gap_type == 'entity':
                entity_text = gap['entity_text']
                query_text = f"{entity_text} {original_query} details"
                
                gap_query = GapQuery(
                    query_id=f"gap_hybrid_q{i+1}",
                    query_text=query_text,
                    gap_type='entity',
                    target_entities=[entity_text],
                    target_intents=[],
                    priority=gap['priority'],
                    generation_method='template',
                    expected_coverage_gain=0.15
                )
            else:  # intent
                intent = gap['intent']
                query_text = f"{original_query} {intent}"
                
                gap_query = GapQuery(
                    query_id=f"gap_hybrid_q{i+1}",
                    query_text=query_text,
                    gap_type='intent',
                    target_entities=[],
                    target_intents=[intent],
                    priority=gap['priority'],
                    generation_method='template',
                    expected_coverage_gain=0.20
                )
            
            gap_queries.append(gap_query)
        
        return gap_queries