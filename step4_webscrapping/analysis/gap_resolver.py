"""
Gap Resolver
============
Generates Round 2 search queries to fill knowledge gaps.

HOW IT WORKS:
Coverage analyzer identifies gaps → Gap resolver creates targeted queries

EXAMPLE:
Original query: "quantum computing in healthcare"
Gap found: "healthcare applications"
Round 2 query: "quantum computing medical healthcare applications"

WHY SMART QUERIES?
- Combines gap with original query context
- Adds synonyms for better coverage
- Removes duplicates
- Limits to top N most important queries
"""

from typing import List, Dict, Set
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class GapResolver:
    """
    Generates Round 2 search queries to fill coverage gaps.
    
    Usage:
        resolver = GapResolver()
        
        # Generate queries from gaps
        round2_queries = resolver.generate_queries(
            gaps=["healthcare applications", "medical imaging"],
            original_query="quantum computing in healthcare"
        )
        
        # Result: ["quantum computing healthcare applications", ...]
    """
    
    def __init__(self):
        """Initialize gap resolver."""
        # Common synonyms for domain expansion
        self.synonym_map = {
            "healthcare": ["medical", "health", "clinical", "medicine"],
            "application": ["use case", "implementation", "usage"],
            "technology": ["tech", "system", "platform"],
            "algorithm": ["method", "approach", "technique"],
            "machine learning": ["ML", "artificial intelligence", "AI"],
            "quantum computing": ["quantum", "quantum computer"],
        }
        
        logger.info("✅ GapResolver initialized")
    
    
    def generate_queries(self, gaps: List[str], original_query: str, 
                        max_queries: int = 5) -> List[str]:
        """
        Generate Round 2 search queries from gaps.
        
        Args:
            gaps: List of gap descriptions from coverage analyzer
                  e.g., ["healthcare applications", "medical imaging"]
            original_query: Original user query
                           e.g., "quantum computing in healthcare"
            max_queries: Maximum number of queries to generate
            
        Returns:
            List of unique Round 2 search queries
            
        Strategy:
        1. Combine each gap with original query
        2. Add synonym variations
        3. Remove duplicates
        4. Rank by specificity
        5. Return top N
        """
        logger.info(f"🔍 Generating Round 2 queries for {len(gaps)} gaps")
        
        if not gaps:
            logger.info("   No gaps to resolve")
            return []
        
        # Use set for automatic deduplication
        round2_queries = set()
        
        # Strategy 1: Direct combination
        for gap in gaps:
            # Combine gap with original query
            query = self._combine_gap_with_query(gap, original_query)
            round2_queries.add(query)
        
        # Strategy 2: Add synonym variations (for top gaps only)
        top_gaps = gaps[:3]  # Focus on most important gaps
        for gap in top_gaps:
            synonym_queries = self._generate_synonym_variations(gap, original_query)
            round2_queries.update(synonym_queries)
        
        # Convert to list and rank
        queries_list = list(round2_queries)
        ranked_queries = self._rank_queries(queries_list)
        
        # Limit to max_queries
        final_queries = ranked_queries[:max_queries]
        
        logger.info(f"✅ Generated {len(final_queries)} Round 2 queries")
        for i, query in enumerate(final_queries, 1):
            logger.info(f"   {i}. {query}")
        
        return final_queries
    
    
    def _combine_gap_with_query(self, gap: str, original_query: str) -> str:
        """
        Combine gap with original query intelligently.
        
        Example:
        gap: "healthcare applications"
        original_query: "quantum computing in healthcare"
        result: "quantum computing healthcare applications"
        
        Strategy:
        - Remove redundant words that appear in both
        - Keep the core meaning
        """
        # Clean up the gap (remove common connecting words)
        gap_cleaned = gap.replace(" related to ", " ")
        gap_cleaned = gap_cleaned.replace(original_query, "").strip()
        
        # If gap is now empty, just return original query
        if not gap_cleaned:
            return original_query
        
        # Combine
        combined = f"{original_query} {gap_cleaned}"
        
        # Clean up
        combined = self._clean_query(combined)
        
        return combined
    
    
    def _generate_synonym_variations(self, gap: str, original_query: str) -> Set[str]:
        """
        Generate query variations using synonyms.
        
        Example:
        gap: "healthcare applications"
        Variations: 
        - "quantum computing medical applications"
        - "quantum computing clinical applications"
        - "quantum computing health use cases"
        """
        variations = set()
        
        # Check if any words in gap have synonyms
        gap_words = gap.lower().split()
        
        for word in gap_words:
            if word in self.synonym_map:
                synonyms = self.synonym_map[word]
                
                # Create variations with each synonym
                for synonym in synonyms[:2]:  # Limit to 2 synonyms per word
                    # Replace word with synonym in gap
                    gap_with_synonym = gap.lower().replace(word, synonym)
                    
                    # Combine with original query
                    query = self._combine_gap_with_query(gap_with_synonym, original_query)
                    variations.add(query)
        
        return variations
    
    
    def _rank_queries(self, queries: List[str]) -> List[str]:
        """
        Rank queries by quality/specificity.
        
        Ranking criteria:
        1. Length (longer = more specific = better)
        2. Unique word count
        3. Presence of important keywords
        
        Returns queries sorted by quality (best first)
        """
        def query_score(query: str) -> float:
            words = query.split()
            unique_words = len(set(words))
            
            # Longer queries with more unique words = better
            length_score = len(words) / 20  # Normalize
            uniqueness_score = unique_words / len(words) if words else 0
            
            # Bonus for important keywords
            important_keywords = ['application', 'implementation', 'use', 'how', 'technique', 'method']
            keyword_bonus = sum(0.1 for kw in important_keywords if kw in query.lower())
            
            return length_score + uniqueness_score + keyword_bonus
        
        # Sort by score (descending)
        ranked = sorted(queries, key=query_score, reverse=True)
        
        return ranked
    
    
    def _clean_query(self, query: str) -> str:
        """
        Clean up query text.
        
        - Remove duplicate words
        - Remove extra spaces
        - Lowercase
        """
        # Lowercase
        query = query.lower()
        
        # Remove duplicate words while preserving order
        words = query.split()
        seen = set()
        unique_words = []
        
        for word in words:
            if word not in seen:
                seen.add(word)
                unique_words.append(word)
        
        # Join back
        cleaned = ' '.join(unique_words)
        
        # Remove extra spaces
        cleaned = ' '.join(cleaned.split())
        
        return cleaned.strip()
    
    
    def generate_focused_queries(self, missing_topics: List[str], 
                                 original_query: str) -> List[str]:
        """
        Generate very focused queries for specific missing topics.
        
        This is an alternative to generate_queries() that creates
        more targeted searches for specific concepts.
        
        Example:
        missing_topics: ["healthcare", "medical imaging"]
        original_query: "quantum computing"
        Results:
        - "quantum computing healthcare"
        - "quantum computing medical imaging"
        """
        queries = []
        
        for topic in missing_topics:
            # Create focused query
            query = f"{original_query} {topic}"
            query = self._clean_query(query)
            queries.append(query)
        
        # Remove duplicates
        unique_queries = list(dict.fromkeys(queries))
        
        return unique_queries
