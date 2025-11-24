"""
Main search executor - orchestrates search across multiple rounds and sources
"""

import asyncio
from typing import List, Dict, Optional
from datetime import datetime
import logging

from ..models.inputs import Step2CInput, SearchQuery
from ..models.search import RawSearchResult, SearchRound, SearchResults
from .adapters.base import SearchAdapter

logger = logging.getLogger(__name__)


class SearchExecutor:
    """
    Orchestrates search execution across multiple queries and sources.
    Handles Round 1 (primary search) and Round 2 (gap filling).
    """
    
    def __init__(
        self,
        adapters: List[SearchAdapter],
        max_results_per_query: int = 15,
        max_concurrent: int = 5
    ):
        """
        Initialize search executor.
        
        Args:
            adapters: List of search adapters to use
            max_results_per_query: Maximum results per query
            max_concurrent: Maximum concurrent search requests
        """
        self.adapters = adapters
        self.max_results_per_query = max_results_per_query
        self.max_concurrent = max_concurrent
        self.semaphore = asyncio.Semaphore(max_concurrent)
        
        # Validate adapters
        for adapter in self.adapters:
            if not adapter.validate_config():
                raise ValueError(f"Invalid adapter configuration: {adapter.__class__.__name__}")
        
        logger.info(
            f"SearchExecutor initialized with {len(adapters)} adapters, "
            f"max {max_results_per_query} results per query"
        )
    
    async def execute_round_1(
        self,
        step2c_input: Step2CInput
    ) -> SearchRound:
        """
        Execute Round 1: Primary search with all pre-generated queries.
        
        Args:
            step2c_input: Input from previous steps
        
        Returns:
            SearchRound with all results from Round 1
        """
        logger.info("=" * 60)
        logger.info("Starting Round 1: Primary Search")
        logger.info("=" * 60)
        
        started_at = datetime.utcnow()
        
        # Get all search queries from Step 1.2
        search_queries = step2c_input.search_queries.search_queries
        logger.info(f"Executing {len(search_queries)} queries from Step 1.2")
        
        # Execute all queries concurrently
        raw_results = await self._execute_queries(search_queries)
        
        completed_at = datetime.utcnow()
        duration = (completed_at - started_at).total_seconds()
        
        # Build SearchRound object
        search_round = SearchRound(
            round_number=1,
            queries_executed=[q.query_id for q in search_queries],
            raw_results=raw_results,
            scored_results=[],  # Will be filled by scorer
            total_results=len(raw_results),
            unique_urls=len(set(r.url for r in raw_results)),
            avg_score=0.0,  # Will be computed after scoring
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=duration,
            is_gap_filling=False
        )
        
        logger.info("=" * 60)
        logger.info(f"Round 1 Complete: {search_round.total_results} results, "
                   f"{search_round.unique_urls} unique URLs")
        logger.info(f"Duration: {duration:.2f}s")
        logger.info("=" * 60)
        
        return search_round
    
    async def execute_round_2(
        self,
        gap_queries: List[str],
        session_id: str
    ) -> SearchRound:
        """
        Execute Round 2: Gap filling search with generated queries.
        
        Args:
            gap_queries: List of gap query texts
            session_id: Session identifier
        
        Returns:
            SearchRound with all results from Round 2
        """
        logger.info("=" * 60)
        logger.info("Starting Round 2: Gap Filling Search")
        logger.info("=" * 60)
        
        started_at = datetime.utcnow()
        
        # Convert gap query strings to SearchQuery objects
        search_queries = []
        for idx, query_text in enumerate(gap_queries):
            from ..models.inputs import QueryType
            search_query = SearchQuery(
                query_id=f"gap_q{idx+1}",
                query_text=query_text,
                query_type=QueryType.DOMAIN_SIGNAL,
                expansion_source="gap_generation",
                weight=1.0,
                context_tags=["gap_filling"]
            )
            search_queries.append(search_query)
        
        logger.info(f"Executing {len(search_queries)} gap queries")
        
        # Execute all gap queries concurrently
        raw_results = await self._execute_queries(search_queries)
        
        completed_at = datetime.utcnow()
        duration = (completed_at - started_at).total_seconds()
        
        # Build SearchRound object
        search_round = SearchRound(
            round_number=2,
            queries_executed=[q.query_id for q in search_queries],
            raw_results=raw_results,
            scored_results=[],  # Will be filled by scorer
            total_results=len(raw_results),
            unique_urls=len(set(r.url for r in raw_results)),
            avg_score=0.0,  # Will be computed after scoring
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=duration,
            is_gap_filling=True,
            gap_queries=gap_queries
        )
        
        logger.info("=" * 60)
        logger.info(f"Round 2 Complete: {search_round.total_results} results, "
                   f"{search_round.unique_urls} unique URLs")
        logger.info(f"Duration: {duration:.2f}s")
        logger.info("=" * 60)
        
        return search_round
    
    async def _execute_queries(
        self,
        queries: List[SearchQuery]
    ) -> List[RawSearchResult]:
        """
        Execute multiple queries concurrently across all adapters.
        
        Args:
            queries: List of SearchQuery objects
        
        Returns:
            Aggregated list of RawSearchResult from all queries and sources
        """
        tasks = []
        
        # Create tasks for each query-adapter combination
        for query in queries:
            for adapter in self.adapters:
                task = self._execute_single_query(adapter, query)
                tasks.append(task)
        
        # Execute all tasks concurrently
        results_lists = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Flatten results and filter out exceptions
        all_results = []
        for result in results_lists:
            if isinstance(result, Exception):
                logger.error(f"Search task failed: {result}")
            elif isinstance(result, list):
                all_results.extend(result)
        
        logger.info(f"Total results collected: {len(all_results)}")
        return all_results
    
    async def _execute_single_query(
        self,
        adapter: SearchAdapter,
        query: SearchQuery
    ) -> List[RawSearchResult]:
        """
        Execute a single query with a single adapter (with concurrency control).
        
        Args:
            adapter: Search adapter to use
            query: Query to execute
        
        Returns:
            List of RawSearchResult from this query
        """
        async with self.semaphore:
            try:
                logger.debug(
                    f"Executing query '{query.query_text}' "
                    f"with {adapter.get_source_name()}"
                )
                
                results = await adapter.search(
                    query=query.query_text,
                    query_id=query.query_id,
                    max_results=self.max_results_per_query
                )
                
                logger.debug(
                    f"Got {len(results)} results from {adapter.get_source_name()} "
                    f"for query '{query.query_text}'"
                )
                
                return results
            
            except Exception as e:
                logger.error(
                    f"Failed to execute query '{query.query_text}' "
                    f"with {adapter.get_source_name()}: {e}"
                )
                return []