"""
Knowledge Graph Generation Pipeline - MAIN ENTRY POINT
======================================================

SIMPLIFIED WORKFLOW:
User Keywords → Search → Download → Parse → Extract → Build Graph
"""

import sys
import os
import json
import logging
from datetime import datetime
from typing import Dict, List

# Import all our components
from config import *
from search.duckduckgo_client import DuckDuckGoClient
from search.scorer import ResultScorer
from download.fetcher import ContentFetcher
from download.parser import ContentParser
from analysis.coverage import CoverageAnalyzer
from analysis.gap_resolver import GapResolver
from knowledge_graph.chunker import TextChunker
from knowledge_graph.triple_extractor import TripleExtractor
from knowledge_graph.entity_resolver import EntityResolver
from knowledge_graph.graph_builder import GraphBuilder

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class KnowledgeGraphPipeline:
    """
    Complete knowledge graph generation pipeline.
    
    Usage:
        pipeline = KnowledgeGraphPipeline()
        keywords = ["quantum computing", "healthcare"]
        graph = pipeline.run(keywords)
    """
    
    def __init__(self):
        """Initialize all pipeline components."""
        logger.info("="*80)
        logger.info("INITIALIZING KNOWLEDGE GRAPH PIPELINE")
        logger.info("="*80)
        
        logger.info("\n🔧 Initializing components...")
        
        self.search_client = DuckDuckGoClient()
        self.scorer = ResultScorer()
        self.fetcher = ContentFetcher()
        self.parser = ContentParser()
        self.coverage_analyzer = CoverageAnalyzer()
        self.gap_resolver = GapResolver()
        self.chunker = TextChunker()
        self.triple_extractor = TripleExtractor()
        self.entity_resolver = EntityResolver()
        self.graph_builder = GraphBuilder()
        
        logger.info("✅ All components initialized!")
        logger.info("="*80)
    
    
    def run(self, keywords: List[str], max_rounds: int = 2) -> Dict:
        """
        Run the complete pipeline.
        
        Args:
            keywords: List of search keywords
            max_rounds: Maximum search rounds (1 or 2)
            
        Returns:
            Complete results including knowledge graph
        """
        start_time = datetime.now()
        
        logger.info("\n" + "="*80)
        logger.info(f"STARTING PIPELINE WITH {len(keywords)} KEYWORDS")
        logger.info("="*80)
        logger.info(f"Keywords: {keywords}")
        
        results = {
            "keywords": keywords,
            "timestamp": start_time.isoformat(),
            "rounds": [],
            "graph": None,
            "statistics": {},
            "errors": []
        }
        
        try:
            # ROUND 1: Search
            logger.info("\n" + "="*80)
            logger.info("🔍 ROUND 1: SEARCHING WITH YOUR KEYWORDS")
            logger.info("="*80)
            
            round1_docs = self._search_round(keywords, keywords[0], round_num=1)
            results["rounds"].append({
                "round": 1,
                "keywords": keywords,
                "documents": len(round1_docs)
            })
            
            all_documents = round1_docs
            
            # Coverage Analysis
            if max_rounds > 1 and round1_docs:
                logger.info("\n📊 STEP 2: COVERAGE ANALYSIS")
                logger.info("-" * 80)
                
                coverage = self.coverage_analyzer.analyze(keywords[0], round1_docs)
                
                logger.info(f"Coverage Score: {coverage['coverage_score']:.2%}")
                logger.info(f"Is Complete: {coverage['is_complete']}")
                
                # ROUND 2: Gap Resolution
                if not coverage['is_complete'] and coverage['gaps']:
                    logger.info("\n" + "="*80)
                    logger.info("🔍 ROUND 2: GAP RESOLUTION")
                    logger.info("="*80)
                    logger.info(f"Identified {len(coverage['gaps'])} gaps:")
                    for gap in coverage['gaps']:
                        logger.info(f"  • {gap}")
                    
                    round2_queries = self.gap_resolver.generate_queries(
                        coverage['gaps'], 
                        keywords[0],
                        max_queries=3
                    )
                    
                    round2_docs = self._search_round(round2_queries, keywords[0], round_num=2)
                    
                    results["rounds"].append({
                        "round": 2,
                        "keywords": round2_queries,
                        "documents": len(round2_docs)
                    })
                    
                    all_documents.extend(round2_docs)
                    logger.info(f"✅ Total documents after Round 2: {len(all_documents)}")
                else:
                    logger.info("✅ Coverage sufficient, skipping Round 2")
            
            # Knowledge Graph Construction
            if all_documents:
                logger.info("\n" + "="*80)
                logger.info("🧠 STEP 3: KNOWLEDGE GRAPH CONSTRUCTION")
                logger.info("="*80)
                
                graph = self._build_knowledge_graph(all_documents)
                results["graph"] = graph
                
                logger.info(f"✅ Knowledge graph built:")
                logger.info(f"   Nodes: {len(graph['nodes'])}")
                logger.info(f"   Edges: {len(graph['edges'])}")
            else:
                logger.warning("⚠️  No documents available for graph construction")
                results["errors"].append("No documents downloaded")
            
            # Statistics
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            results["statistics"] = {
                "total_time_seconds": duration,
                "total_documents": len(all_documents),
                "total_rounds": len(results["rounds"]),
                "graph_nodes": len(results["graph"]["nodes"]) if results["graph"] else 0,
                "graph_edges": len(results["graph"]["edges"]) if results["graph"] else 0
            }
            
            logger.info("\n" + "="*80)
            logger.info("✅ PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info("="*80)
            logger.info(f"⏱️  Total time: {duration:.2f} seconds")
            logger.info(f"📄 Total documents: {len(all_documents)}")
            logger.info(f"🔵 Graph nodes: {results['statistics']['graph_nodes']}")
            logger.info(f"🔗 Graph edges: {results['statistics']['graph_edges']}")
            
        except Exception as e:
            logger.error(f"❌ Pipeline error: {str(e)}", exc_info=True)
            results["errors"].append(str(e))
        
        return results
    
    
    def _search_round(self, keywords: List[str], original_query: str, round_num: int) -> List[Dict]:
        """Execute one search round. Returns list of parsed documents."""
        logger.info(f"\n🔍 Searching with {len(keywords)} keywords...")
        
        # Search
        all_results = self.search_client.search(keywords)
        
        logger.info(f"   Found {len(all_results)} total results")
        
        if not all_results:
            logger.warning("   No search results found")
            return []
        
        # Score and rank
        logger.info(f"\n📊 Scoring and ranking results...")
        ranked_results = self.scorer.score_and_rank(all_results, original_query)
        
        # Select top N
        top_results = ranked_results[:TOP_N_TO_DOWNLOAD]
        logger.info(f"   Selected top {len(top_results)} results")
        
        # Extract URLs
        urls = [result['url'] for result, score in top_results]
        
        # Download
        logger.info(f"\n📥 Downloading {len(urls)} URLs...")
        downloaded = self.fetcher.fetch_batch(urls)
        
        successful_downloads = [d for d in downloaded if d['success']]
        logger.info(f"   Successfully downloaded: {len(successful_downloads)}/{len(urls)}")
        
        # Parse
        logger.info(f"\n📄 Parsing downloaded content...")
        parsed = self.parser.parse_batch(downloaded)
        
        successful_parses = [p for p in parsed if p['success']]
        logger.info(f"   Successfully parsed: {len(successful_parses)}/{len(downloaded)}")
        
        return successful_parses
    
    
    def _build_knowledge_graph(self, documents: List[Dict]) -> Dict:
        """Build knowledge graph from documents."""
        # Chunk
        logger.info("\n📦 Step 3.1: Chunking documents...")
        chunks = self.chunker.chunk_batch(documents)
        logger.info(f"   Created {len(chunks)} chunks")
        
        # Extract triples
        logger.info("\n🔍 Step 3.2: Extracting triples...")
        triples = self.triple_extractor.extract_from_chunks(chunks)
        logger.info(f"   Extracted {len(triples)} triples")
        
        if not triples:
            logger.warning("   No triples extracted!")
            return {
                "nodes": [],
                "edges": [],
                "metadata": {"error": "No triples extracted"}
            }
        
        # Resolve entities
        logger.info("\n🔗 Step 3.3: Resolving entities...")
        resolved_triples = self.entity_resolver.resolve(triples)
        
        # Build graph
        logger.info("\n🏗️  Step 3.4: Building graph structure...")
        graph = self.graph_builder.build(resolved_triples)
        
        return graph
    
    
    def save_results(self, results: Dict, output_dir: str = "output"):
        """Save pipeline results to files."""
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        keywords_safe = "_".join(results["keywords"])[:50]
        keywords_safe = "".join(c if c.isalnum() else "_" for c in keywords_safe)
        
        # Save complete results
        results_file = os.path.join(output_dir, f"{keywords_safe}_{timestamp}_results.json")
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"\n💾 Saved complete results: {results_file}")
        
        # Save graph
        if results.get("graph"):
            graph = results["graph"]
            
            # JSON
            graph_file = os.path.join(output_dir, f"{keywords_safe}_{timestamp}_graph.json")
            with open(graph_file, 'w') as f:
                json.dump(graph, f, indent=2)
            logger.info(f"💾 Saved graph JSON: {graph_file}")
            
            # Cypher
            cypher_file = os.path.join(output_dir, f"{keywords_safe}_{timestamp}_graph.cypher")
            cypher_export = self.graph_builder.export_to_format(graph, "cypher")
            with open(cypher_file, 'w') as f:
                f.write(cypher_export)
            logger.info(f"💾 Saved Cypher export: {cypher_file}")
            
            # GEXF
            gexf_file = os.path.join(output_dir, f"{keywords_safe}_{timestamp}_graph.gexf")
            gexf_export = self.graph_builder.export_to_format(graph, "gexf")
            with open(gexf_file, 'w') as f:
                f.write(gexf_export)
            logger.info(f"💾 Saved GEXF export: {gexf_file}")


# ============================================================================
# CLI
# ============================================================================

def main():
    """Main entry point."""
    print("="*80)
    print("KNOWLEDGE GRAPH GENERATION PIPELINE")
    print("="*80)
    
    print("\n📝 Enter your keywords (comma-separated):")
    print("   Examples:")
    print("   • quantum computing, healthcare applications")
    print("   • Lionel Messi, football, Argentina")
    print("   • Indian cuisine, recipes, spices")
    print("   • machine learning, algorithms, neural networks")
    
    if len(sys.argv) > 1:
        keywords_input = " ".join(sys.argv[1:])
        print(f"\n📝 Keywords from command line: '{keywords_input}'")
    else:
        keywords_input = input("\n> ").strip()
        
        if not keywords_input:
            print("\n❌ No keywords provided. Exiting.")
            return
    
    # Parse keywords
    keywords = [k.strip() for k in keywords_input.split(',') if k.strip()]
    
    if not keywords:
        print("\n❌ No valid keywords. Exiting.")
        return
    
    print(f"\n✅ Parsed {len(keywords)} keywords:")
    for i, kw in enumerate(keywords, 1):
        print(f"   {i}. {kw}")
    
    # Rounds
    rounds_input = input("\n🔄 Number of search rounds (1 or 2, default=2): ").strip()
    max_rounds = int(rounds_input) if rounds_input in ['1', '2'] else 2
    
    # Initialize
    print("\n" + "="*80)
    print("INITIALIZING PIPELINE...")
    print("="*80)
    
    pipeline = KnowledgeGraphPipeline()
    
    # Run
    print("\n" + "="*80)
    print("RUNNING PIPELINE...")
    print("="*80)
    
    results = pipeline.run(keywords, max_rounds=max_rounds)
    
    # Summary
    print("\n" + "="*80)
    print("PIPELINE SUMMARY")
    print("="*80)
    
    if results.get("graph"):
        graph = results["graph"]
        print(f"\n✅ SUCCESS!")
        print(f"\n📊 Results:")
        print(f"   Keywords: {', '.join(results['keywords'])}")
        print(f"   Total Time: {results['statistics']['total_time_seconds']:.2f}s")
        print(f"   Search Rounds: {results['statistics']['total_rounds']}")
        print(f"   Documents: {results['statistics']['total_documents']}")
        print(f"   Graph Nodes: {results['statistics']['graph_nodes']}")
        print(f"   Graph Edges: {results['statistics']['graph_edges']}")
        
        if graph['nodes']:
            print(f"\n🔵 Sample Nodes (top 10):")
            for node in sorted(graph['nodes'], key=lambda n: n['properties']['importance'], reverse=True)[:10]:
                print(f"   • {node['label']} ({node['type']}) - importance: {node['properties']['importance']}")
        
        if graph['edges']:
            print(f"\n🔗 Sample Edges (top 10):")
            for edge in graph['edges'][:10]:
                source_label = next((n['label'] for n in graph['nodes'] if n['id'] == edge['source']), '?')
                target_label = next((n['label'] for n in graph['nodes'] if n['id'] == edge['target']), '?')
                print(f"   {source_label} --[{edge['relation']}]--> {target_label}")
    else:
        print(f"\n❌ FAILED")
        if results.get("errors"):
            print(f"\nErrors:")
            for error in results["errors"]:
                print(f"   • {error}")
    
    # Save
    save = input("\n💾 Save results to files? (y/n, default=y): ").strip().lower()
    
    if save != 'n':
        pipeline.save_results(results)
        print("\n✅ Results saved to 'output/' directory")
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
