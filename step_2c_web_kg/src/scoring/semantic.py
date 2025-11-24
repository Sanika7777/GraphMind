"""
Semantic matching scorer using BM25 and optional embeddings
"""

from typing import List, Dict, Tuple, Optional
import logging
from rank_bm25 import BM25Okapi
import numpy as np

logger = logging.getLogger(__name__)


class SemanticScorer:
    """
    Scores search results based on semantic match to query.
    Supports BM25, embeddings, and hybrid modes.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize semantic scorer.
        
        Args:
            config: Configuration dict with method, BM25 params, embedding model
        """
        self.config = config
        self.method = config.get('method', 'bm25')  # 'bm25', 'embedding', 'hybrid'
        
        # BM25 parameters
        self.bm25_k1 = config.get('bm25', {}).get('k1', 1.5)
        self.bm25_b = config.get('bm25', {}).get('b', 0.75)
        
        # Embedding model (lazy load)
        self.embedding_model = None
        self.embedding_model_name = config.get('embedding', {}).get('model')
        
        logger.info(f"SemanticScorer initialized with method='{self.method}'")
    
    def score(
        self,
        query_text: str,
        title: str,
        snippet: str
    ) -> Tuple[float, Dict]:
        """
        Compute semantic match score.
        
        Args:
            query_text: Original search query
            title: Result title
            snippet: Result snippet/description
        
        Returns:
            Tuple of (score, breakdown_dict)
            - score: Semantic match score [0, 1]
            - breakdown: Dict with scoring details
        """
        breakdown = {
            'method': self.method,
            'bm25_score': None,
            'embedding_score': None
        }
        
        if self.method == 'bm25':
            score = self._bm25_score(query_text, title, snippet)
            breakdown['bm25_score'] = score
            return score, breakdown
        
        elif self.method == 'embedding':
            score = self._embedding_score(query_text, title, snippet)
            breakdown['embedding_score'] = score
            return score, breakdown
        
        elif self.method == 'hybrid':
            bm25_score = self._bm25_score(query_text, title, snippet)
            embedding_score = self._embedding_score(query_text, title, snippet)
            
            # Weighted combination (60% BM25, 40% embedding)
            score = 0.6 * bm25_score + 0.4 * embedding_score
            
            breakdown['bm25_score'] = bm25_score
            breakdown['embedding_score'] = embedding_score
            
            return score, breakdown
        
        else:
            logger.warning(f"Unknown semantic method: {self.method}")
            return 0.5, breakdown
    
    def _bm25_score(self, query: str, title: str, snippet: str) -> float:
        """
        Compute BM25 score.
        
        Args:
            query: Search query
            title: Result title
            snippet: Result snippet
        
        Returns:
            Normalized BM25 score [0, 1]
        """
        # Tokenize
        query_tokens = self._tokenize(query)
        
        # Create corpus from title (weighted 2x) and snippet
        corpus_text = f"{title} {title} {snippet}"
        corpus_tokens = [self._tokenize(corpus_text)]
        
        # Compute BM25
        bm25 = BM25Okapi(
            corpus_tokens,
            k1=self.bm25_k1,
            b=self.bm25_b
        )
        
        scores = bm25.get_scores(query_tokens)
        
        if len(scores) == 0:
            return 0.0
        
        # Normalize score
        # BM25 scores are unbounded, so we use a sigmoid-like normalization
        raw_score = scores[0]
        normalized_score = raw_score / (raw_score + 10.0)  # Sigmoid normalization
        
        return min(1.0, normalized_score)
    
    def _embedding_score(self, query: str, title: str, snippet: str) -> float:
        """
        Compute embedding-based cosine similarity score.
        
        Args:
            query: Search query
            title: Result title
            snippet: Result snippet
        
        Returns:
            Cosine similarity score [0, 1]
        """
        # Lazy load embedding model
        if self.embedding_model is None:
            self._load_embedding_model()
        
        if self.embedding_model is None:
            # Fallback to BM25 if embedding model unavailable
            logger.warning("Embedding model unavailable, falling back to BM25")
            return self._bm25_score(query, title, snippet)
        
        try:
            # Combine title and snippet (title weighted more)
            doc_text = f"{title} {title} {snippet}"
            
            # Generate embeddings
            query_embedding = self.embedding_model.encode([query])[0]
            doc_embedding = self.embedding_model.encode([doc_text])[0]
            
            # Compute cosine similarity
            similarity = self._cosine_similarity(query_embedding, doc_embedding)
            
            # Normalize to [0, 1] (cosine is [-1, 1])
            normalized = (similarity + 1.0) / 2.0
            
            return normalized
        
        except Exception as e:
            logger.error(f"Embedding scoring failed: {e}")
            return 0.5
    
    def _load_embedding_model(self):
        """Lazy load sentence transformer model"""
        if not self.embedding_model_name:
            logger.warning("No embedding model specified in config")
            return
        
        try:
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            logger.info(f"Loaded embedding model: {self.embedding_model_name}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            self.embedding_model = None
    
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """
        Simple tokenization (lowercase, split on whitespace/punctuation).
        
        Args:
            text: Text to tokenize
        
        Returns:
            List of tokens
        """
        import re
        # Lowercase and split on non-alphanumeric
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens
    
    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Compute cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
        
        Returns:
            Cosine similarity [-1, 1]
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)