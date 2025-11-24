"""
Tokenizer for counting tokens in passages
"""

from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class Tokenizer:
    """
    Tokenizer for counting tokens.
    Supports multiple tokenization methods.
    """
    
    def __init__(self, method: str = 'gpt2'):
        """
        Initialize tokenizer.
        
        Args:
            method: Tokenization method ('gpt2', 'tiktoken', 'spacy', 'simple')
        """
        self.method = method
        self.tokenizer = None
        self._load_tokenizer()
        
        logger.info(f"Tokenizer initialized with method: {method}")
    
    def _load_tokenizer(self):
        """Load the appropriate tokenizer"""
        if self.method == 'gpt2':
            try:
                from transformers import GPT2TokenizerFast
                self.tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
                logger.info("Loaded GPT-2 tokenizer")
            except Exception as e:
                logger.warning(f"Failed to load GPT-2 tokenizer: {e}, falling back to simple")
                self.method = 'simple'
        
        elif self.method == 'tiktoken':
            try:
                import tiktoken
                self.tokenizer = tiktoken.get_encoding("cl100k_base")
                logger.info("Loaded tiktoken tokenizer")
            except Exception as e:
                logger.warning(f"Failed to load tiktoken: {e}, falling back to simple")
                self.method = 'simple'
        
        elif self.method == 'spacy':
            try:
                import spacy
                self.tokenizer = spacy.load('en_core_web_sm')
                logger.info("Loaded spaCy tokenizer")
            except Exception as e:
                logger.warning(f"Failed to load spaCy: {e}, falling back to simple")
                self.method = 'simple'
        
        elif self.method == 'simple':
            self.tokenizer = None
            logger.info("Using simple whitespace tokenizer")
        
        else:
            logger.warning(f"Unknown tokenizer method: {self.method}, using simple")
            self.method = 'simple'
            self.tokenizer = None
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text.
        
        Args:
            text: Text to tokenize
        
        Returns:
            Number of tokens
        """
        if not text:
            return 0
        
        if self.method == 'gpt2':
            return len(self.tokenizer.encode(text))
        
        elif self.method == 'tiktoken':
            return len(self.tokenizer.encode(text))
        
        elif self.method == 'spacy':
            doc = self.tokenizer(text)
            return len(doc)
        
        else:  # simple
            return len(text.split())
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into list of tokens.
        
        Args:
            text: Text to tokenize
        
        Returns:
            List of tokens
        """
        if not text:
            return []
        
        if self.method == 'gpt2':
            token_ids = self.tokenizer.encode(text)
            return self.tokenizer.convert_ids_to_tokens(token_ids)
        
        elif self.method == 'tiktoken':
            token_ids = self.tokenizer.encode(text)
            return [self.tokenizer.decode([tid]) for tid in token_ids]
        
        elif self.method == 'spacy':
            doc = self.tokenizer(text)
            return [token.text for token in doc]
        
        else:  # simple
            return text.split()
    
    def get_token_spans(self, text: str) -> List[tuple[int, int]]:
        """
        Get character spans for each token.
        
        Args:
            text: Text to tokenize
        
        Returns:
            List of (start, end) character positions for each token
        """
        if self.method == 'spacy':
            doc = self.tokenizer(text)
            return [(token.idx, token.idx + len(token.text)) for token in doc]
        
        else:
            # Simple whitespace-based spans
            spans = []
            tokens = text.split()
            pos = 0
            
            for token in tokens:
                start = text.find(token, pos)
                if start >= 0:
                    end = start + len(token)
                    spans.append((start, end))
                    pos = end
            
            return spans


class TokenCounter:
    """
    Fast token counter without full tokenization.
    Useful for chunking decisions.
    """
    
    @staticmethod
    def estimate_tokens(text: str, method: str = 'words') -> int:
        """
        Quickly estimate token count.
        
        Args:
            text: Text to estimate
            method: Estimation method ('words', 'chars')
        
        Returns:
            Estimated token count
        """
        if method == 'words':
            # Simple word count (usually close to token count)
            return len(text.split())
        
        elif method == 'chars':
            # Character-based estimation (1 token ≈ 4 characters for English)
            return len(text) // 4
        
        else:
            return len(text.split())