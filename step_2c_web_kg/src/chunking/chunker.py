"""
Main passage chunker - splits text into 500-1000 token passages
"""

from typing import List, Optional
import logging

from ..models.content import DownloadedContent, ExtractedContent, Passage, PassageCollection
from .tokenizer import Tokenizer, TokenCounter
from .extractor import ContentExtractor

logger = logging.getLogger(__name__)


class PassageChunker:
    """
    Chunks extracted content into passages of 500-1000 tokens.
    Maintains span-level provenance for each passage.
    """
    
    def __init__(self, config: dict):
        """
        Initialize passage chunker.
        
        Args:
            config: Configuration dict with min/max tokens, overlap, tokenizer
        """
        self.config = config
        self.min_tokens = config.get('min_tokens', 500)
        self.max_tokens = config.get('max_tokens', 1000)
        self.overlap_tokens = config.get('overlap_tokens', 100)
        
        # Initialize tokenizer
        tokenizer_method = config.get('tokenizer', 'gpt2')
        self.tokenizer = Tokenizer(method=tokenizer_method)
        
        # Initialize content extractor
        self.extractor = ContentExtractor()
        
        logger.info(
            f"PassageChunker initialized: "
            f"tokens=[{self.min_tokens}, {self.max_tokens}], "
            f"overlap={self.overlap_tokens}"
        )
    
    def process_batch(
        self,
        downloaded_batch: List[DownloadedContent]
    ) -> PassageCollection:
        """
        Process a batch of downloaded content into passages.
        
        Args:
            downloaded_batch: List of downloaded content
        
        Returns:
            PassageCollection with all passages
        """
        logger.info(f"Processing {len(downloaded_batch)} documents into passages")
        
        all_passages = []
        session_id = downloaded_batch[0].result_id.split('_')[0] if downloaded_batch else "unknown"
        
        for downloaded in downloaded_batch:
            # Extract clean content
            extracted = self.extractor.extract(downloaded)
            
            if not extracted:
                logger.debug(f"Skipping {downloaded.url} - extraction failed")
                continue
            
            # Chunk into passages
            passages = self._chunk_document(extracted)
            all_passages.extend(passages)
            
            logger.debug(f"Created {len(passages)} passages from {downloaded.url}")
        
        # Build collection
        collection = PassageCollection(
            session_id=session_id,
            passages=all_passages,
            total_passages=len(all_passages),
            total_tokens=sum(p.token_count for p in all_passages),
            unique_urls=len(set(p.url for p in all_passages))
        )
        
        # Compute statistics
        if all_passages:
            passage_lengths = [p.token_count for p in all_passages]
            collection.avg_passage_length = sum(passage_lengths) / len(passage_lengths)
            collection.min_passage_length = min(passage_lengths)
            collection.max_passage_length = max(passage_lengths)
        
        logger.info(
            f"Created {collection.total_passages} passages, "
            f"total {collection.total_tokens} tokens, "
            f"avg {collection.avg_passage_length:.0f} tokens/passage"
        )
        
        return collection
    
    def _chunk_document(self, extracted: ExtractedContent) -> List[Passage]:
        """
        Chunk a single document into passages.
        
        Args:
            extracted: Extracted content
        
        Returns:
            List of Passage objects
        """
        text = extracted.text
        passages = []
        
        # Split text into sentences first (for better boundary detection)
        sentences = self._split_into_sentences(text)
        
        current_passage_sentences = []
        current_passage_tokens = 0
        current_passage_start = 0
        passage_index = 0
        
        for sentence in sentences:
            sentence_tokens = self.tokenizer.count_tokens(sentence)
            
            # Check if adding this sentence would exceed max_tokens
            if current_passage_tokens + sentence_tokens > self.max_tokens and current_passage_sentences:
                # Create passage from accumulated sentences
                passage = self._create_passage(
                    extracted=extracted,
                    sentences=current_passage_sentences,
                    passage_index=passage_index,
                    start_char=current_passage_start
                )
                passages.append(passage)
                passage_index += 1
                
                # Start new passage with overlap
                # Keep last few sentences for context (overlap)
                overlap_sentences = self._get_overlap_sentences(
                    current_passage_sentences,
                    self.overlap_tokens
                )
                
                current_passage_sentences = overlap_sentences + [sentence]
                current_passage_tokens = sum(
                    self.tokenizer.count_tokens(s) for s in current_passage_sentences
                )
                
                # Update start position
                if overlap_sentences:
                    # Find where overlap starts in original text
                    overlap_text = ' '.join(overlap_sentences)
                    current_passage_start = text.find(overlap_text, current_passage_start)
                else:
                    current_passage_start = text.find(sentence, current_passage_start)
            else:
                # Add sentence to current passage
                current_passage_sentences.append(sentence)
                current_passage_tokens += sentence_tokens
        
        # Create final passage
        if current_passage_sentences:
            passage = self._create_passage(
                extracted=extracted,
                sentences=current_passage_sentences,
                passage_index=passage_index,
                start_char=current_passage_start
            )
            passages.append(passage)
        
        # Link passages (for context)
        for i, passage in enumerate(passages):
            if i > 0:
                passage.previous_passage_id = passages[i-1].passage_id
            if i < len(passages) - 1:
                passage.next_passage_id = passages[i+1].passage_id
        
        return passages
    
    def _create_passage(
        self,
        extracted: ExtractedContent,
        sentences: List[str],
        passage_index: int,
        start_char: int
    ) -> Passage:
        """
        Create a Passage object from sentences.
        
        Args:
            extracted: Source extracted content
            sentences: List of sentences in this passage
            passage_index: Index of this passage in document
            start_char: Starting character position in original text
        
        Returns:
            Passage object
        """
        # Combine sentences
        passage_text = ' '.join(sentences)
        
        # Count tokens
        token_count = self.tokenizer.count_tokens(passage_text)
        
        # Find exact span in original text
        end_char = start_char + len(passage_text)
        
        # Build passage ID
        passage_id = f"{extracted.content_id}_p{passage_index}"
        
        # Build provenance
        provenance = {
            'source_url': extracted.downloaded_content.url,
            'domain': extracted.downloaded_content.final_url.split('/')[2] if '/' in extracted.downloaded_content.final_url else '',
            'title': extracted.title,
            'author': extracted.author,
            'publish_date': extracted.publish_date.isoformat() if extracted.publish_date else None,
            'extraction_method': extracted.extraction_method,
            'passage_index': passage_index,
            'char_span': (start_char, end_char)
        }
        
        return Passage(
            passage_id=passage_id,
            content_id=extracted.content_id,
            url=extracted.downloaded_content.url,
            text=passage_text,
            token_count=token_count,
            passage_index=passage_index,
            start_char=start_char,
            end_char=end_char,
            title=extracted.title,
            author=extracted.author,
            publish_date=extracted.publish_date,
            domain=provenance['domain'],
            provenance=provenance
        )
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text: Text to split
        
        Returns:
            List of sentences
        """
        # Simple sentence splitting (can be improved with NLTK or spaCy)
        import re
        
        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Filter out very short sentences (likely noise)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        
        return sentences
    
    def _get_overlap_sentences(
        self,
        sentences: List[str],
        target_overlap_tokens: int
    ) -> List[str]:
        """
        Get last N sentences that fit within overlap token budget.
        
        Args:
            sentences: List of sentences
            target_overlap_tokens: Target token count for overlap
        
        Returns:
            List of sentences for overlap
        """
        overlap_sentences = []
        overlap_tokens = 0
        
        # Work backwards from end
        for sentence in reversed(sentences):
            sentence_tokens = self.tokenizer.count_tokens(sentence)
            if overlap_tokens + sentence_tokens <= target_overlap_tokens:
                overlap_sentences.insert(0, sentence)
                overlap_tokens += sentence_tokens
            else:
                break
        
        return overlap_sentences