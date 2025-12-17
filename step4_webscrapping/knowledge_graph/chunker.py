"""
Splits documents into chunks for processing.
LLMs/models have token limits (can't process 10,000 word documents at once)
"""

from typing import List, Dict
import logging

# Import config
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CHUNK_SIZE, CHUNK_OVERLAP

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TextChunker:
    """
    Splits text into chunks for processing.
    
    Usage:
        chunker = TextChunker(chunk_size=512, overlap=50)
        
        # Chunk a single document
        chunks = chunker.chunk_document(document)
        
        # Chunk multiple documents
        all_chunks = chunker.chunk_batch(documents)
    """
    
    def __init__(self, chunk_size: int = None, overlap: int = None):
        """
        Initialize chunker.
        
        Args:
            chunk_size: Target tokens per chunk (default from config)
            overlap: Overlap tokens between chunks (default from config)
        """
        self.chunk_size = chunk_size or CHUNK_SIZE
        self.overlap = overlap or CHUNK_OVERLAP
        
        logger.info(f"✅ TextChunker initialized (size={self.chunk_size}, overlap={self.overlap})")
    
    
    def chunk_document(self, document: Dict) -> List[Dict]:
        """
        Chunk a single document.
        
        Args:
            document: Parsed document from parser
                     {"text": "...", "paragraphs": [...], "url": "..."}
        
        Returns:
            List of chunks:
            [
                {
                    "text": "chunk text...",
                    "source_url": "https://...",
                    "source_title": "...",
                    "chunk_id": 0,
                    "word_count": 450
                },
                ...
            ]
        """
        paragraphs = document.get('paragraphs', [])
        url = document.get('url', '')
        title = document.get('title', 'Untitled')
        
        if not paragraphs:
            logger.warning(f"   No paragraphs in document: {title}")
            return []
        
        # Estimate tokens (rough: 1 token ≈ 0.75 words)
        def estimate_tokens(text: str) -> int:
            return int(len(text.split()) * 0.75)
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for para in paragraphs:
            para_tokens = estimate_tokens(para)
            
            # If adding this paragraph exceeds chunk size
            if current_tokens + para_tokens > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = '\n\n'.join(current_chunk)
                chunks.append({
                    "text": chunk_text,
                    "source_url": url,
                    "source_title": title,
                    "chunk_id": len(chunks),
                    "word_count": len(chunk_text.split()),
                    "token_count": current_tokens
                })
                
                # Start new chunk with overlap
                # Keep last paragraph for context (overlap)
                if self.overlap > 0 and current_chunk:
                    last_para = current_chunk[-1]
                    last_para_tokens = estimate_tokens(last_para)
                    
                    if last_para_tokens <= self.overlap:
                        current_chunk = [last_para]
                        current_tokens = last_para_tokens
                    else:
                        current_chunk = []
                        current_tokens = 0
                else:
                    current_chunk = []
                    current_tokens = 0
            
            # Add paragraph to current chunk
            current_chunk.append(para)
            current_tokens += para_tokens
        
        # Add final chunk if any
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            chunks.append({
                "text": chunk_text,
                "source_url": url,
                "source_title": title,
                "chunk_id": len(chunks),
                "word_count": len(chunk_text.split()),
                "token_count": estimate_tokens(chunk_text)
            })
        
        logger.debug(f"   Chunked '{title[:50]}...' into {len(chunks)} chunks")
        
        return chunks
    
    
    def chunk_batch(self, documents: List[Dict]) -> List[Dict]:
        """
        Chunk multiple documents.
        
        Args:
            documents: List of parsed documents
            
        Returns:
            Flattened list of all chunks from all documents
        """
        logger.info(f"📦 Chunking {len(documents)} documents...")
        
        all_chunks = []
        
        for i, doc in enumerate(documents, 1):
            if not doc.get('success', False):
                logger.warning(f"   [{i}/{len(documents)}] Skipped (parse failed)")
                continue
            
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
            
            logger.info(f"   [{i}/{len(documents)}] {len(chunks)} chunks from '{doc.get('title', 'Unknown')[:40]}...'")
        
        logger.info(f"✅ Total chunks created: {len(all_chunks)}")
        
        return all_chunks
