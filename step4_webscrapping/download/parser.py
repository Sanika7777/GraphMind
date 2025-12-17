"""
Content Parser
==============
Extracts clean text from downloaded web content.

WHY: Downloaded HTML has ads, scripts, navigation, etc.
     We need ONLY the main article content for knowledge graph.

Supports:
- HTML pages (uses BeautifulSoup + readability)
- PDF files (uses PyPDF2)
- Plain text
"""

from bs4 import BeautifulSoup
from readability import Document
from typing import Optional, Dict
import logging
import re

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ContentParser:
    """
    Parses downloaded content and extracts clean text.
    
    Usage:
        parser = ContentParser()
        
        # Parse HTML
        clean_text = parser.parse(html_content, "text/html")
        
        # Parse multiple documents
        texts = parser.parse_batch(downloaded_contents)
    """
    
    def __init__(self):
        """Initialize parser."""
        logger.info("✅ ContentParser initialized")
    
    
    def parse(self, content: bytes, content_type: str) -> Dict:
        """
        Parse content and extract clean text.
        
        Args:
            content: Raw bytes from fetcher
            content_type: MIME type (e.g., "text/html", "application/pdf")
            
        Returns:
            {
                "text": "Clean extracted text...",
                "title": "Article title",
                "paragraphs": ["Para 1", "Para 2", ...],
                "word_count": 1234,
                "success": True/False,
                "error": "error message" (if failed)
            }
        """
        logger.debug(f"📄 Parsing content type: {content_type}")
        
        try:
            # Route to appropriate parser
            if 'html' in content_type.lower():
                return self._parse_html(content)
            elif 'pdf' in content_type.lower():
                return self._parse_pdf(content)
            elif 'text' in content_type.lower():
                return self._parse_text(content)
            else:
                return self._error_result(f"Unsupported content type: {content_type}")
                
        except Exception as e:
            logger.error(f"❌ Parse error: {str(e)[:80]}")
            return self._error_result(str(e))
    
    
    def _parse_html(self, content: bytes) -> Dict:
        """Parse HTML and extract main content with proper spacing."""
        logger.debug("   Parsing HTML...")
        
        html = content.decode('utf-8', errors='ignore')
        doc = Document(html)
        title = doc.title()
        article_html = doc.summary()
        
        soup = BeautifulSoup(article_html, 'html.parser')
        
        # Remove unwanted elements
        for element in soup(['script', 'style', 'nav', 'footer', 'aside', 'header', 'iframe', 'noscript']):
            element.decompose()
        
        # Extract text with proper spacing
        paragraphs = []
        for element in soup.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'blockquote']):
            text = element.get_text(separator=' ', strip=True)
            if text and len(text) > 20:
                paragraphs.append(text)
        
        # Fallback if nothing found
        if not paragraphs:
            full_text = soup.get_text(separator=' ', strip=True)
            paragraphs = [p.strip() for p in full_text.split('\n') if len(p.strip()) > 20]
        
        full_text = '\n\n'.join(paragraphs)
        full_text = self._clean_text(full_text)
        word_count = len(full_text.split())
        
        logger.debug(f"   ✅ Extracted {word_count} words, {len(paragraphs)} paragraphs")
        
        return {
            "text": full_text,
            "title": title,
            "paragraphs": paragraphs,
            "word_count": word_count,
            "success": True,
            "error": None
        }


    def _clean_text(self, text: str) -> str:
        """Clean text while preserving proper spacing."""
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        
        # Replace multiple newlines with double newline
        text = re.sub(r'\n+', '\n\n', text)
        
        # Remove spaces before punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        
        return text.strip()


    
    
    def _parse_pdf(self, content: bytes) -> Dict:
        """
        Parse PDF and extract text.
        
        Note: Requires PyPDF2 (pip install PyPDF2)
        """
        logger.debug("   Parsing PDF...")
        
        try:
            import PyPDF2
            from io import BytesIO
            
            # Create PDF reader
            pdf_file = BytesIO(content)
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            
            # Extract text from all pages
            paragraphs = []
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    # Split into paragraphs
                    paras = [p.strip() for p in text.split('\n\n') if p.strip()]
                    paragraphs.extend(paras)
            
            # Combine
            full_text = '\n\n'.join(paragraphs)
            full_text = self._clean_text(full_text)
            
            # Try to get title (from metadata)
            title = pdf_reader.metadata.get('/Title', 'Untitled') if pdf_reader.metadata else 'Untitled'
            
            word_count = len(full_text.split())
            
            logger.debug(f"   ✅ Extracted {word_count} words from {len(pdf_reader.pages)} pages")
            
            return {
                "text": full_text,
                "title": title,
                "paragraphs": paragraphs,
                "word_count": word_count,
                "success": True,
                "error": None
            }
            
        except ImportError:
            return self._error_result("PyPDF2 not installed. Run: pip install PyPDF2")
        except Exception as e:
            return self._error_result(f"PDF parse error: {str(e)}")
    
    
    def _parse_text(self, content: bytes) -> Dict:
        """Parse plain text."""
        logger.debug("   Parsing plain text...")
        
        text = content.decode('utf-8', errors='ignore')
        text = self._clean_text(text)
        
        # Split into paragraphs
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        word_count = len(text.split())
        
        return {
            "text": text,
            "title": "Plain Text Document",
            "paragraphs": paragraphs,
            "word_count": word_count,
            "success": True,
            "error": None
        }
    
    
    def _clean_text(self, text: str) -> str:
        """
        Clean up extracted text.
        
        - Remove extra whitespace
        - Remove special characters
        - Normalize line breaks
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters (keep alphanumeric, punctuation, spaces)
        text = re.sub(r'[^\w\s.,!?;:()\-\'"]+', '', text)
        
        # Normalize line breaks
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        return text.strip()
    
    
    def parse_batch(self, downloaded_contents: list) -> list:
        """
        Parse multiple downloaded contents.
        
        Args:
            downloaded_contents: List of dicts from fetcher.fetch_batch()
            
        Returns:
            List of parsed results
        """
        logger.info(f"📄 Parsing {len(downloaded_contents)} documents...")
        
        results = []
        successful = 0
        
        for i, download in enumerate(downloaded_contents, 1):
            if not download['success']:
                logger.warning(f"   [{i}/{len(downloaded_contents)}] Skipped (download failed)")
                results.append(self._error_result("Download failed"))
                continue
            
            logger.info(f"   [{i}/{len(downloaded_contents)}] Parsing {download.get('content_type', 'unknown')}...")
            
            parsed = self.parse(download['content'], download['content_type'])
            
            # Add URL to result
            parsed['url'] = download['url']
            results.append(parsed)
            
            if parsed['success']:
                successful += 1
                logger.info(f"      ✅ {parsed['word_count']} words")
        
        logger.info(f"✅ Parsing complete: {successful}/{len(downloaded_contents)} successful")
        
        return results
    
    
    def _error_result(self, error_msg: str) -> Dict:
        """Create error result dict."""
        return {
            "text": "",
            "title": "",
            "paragraphs": [],
            "word_count": 0,
            "success": False,
            "error": error_msg
        }
