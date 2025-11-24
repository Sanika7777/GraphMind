"""
Provenance tracking utilities for passages
"""

from typing import Dict, Any, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class ProvenanceTracker:
    """
    Utilities for tracking and validating provenance information.
    """
    
    @staticmethod
    def create_provenance_record(
        url: str,
        domain: str,
        title: str,
        passage_id: str,
        passage_index: int,
        char_span: tuple[int, int],
        author: Optional[str] = None,
        publish_date: Optional[datetime] = None,
        extraction_method: str = "unknown",
        **kwargs
    ) -> Dict[str, Any]:
        """
        Create a standardized provenance record.
        
        Args:
            url: Source URL
            domain: Domain name
            title: Document title
            passage_id: Unique passage identifier
            passage_index: Index of passage in document
            char_span: (start, end) character positions
            author: Author name (optional)
            publish_date: Publication date (optional)
            extraction_method: Method used for extraction
            **kwargs: Additional provenance fields
        
        Returns:
            Provenance dictionary
        """
        record = {
            'source_url': url,
            'domain': domain,
            'title': title,
            'passage_id': passage_id,
            'passage_index': passage_index,
            'char_span': char_span,
            'extraction_method': extraction_method,
            'created_at': datetime.utcnow().isoformat()
        }
        
        if author:
            record['author'] = author
        if publish_date:
            record['publish_date'] = publish_date.isoformat()
        
        # Add any additional fields
        record.update(kwargs)
        
        return record
    
    @staticmethod
    def validate_provenance(provenance: Dict[str, Any]) -> tuple[bool, Optional[str]]:
        """
        Validate provenance record completeness.
        
        Args:
            provenance: Provenance dictionary
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        required_fields = ['source_url', 'domain', 'passage_id', 'char_span']
        
        for field in required_fields:
            if field not in provenance:
                return False, f"Missing required field: {field}"
        
        # Validate char_span format
        char_span = provenance.get('char_span')
        if not isinstance(char_span, (list, tuple)) or len(char_span) != 2:
            return False, "Invalid char_span format (must be [start, end])"
        
        start, end = char_span
        if not isinstance(start, int) or not isinstance(end, int):
            return False, "char_span values must be integers"
        
        if start < 0 or end < start:
            return False, "Invalid char_span values"
        
        return True, None