"""
Triple Extractor
================
Extracts knowledge triples (subject, relation, object) from text.

WHAT ARE TRIPLES?
Text: "IBM developed quantum computers"
Triple: (IBM, developed, quantum computers)

WHY TRIPLES?
Triples are the building blocks of knowledge graphs.
Each triple becomes edges and nodes in the graph.

METHODS USED:
1. SpaCy dependency parsing (lightweight, offline)
2. Pattern-based extraction (rule-based)
3. Optional: REBEL model (transformer-based, more accurate)

EXAMPLE:
Input: "Google acquired DeepMind for AI research in 2014"
Output:
  - (Google, acquired, DeepMind)
  - (DeepMind, used_for, AI research)
  - (acquisition, occurred_in, 2014)
"""

import spacy
from typing import List, Dict, Tuple, Optional
import logging
import re

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TripleExtractor:
    """
    Extracts knowledge triples from text chunks.
    
    Usage:
        extractor = TripleExtractor()
        
        # Extract from text
        triples = extractor.extract("IBM developed quantum computers")
        
        # Extract from chunks
        all_triples = extractor.extract_from_chunks(chunks)
    """
    
    def __init__(self, model: str = "en_core_web_sm"):
        """
        Initialize triple extractor.
        
        Args:
            model: SpaCy model to use
                  "en_core_web_sm" - small (12 MB, fast)
                  "en_core_web_md" - medium (40 MB, better accuracy)
                  "en_core_web_lg" - large (560 MB, best accuracy)
        """
        logger.info(f"🔧 Initializing TripleExtractor with {model}...")
        
        try:
            self.nlp = spacy.load(model)
            logger.info(f"✅ Loaded spaCy model: {model}")
        except OSError:
            logger.warning(f"⚠️  Model {model} not found. Downloading...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", model])
            self.nlp = spacy.load(model)
            logger.info(f"✅ Downloaded and loaded: {model}")
        
        # Relation patterns for rule-based extraction
        self.relation_patterns = self._load_relation_patterns()
        
        logger.info("✅ TripleExtractor initialized")
    
    
    def extract(self, text: str, method: str = "spacy") -> List[Dict]:
        """
        Extract triples from text.
        
        Args:
            text: Input text to extract from
            method: Extraction method
                   "spacy" - dependency parsing (default)
                   "patterns" - rule-based patterns
                   "both" - combine both methods
        
        Returns:
            List of triples:
            [
                {
                    "subject": "IBM",
                    "relation": "developed",
                    "object": "quantum computers",
                    "confidence": 0.85,
                    "source_text": "IBM developed quantum computers"
                },
                ...
            ]
        """
        if not text or len(text.strip()) < 10:
            return []
        
        # Process text with spaCy
        doc = self.nlp(text)
        
        triples = []
        
        if method in ["spacy", "both"]:
            spacy_triples = self._extract_with_spacy(doc)
            triples.extend(spacy_triples)
        
        if method in ["patterns", "both"]:
            pattern_triples = self._extract_with_patterns(doc)
            triples.extend(pattern_triples)
        
        # Deduplicate and clean
        triples = self._deduplicate_triples(triples)
        
        return triples
    
    
    def _extract_with_spacy(self, doc) -> List[Dict]:
        """
        Extract triples using spaCy dependency parsing.
        
        Strategy:
        1. Find subject (nsubj) and verb
        2. Find object (dobj, pobj, attr)
        3. Create triple (subject, verb, object)
        """
        triples = []
        
        # Process each sentence
        for sent in doc.sents:
            # Find verbs (potential relations)
            for token in sent:
                if token.pos_ == "VERB":
                    subject = None
                    obj = None
                    
                    # Find subject
                    for child in token.children:
                        if child.dep_ in ["nsubj", "nsubjpass"]:
                            subject = self._get_noun_phrase(child)
                    
                    # Find object
                    for child in token.children:
                        if child.dep_ in ["dobj", "attr", "pobj"]:
                            obj = self._get_noun_phrase(child)
                    
                    # Create triple if both subject and object found
                    if subject and obj:
                        triple = {
                            "subject": subject,
                            "relation": token.lemma_,  # Use lemma (base form)
                            "object": obj,
                            "confidence": 0.8,
                            "method": "spacy_dependency",
                            "source_text": sent.text
                        }
                        triples.append(triple)
        
        return triples
    
    
    def _extract_with_patterns(self, doc) -> List[Dict]:
        """
        Extract triples using predefined patterns.
        
        Patterns like:
        - "X is a Y" → (X, is_a, Y)
        - "X developed by Y" → (X, developed_by, Y)
        - "X used for Y" → (X, used_for, Y)
        """
        triples = []
        text = doc.text.lower()
        
        for pattern, relation in self.relation_patterns.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            
            for match in matches:
                groups = match.groups()
                if len(groups) >= 2:
                    subject = groups[0].strip()
                    obj = groups[1].strip()
                    
                    if subject and obj:
                        triple = {
                            "subject": subject,
                            "relation": relation,
                            "object": obj,
                            "confidence": 0.7,
                            "method": "pattern_matching",
                            "source_text": match.group(0)
                        }
                        triples.append(triple)
        
        return triples
    
    
    def _get_noun_phrase(self, token) -> str:
        """
        Extract full noun phrase from a token.
        
        Example:
        Token: "computers"
        Phrase: "quantum computers" (includes modifiers)
        """
        # Get the full noun phrase
        phrase_tokens = [token]
        
        # Add modifiers (adjectives, compounds, etc.)
        for child in token.children:
            if child.dep_ in ["compound", "amod", "det", "nummod"]:
                phrase_tokens.append(child)
        
        # Add children of children (nested modifiers)
        for child in token.children:
            if child.dep_ in ["prep"]:
                for grandchild in child.children:
                    if grandchild.dep_ == "pobj":
                        phrase_tokens.append(child)
                        phrase_tokens.append(grandchild)
        
        # Sort by position in sentence
        phrase_tokens.sort(key=lambda t: t.i)
        
        # Join tokens
        phrase = " ".join([t.text for t in phrase_tokens])
        
        return phrase.strip()
    
    
    def _load_relation_patterns(self) -> Dict[str, str]:
        """
        Load predefined relation extraction patterns.
        
        Returns dict: {regex_pattern: relation_name}
        """
        return {
            r'(.+?)\s+is\s+a\s+(.+?)[\.,;]': 'is_a',
            r'(.+?)\s+is\s+an\s+(.+?)[\.,;]': 'is_a',
            r'(.+?)\s+developed\s+by\s+(.+?)[\.,;]': 'developed_by',
            r'(.+?)\s+created\s+by\s+(.+?)[\.,;]': 'created_by',
            r'(.+?)\s+invented\s+by\s+(.+?)[\.,;]': 'invented_by',
            r'(.+?)\s+used\s+for\s+(.+?)[\.,;]': 'used_for',
            r'(.+?)\s+works\s+at\s+(.+?)[\.,;]': 'works_at',
            r'(.+?)\s+located\s+in\s+(.+?)[\.,;]': 'located_in',
            r'(.+?)\s+part\s+of\s+(.+?)[\.,;]': 'part_of',
            r'(.+?)\s+includes\s+(.+?)[\.,;]': 'includes',
            r'(.+?)\s+contains\s+(.+?)[\.,;]': 'contains',
            r'(.+?)\s+founded\s+in\s+(\d{4})': 'founded_in',
            r'(.+?)\s+acquired\s+(.+?)[\.,;]': 'acquired',
            r'(.+?)\s+causes\s+(.+?)[\.,;]': 'causes',
            r'(.+?)\s+enables\s+(.+?)[\.,;]': 'enables',
        }
    
    
    def _deduplicate_triples(self, triples: List[Dict]) -> List[Dict]:
        """
        Remove duplicate triples.
        
        Two triples are duplicates if they have same subject, relation, object
        (ignoring case and extra whitespace)
        """
        seen = set()
        unique_triples = []
        
        for triple in triples:
            # Create normalized key
            key = (
                triple['subject'].lower().strip(),
                triple['relation'].lower().strip(),
                triple['object'].lower().strip()
            )
            
            if key not in seen:
                seen.add(key)
                unique_triples.append(triple)
        
        return unique_triples
    
    
    def extract_from_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """
        Extract triples from multiple chunks.
        
        Args:
            chunks: List of chunks from TextChunker
            
        Returns:
            List of all triples with source metadata
        """
        logger.info(f"🔍 Extracting triples from {len(chunks)} chunks...")
        
        all_triples = []
        
        for i, chunk in enumerate(chunks, 1):
            text = chunk.get('text', '')
            
            if not text:
                continue
            
            # Extract triples
            triples = self.extract(text, method="both")
            
            # Add source metadata
            for triple in triples:
                triple['source_url'] = chunk.get('source_url', '')
                triple['source_title'] = chunk.get('source_title', '')
                triple['chunk_id'] = chunk.get('chunk_id', i-1)
            
            all_triples.extend(triples)
            
            if i % 10 == 0:
                logger.info(f"   Processed {i}/{len(chunks)} chunks ({len(all_triples)} triples so far)")
        
        logger.info(f"✅ Extracted {len(all_triples)} total triples")
        
        return all_triples
