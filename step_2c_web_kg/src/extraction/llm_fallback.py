"""
LLM-based extraction fallback for complex cases
"""

import asyncio
import aiohttp
from typing import List, Optional, Dict
import json
import logging

from ..models.content import Passage
from ..models.extraction import ExtractedEntity, ExtractedRelation, Triple, ExtractionMethod

logger = logging.getLogger(__name__)


class LLMExtractor:
    """
    LLM-based entity and relation extraction fallback.
    Used when traditional NER/RE methods have low confidence.
    """
    
    def __init__(self, config: dict):
        """
        Initialize LLM extractor.
        
        Args:
            config: Configuration with LLM settings (model, API key, etc.)
        """
        self.config = config
        self.enabled = config.get('enabled', False)
        self.model = config.get('model', 'gpt-4o-mini')
        self.api_key = config.get('api_key')
        self.max_tokens = config.get('max_tokens', 500)
        
        if self.enabled and not self.api_key:
            logger.warning("LLM extraction enabled but no API key provided")
            self.enabled = False
        
        logger.info(f"LLMExtractor initialized: enabled={self.enabled}")
    
    async def extract_triples(self, passage: Passage) -> List[Triple]:
        """
        Extract triples directly from passage using LLM.
        
        Args:
            passage: Passage to extract from
        
        Returns:
            List of Triple objects
        """
        if not self.enabled:
            return []
        
        # Build prompt
        prompt = self._build_extraction_prompt(passage.text)
        
        try:
            # Call LLM API
            response = await self._call_llm_api(prompt)
            
            # Parse response
            triples = self._parse_llm_response(response, passage)
            
            logger.debug(f"LLM extracted {len(triples)} triples from passage {passage.passage_id}")
            return triples
        
        except Exception as e:
            logger.error(f"LLM extraction failed: {e}")
            return []
    
    def _build_extraction_prompt(self, text: str) -> str:
        """Build prompt for LLM extraction"""
        prompt = f"""Extract knowledge triples from the following text. 
For each triple, identify:
- head: The subject entity
- relation: The relationship type (use: LOCATED_IN, PART_OF, CAUSES, INCREASES, DECREASES, TREATS, REVIEWS, SELLS, EMPLOYS, or a descriptive verb)
- tail: The object entity

Return ONLY a JSON array of triples with no additional text or markdown.
Each triple should have: {{"head": "...", "relation": "...", "tail": "...", "evidence": "..."}}

Text:
{text}

JSON:"""
        return prompt
    
    async def _call_llm_api(self, prompt: str) -> str:
        """
        Call OpenAI API (or compatible endpoint).
        
        Args:
            prompt: Extraction prompt
        
        Returns:
            LLM response text
        """
        url = "https://api.openai.com/v1/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a knowledge extraction system. Extract structured triples from text and return them as JSON."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.1,
            "max_tokens": self.max_tokens
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=headers, json=payload, timeout=30) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"LLM API error {response.status}: {error_text}")
                
                data = await response.json()
                return data['choices'][0]['message']['content']
    
    def _parse_llm_response(self, response: str, passage: Passage) -> List[Triple]:
        """
        Parse LLM response into Triple objects.
        
        Args:
            response: LLM response text
            passage: Source passage
        
        Returns:
            List of Triple objects
        """
        triples = []
        
        try:
            # Remove markdown code blocks if present
            response = response.strip()
            if response.startswith('```'):
                response = response.split('```')[1]
                if response.startswith('json'):
                    response = response[4:]
            response = response.strip()
            
            # Parse JSON
            data = json.loads(response)
            
            if not isinstance(data, list):
                logger.warning("LLM response is not a JSON array")
                return []
            
            # Create Triple objects
            for i, item in enumerate(data):
                if not isinstance(item, dict):
                    continue
                
                head = item.get('head', '').strip()
                relation = item.get('relation', '').strip()
                tail = item.get('tail', '').strip()
                evidence = item.get('evidence', '').strip()
                
                if not (head and relation and tail):
                    continue
                
                triple_id = f"{passage.passage_id}_llm_triple{i}"
                
                triple = Triple(
                    triple_id=triple_id,
                    head=head,
                    relation=relation,
                    tail=tail,
                    head_entity_id=f"{triple_id}_head",
                    relation_id=f"{triple_id}_rel",
                    tail_entity_id=f"{triple_id}_tail",
                    confidence=0.75,  # LLM confidence
                    passage_id=passage.passage_id,
                    url=passage.url,
                    evidence_text=evidence or f"{head} {relation} {tail}",
                    context=passage.text[:200],  # First 200 chars for context
                    title=passage.title,
                    author=passage.author,
                    publish_date=passage.publish_date,
                    domain=passage.domain,
                    passage_index=passage.passage_index
                )
                
                triples.append(triple)
        
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {e}")
            logger.debug(f"Response was: {response[:200]}")
        except Exception as e:
            logger.error(f"Error parsing LLM response: {e}")
        
        return triples