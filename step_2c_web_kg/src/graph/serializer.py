"""
Graph serialization utilities
"""

import pickle
import json
from pathlib import Path
import logging

from ..models.web_kg import WebKG

logger = logging.getLogger(__name__)


class GraphSerializer:
    """
    Serializes Web-KG to various formats.
    """
    
    @staticmethod
    def save_pickle(web_kg: WebKG, filepath: str):
        """
        Save Web-KG as pickle file.
        
        Args:
            web_kg: Web Knowledge Graph
            filepath: Output file path
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(web_kg, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        logger.info(f"Saved Web-KG to {filepath}")
    
    @staticmethod
    def load_pickle(filepath: str) -> WebKG:
        """
        Load Web-KG from pickle file.
        
        Args:
            filepath: Input file path
        
        Returns:
            WebKG object
        """
        with open(filepath, 'rb') as f:
            web_kg = pickle.load(f)
        
        logger.info(f"Loaded Web-KG from {filepath}")
        return web_kg
    
    @staticmethod
    def save_json(web_kg: WebKG, filepath: str):
        """
        Save Web-KG as JSON file.
        
        Args:
            web_kg: Web Knowledge Graph
            filepath: Output file path
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to dict
        data = web_kg.to_dict()
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"Saved Web-KG to {filepath}")
    
    @staticmethod
    def save_graphml(web_kg: WebKG, filepath: str):
        """
        Save Web-KG as GraphML file (for visualization).
        
        Args:
            web_kg: Web Knowledge Graph
            filepath: Output file path
        """
        import networkx as nx
        
        # Convert to NetworkX
        G = web_kg.to_networkx()
        
        # Save as GraphML
        nx.write_graphml(G, filepath)
        
        logger.info(f"Saved Web-KG to {filepath} (GraphML)")