"""
Geographic proximity scoring component
"""

from typing import Optional, Dict, Tuple
import logging
from haversine import haversine, Unit
import re

logger = logging.getLogger(__name__)


class GeoProximityScorer:
    """
    Scores results based on geographic proximity to user location.
    Uses haversine distance for calculation.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize geo-proximity scorer.
        
        Args:
            config: Configuration dict with max_distance_km and decay_function
        """
        self.enabled = config.get('enabled', True)
        self.max_distance_km = config.get('max_distance_km', 50)
        self.decay_function = config.get('decay_function', 'inverse_square')
        
        logger.info(
            f"GeoProximityScorer initialized: enabled={self.enabled}, "
            f"max_distance={self.max_distance_km}km"
        )
    
    def score(
        self,
        user_lat: Optional[float],
        user_lon: Optional[float],
        result_location: Optional[str] = None,
        result_lat: Optional[float] = None,
        result_lon: Optional[float] = None
    ) -> Tuple[float, Dict]:
        """
        Compute geo-proximity score.
        
        Args:
            user_lat: User's latitude
            user_lon: User's longitude
            result_location: Location string from result (e.g., "New York, NY")
            result_lat: Result's latitude (if known)
            result_lon: Result's longitude (if known)
        
        Returns:
            Tuple of (score, breakdown_dict)
            - score: Proximity score [0, 1]
            - breakdown: Dict with scoring details
        """
        breakdown = {
            'enabled': self.enabled,
            'distance_km': None,
            'location_detected': False,
            'default_used': False
        }
        
        if not self.enabled:
            return 1.0, breakdown
        
        # Check if user location is available
        if user_lat is None or user_lon is None:
            breakdown['default_used'] = True
            return 0.8, breakdown  # Moderate default when no user location
        
        # Get result location
        if result_lat is None or result_lon is None:
            # Try to geocode location string
            if result_location:
                coords = self._geocode_location(result_location)
                if coords:
                    result_lat, result_lon = coords
                    breakdown['location_detected'] = True
        
        if result_lat is None or result_lon is None:
            # No location for result - return moderate score
            breakdown['default_used'] = True
            return 0.6, breakdown
        
        # Compute distance
        user_coords = (user_lat, user_lon)
        result_coords = (result_lat, result_lon)
        
        distance_km = haversine(user_coords, result_coords, unit=Unit.KILOMETERS)
        breakdown['distance_km'] = distance_km
        
        # Apply decay function
        if distance_km > self.max_distance_km:
            score = 0.0
        else:
            score = self._apply_decay(distance_km)
        
        return score, breakdown
    
    def _apply_decay(self, distance_km: float) -> float:
        """
        Apply decay function to distance.
        
        Args:
            distance_km: Distance in kilometers
        
        Returns:
            Decay score [0, 1]
        """
        if self.decay_function == 'linear':
            # Linear decay: 1.0 at 0km, 0.0 at max_distance
            return 1.0 - (distance_km / self.max_distance_km)
        
        elif self.decay_function == 'inverse_square':
            # Inverse square: 1 / (1 + (d/10)^2)
            normalized_distance = distance_km / 10.0
            return 1.0 / (1.0 + normalized_distance ** 2)
        
        elif self.decay_function == 'exponential':
            # Exponential decay: exp(-d / half_distance)
            import math
            half_distance = self.max_distance_km / 3.0
            return math.exp(-distance_km / half_distance)
        
        else:
            logger.warning(f"Unknown decay function: {self.decay_function}")
            return 1.0 - (distance_km / self.max_distance_km)
    
    def _geocode_location(self, location_str: str) -> Optional[Tuple[float, float]]:
        """
        Geocode a location string to (lat, lon).
        
        Args:
            location_str: Location string (e.g., "New York, NY")
        
        Returns:
            Tuple of (lat, lon) or None
        """
        try:
            from geopy.geocoders import Nominatim
            from geopy.exc import GeocoderTimedOut, GeocoderServiceError
            
            # Use Nominatim (OpenStreetMap) geocoder
            geolocator = Nominatim(user_agent="graphmind_step2c")
            
            location = geolocator.geocode(location_str, timeout=5)
            
            if location:
                return (location.latitude, location.longitude)
        
        except (GeocoderTimedOut, GeocoderServiceError) as e:
            logger.warning(f"Geocoding failed for '{location_str}': {e}")
        except Exception as e:
            logger.error(f"Geocoding error: {e}")
        
        return None