#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Amount normalization tool for English recipes.
"""

import re
from typing import Tuple, Optional

class AmountNormalizer:
    """Amount normalizer for common English quantity phrases."""
    
    def __init__(self):
        # Normalization mappings (English)
        self.amount_mappings = {
            # to taste / as needed
            "to taste": "to taste",
            "as needed": "as needed",
            "as required": "as needed",
            "optional": "optional",
            "if desired": "optional",
            # small amounts
            "a pinch": "pinch",
            "pinch": "pinch",
            "a dash": "dash",
            "dash": "dash",
            "a handful": "handful",
            "handful": "handful",
            "a few": "few",
            "few": "few",
            "several": "several",
            "some": "some",
            # common phrases
            "for serving": "for serving",
            "as garnish": "garnish"
        }
        
        # Estimated numeric values (rough heuristics)
        self.estimated_values = {
            "to taste": None,
            "as needed": None,
            "optional": None,
            "pinch": 1,
            "dash": 1,
            "handful": 15,
            "few": 3,
            "several": 5,
            "some": None,
            "for serving": None,
            "garnish": None
        }

    def _to_float(self, token: str) -> Optional[float]:
        token = token.strip()
        if not token:
            return None
        # Handle mixed fraction like "1 1/2"
        if " " in token and "/" in token:
            parts = token.split()
            if len(parts) == 2:
                try:
                    whole = float(parts[0])
                    num, den = parts[1].split("/", 1)
                    return whole + (float(num) / float(den))
                except Exception:
                    return None
        # Handle fraction like "1/2"
        if "/" in token:
            try:
                num, den = token.split("/", 1)
                return float(num) / float(den)
            except Exception:
                return None
        try:
            return float(token)
        except Exception:
            return None
    
    def normalize_amount(self, amount: str, unit: str = "") -> Tuple[str, Optional[float]]:
        """
        Normalize amount expression.

        Args:
            amount: Raw amount text
            unit: Unit text

        Returns:
            Tuple of (normalized_amount, estimated_numeric_value)
        """
        if not amount:
            return "", None
            
        # Clean input
        amount = amount.strip()
        
        # Try to extract leading numeric or fraction
        number_match = re.match(r'^(\d+\s+\d/\d+|\d+/\d+|\d+(?:\.\d+)?)', amount)
        if number_match:
            numeric_value = self._to_float(number_match.group(1))
            if numeric_value is not None:
                return amount, numeric_value
        
        # Normalize non-numeric expressions
        key = amount.lower()
        normalized = self.amount_mappings.get(key, amount)
        estimated = self.estimated_values.get(normalized, None)
        
        return normalized, estimated
    
    def parse_amount_with_unit(self, amount_str: str) -> Tuple[str, str, Optional[float]]:
        """
        Parse amount string that may include units.

        Args:
            amount_str: e.g. "300 ml", "to taste salt"

        Returns:
            Tuple of (amount, unit, estimated_numeric_value)
        """
        if not amount_str:
            return "", "", None
        
        # Common English unit patterns
        unit_patterns = [
            r'(\d+\s+\d/\d+|\d+/\d+|\d+(?:\.\d+)?)\s*(g|kg|oz|lb|lbs|pound|pounds|gram|grams)',
            r'(\d+\s+\d/\d+|\d+/\d+|\d+(?:\.\d+)?)\s*(ml|l|liter|liters|cup|cups|tbsp|tbs|tablespoon|tablespoons|tsp|teaspoon|teaspoons)',
            r'(\d+\s+\d/\d+|\d+/\d+|\d+(?:\.\d+)?)\s*(clove|cloves|slice|slices|can|cans|bunch|bunches|stick|sticks|package|packages|pkg)',
        ]
        
        # Try numeric + unit patterns
        for pattern in unit_patterns:
            match = re.search(pattern, amount_str, flags=re.IGNORECASE)
            if match:
                amount = match.group(1)
                unit = match.group(2)
                numeric_value = self._to_float(amount)
                return amount, unit, numeric_value
        
        # Fallback to textual normalization
        normalized, estimated = self.normalize_amount(amount_str)
        return normalized, "", estimated
    
    def get_comparable_value(self, amount: str, unit: str = "") -> Optional[float]:
        """
        Get comparable numeric value for sorting/filtering.

        Args:
            amount: Amount text
            unit: Unit text

        Returns:
            Comparable numeric value, or None if unavailable
        """
        # Try direct numeric conversion
        try:
            return float(amount)
        except ValueError:
            pass
        
        # Use estimated value for non-numeric
        normalized, estimated = self.normalize_amount(amount, unit)
        return estimated
    
    def format_for_display(self, amount: str, unit: str = "") -> str:
        """
        Format amount for display.

        Args:
            amount: Amount text
            unit: Unit text

        Returns:
            Formatted amount string
        """
        normalized, _ = self.normalize_amount(amount, unit)
        
        if unit and normalized:
            if normalized not in ["to taste", "as needed", "optional", "for serving", "garnish"]:
                return f"{normalized} {unit}"
            return normalized
        else:
            return normalized or amount

# Demo
def demo_normalization():
    """Demonstrate normalization behavior."""
    normalizer = AmountNormalizer()
    
    test_cases = [
        ("to taste", ""),
        ("a pinch", ""),
        ("1/2", "cup"),
        ("2", "tbsp"),
        ("a handful", ""),
        ("optional", ""),
        ("3", "cloves"),
    ]

    pass

if __name__ == "__main__":
    demo_normalization() 
