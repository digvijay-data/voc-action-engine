"""Voice of Customer (VOC) Action Engine.

Turn raw customer feedback into a prioritised, owner-assigned action plan.
"""

from .data import generate_reviews, load_reviews, normalize_columns
from .pipeline import VOCResult, run_pipeline

__all__ = ["generate_reviews", "load_reviews", "normalize_columns", "run_pipeline", "VOCResult"]
__version__ = "2.0.0"
