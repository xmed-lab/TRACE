"""
LaBraM EEG encoder package.
"""

from .labram import (
    LaBraMEncoder,
    NeuralTransformer,
    get_input_chans,
    standard_1020,
)

__all__ = [
    "LaBraMEncoder",
    "NeuralTransformer",
    "get_input_chans",
    "standard_1020",
]
