"""Zero-GPU CPU realism ruler: AI video tells, real-phone texture band, and A/B evaluation."""

from .probe import measure as measure_texture_band
from .tells import analyse as analyse_tells, classify_verdict
from .evaluate import metrics as evaluate_pair

__all__ = ['analyse_tells', 'classify_verdict', 'evaluate_pair', 'measure_texture_band']
