"""Derivatives pricing engine - Calibration module.

Provides calibration objectives for model-to-market fitting.
"""

from derivatives_pricing_engine.calibration.objectives import weighted_rmse

__all__ = ["weighted_rmse"]
