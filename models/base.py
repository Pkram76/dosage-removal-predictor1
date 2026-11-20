"""
Abstract Base Class for Adsorption Prediction Systems.

Defines the polymorphic contract that every pollutant–adsorbent pair implements.
Ensures uniform communication with UI and prediction engines while strictly
preserving pair-specific datasets, mathematical models, fitting procedures, and bounds.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, List, Sequence, Optional
import pandas as pd


class BaseAdsorptionSystem(ABC):
    """Abstract Base Class for an adsorption pollutant-adsorbent system."""

    @property
    @abstractmethod
    def system_id(self) -> str:
        """Unique identifier string for the system (e.g., 'c28_mb')."""
        pass

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable display name for the system."""
        pass

    @property
    @abstractmethod
    def modeling_paradigm(self) -> str:
        """Modeling paradigm: 'isotherm' (equilibrium curve) or 'dose_response' (saturation surface)."""
        pass

    @property
    @abstractmethod
    def supported_models(self) -> List[str]:
        """List of supported model names for this system."""
        pass

    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        """Return physical metadata (pollutant, adsorbent, temperature, pH, citation, assumptions)."""
        pass

    @abstractmethod
    def get_benchmark_parameters(self) -> Dict[str, Any]:
        """Return the immutable, pre-computed benchmark parameters matching the reference notebook."""
        pass

    @abstractmethod
    def refit_models(self) -> Dict[str, Any]:
        """
        Execute non-linear regression on the system's experimental dataset using notebook procedures.

        Returns newly fitted parameters and metrics without mutating benchmark parameters.
        """
        pass

    @abstractmethod
    def compare_parameters(
        self,
        benchmark_params: Dict[str, Any],
        refitted_params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Return a structured comparison table showing benchmark vs. newly fitted parameters and deltas."""
        pass

    @abstractmethod
    def predict_point(
        self,
        c0: float,
        dosage: float,
        model_name: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Compute equilibrium state for a single (C0, dosage) condition.

        Returns
        -------
        dict
            {'C0': float, 'Dosage': float, 'Ce': float, 'qe': float, 'Removal': float, 'warnings': list}
        """
        pass

    @abstractmethod
    def predict_batch(
        self,
        c0_values: Sequence[float],
        dosages: Sequence[float],
        model_name: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None
    ) -> pd.DataFrame:
        """Generate a full batch prediction grid across multiple C0 and dosage values."""
        pass

    @abstractmethod
    def get_experimental_data(self) -> pd.DataFrame:
        """Return the underlying experimental observations as a pandas DataFrame."""
        pass

    @abstractmethod
    def validate_inputs(self, c0: float, dosage: float) -> Tuple[bool, List[str]]:
        """
        Validate input values against physical constraints and domain boundaries.

        Returns (is_valid, list_of_warning_messages).
        """
        pass
