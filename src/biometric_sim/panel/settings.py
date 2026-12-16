"""Pasek boczny: parametry populacji i próg T wspólne dla zakładek."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import streamlit as st

from biometric_sim.config import ExperimentConfig
from biometric_sim.data import (
    PopulationConfig,
    SyntheticPopulation,
    generate_calibration_impostors,
    generate_population,
)
from biometric_sim.experiments import make_calibration_rng, make_data_rng
from biometric_sim.metrics import CalibrationResult, calibrate_threshold, compute_pairwise_distances


@dataclass(frozen=True)
class Settings:
    population: PopulationConfig
    random_seed: int
    target_fmr: float | None  # None oznacza próg ustawiony ręcznie
    manual_threshold: float
    calibration_size: int

    def base_config(self, bisection_steps: int) -> ExperimentConfig:
        return ExperimentConfig(
            dimension=self.population.dimension,
            threshold=self.manual_threshold,
            random_seed=self.random_seed,
            bisection_steps=bisection_steps,
        )

    def experiment_params(self) -> dict[str, Any]:
        """Parametry populacji i kalibracji w postaci przyjmowanej przez eksperymenty."""
        return {
            "background_size": self.population.background_size,
            "genuine_size": self.population.genuine_size,
            "effective_dim": self.population.effective_dim,
            "explained_variance_ratio": self.population.explained_variance_ratio,
            "head_decay": self.population.head_decay,
            "genuine_spread": self.population.genuine_spread,
            "target_fmr": self.target_fmr,
            "calibration_impostor_size": self.calibration_size,
        }


@dataclass(frozen=True)
class Preview:
    """Populacja z paska bocznego i wyznaczony dla niej próg."""

    population: SyntheticPopulation
    calibration: CalibrationResult | None
    threshold: float
    genuine_distances: np.ndarray
    impostor_distances: np.ndarray


def render_sidebar() -> Settings:
    st.header("Populacja")
    dimension = st.select_slider("Wymiar d", options=[16, 32, 64, 128, 256, 512], value=512)
    max_eff = max(2, dimension - 1)
    default_eff = min(50, max(2, dimension // 2)) if dimension < 60 else 50
    effective_dim = st.slider("Wymiar efektywny k", min_value=2, max_value=min(128, max_eff), value=min(default_eff, max_eff))
    explained_ratio = st.slider("Udział wariancji w k wymiarach", min_value=0.60, max_value=0.99, value=0.95, step=0.01)
    head_decay = st.slider("Tempo spadku wariancji", min_value=0.0, max_value=0.20, value=0.06, step=0.01)
    genuine_spread = st.slider("Rozrzut próbek autentycznych", min_value=0.10, max_value=2.00, value=1.25, step=0.05)

    st.divider()
    background_size = st.number_input("Próbki tła", min_value=50, max_value=5000, value=1000, step=100)
    genuine_size = st.number_input("Próbki autentyczne", min_value=20, max_value=2000, value=200, step=50)
    impostor_size = st.number_input("Próbki impostorów", min_value=50, max_value=5000, value=1000, step=100)
    random_seed = st.number_input("Seed", min_value=0, max_value=999999, value=42, step=1)

    st.divider()
    st.header("Próg T")
    calibration_mode = st.radio(
        "Sposób wyboru",
        options=["FMR = 1%", "FMR = 0,1%", "Inny FMR", "Ręcznie"],
        index=0,
    )
    manual_threshold = 0.5
    if calibration_mode == "FMR = 1%":
        target_fmr = 0.01
    elif calibration_mode == "FMR = 0,1%":
        target_fmr = 0.001
    elif calibration_mode == "Inny FMR":
        target_fmr = st.number_input("Docelowy FMR", min_value=0.0001, max_value=0.25, value=0.01, format="%.4f")
    else:
        target_fmr = None
        manual_threshold = st.slider("Próg T", min_value=0.10, max_value=1.50, value=0.50, step=0.02)

    calibration_size = st.number_input("Impostorzy do kalibracji", min_value=200, max_value=10000, value=2000, step=500)

    return Settings(
        population=PopulationConfig(
            dimension=dimension,
            background_size=background_size,
            genuine_size=genuine_size,
            impostor_size=impostor_size,
            genuine_spread=genuine_spread,
            effective_dim=effective_dim,
            explained_variance_ratio=explained_ratio,
            head_decay=head_decay,
        ),
        random_seed=random_seed,
        target_fmr=target_fmr,
        manual_threshold=manual_threshold,
        calibration_size=calibration_size,
    )


@st.cache_data(show_spinner=False)
def build_preview(settings: Settings) -> Preview:
    config = settings.population
    population = generate_population(config, rng=make_data_rng(settings.random_seed, 0))
    calibration = None
    threshold = settings.manual_threshold
    if settings.target_fmr is not None:
        template, impostors = generate_calibration_impostors(
            config.dimension,
            settings.calibration_size,
            rng=make_calibration_rng(settings.random_seed),
            effective_dim=config.effective_dim,
            explained_variance_ratio=config.explained_variance_ratio,
            head_decay=config.head_decay,
        )
        calibration = calibrate_threshold(template, impostors, target_fmr=settings.target_fmr)
        threshold = calibration.threshold
    return Preview(
        population=population,
        calibration=calibration,
        threshold=threshold,
        genuine_distances=compute_pairwise_distances(population.template, population.genuine),
        impostor_distances=compute_pairwise_distances(population.template, population.impostors),
    )
