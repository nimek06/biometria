"""Losowanie wektora i wyniki wspólne dla geometrii 2D i 3D."""

import numpy as np
import streamlit as st

from biometric_sim.experiments import GeometryResult

_SEED_COUNT = 100_000


def _randomize_seed(key: str) -> None:
    offset = int(np.random.default_rng().integers(1, _SEED_COUNT))
    st.session_state[key] = (st.session_state[key] + offset) % _SEED_COUNT


def render_seed(key: str) -> int:
    st.session_state.setdefault(key, 42)
    seed = st.number_input("Seed", min_value=0, max_value=_SEED_COUNT - 1, key=key)
    st.button(
        "Losuj nowy wektor", key=f"{key}_draw", on_click=_randomize_seed, args=(key,), width="stretch"
    )
    return seed


def render_metrics(result: GeometryResult) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Próby do pierwszego trafienia", len(result.points))
    c2.metric("Wszystkie zapytania", result.query_count)
    c3.metric("Błąd L2", f"{result.error:.2e}")
