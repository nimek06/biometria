"""Panel Streamlit symulatora. Uruchomienie: make ui"""

try:
    import streamlit as st
except ImportError:
    raise SystemExit('Brak Streamlita. Zainstaluj dodatek: python -m pip install -e ".[ui]"')

from biometric_sim.panel import (
    baseline,
    defense,
    geometry_2d,
    geometry_3d,
    improvements,
    population,
    saved,
    threshold,
)
from biometric_sim.panel.settings import build_preview, render_sidebar


def main() -> None:
    st.set_page_config(page_title="Symulator ataku 1-bitowego", layout="wide")
    st.title("Symulator ataku 1-bitowego i obrony szumem decyzyjnym")
    st.caption(
        "Lokalna symulacja na danych syntetycznych (Rahimi i in., 2025/2026). "
        "Wyniki nie pozwalają wnioskować o bezpieczeństwie rzeczywistych systemów."
    )

    with st.sidebar:
        settings = render_sidebar()
    preview = build_preview(settings)

    tabs = st.tabs(
        [
            "1. Populacja",
            "2. Próg i ROC",
            "3. Atak bazowy",
            "4. Obrona szumem",
            "5. Zapisane wyniki",
            "6. Geometria 2D",
            "7. Geometria 3D",
            "8. PCA i LSQ",
        ]
    )
    with tabs[0]:
        population.render(settings, preview)
    with tabs[1]:
        threshold.render(preview)
    with tabs[2]:
        baseline.render(settings)
    with tabs[3]:
        defense.render(settings)
    with tabs[4]:
        saved.render()
    with tabs[5]:
        geometry_2d.render()
    with tabs[6]:
        geometry_3d.render()
    with tabs[7]:
        improvements.render(settings, preview)


if __name__ == "__main__":
    main()
