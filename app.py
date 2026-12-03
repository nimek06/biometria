"""Optional Streamlit entry point; the interactive demo is not implemented yet."""


def main() -> None:
    """Display a placeholder until the simulation UI is implemented."""
    try:
        import streamlit as st
    except ImportError as exc:
        raise RuntimeError(
            'Install the optional UI dependencies with: python -m pip install -e ".[ui]"'
        ) from exc

    st.title("Symulator szumu decyzyjnego")
    st.info("Panel jest szkieletem. Dodaj widoki po zaimplementowaniu eksperymentów.")


if __name__ == "__main__":
    main()
