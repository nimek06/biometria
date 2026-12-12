PYTHON ?= python3

.PHONY: help install demo experiment person-b-quick person-b person-b-full ui test clean

help:
	@echo "Dostępne komendy:"
	@echo "  make install         - instaluje pakiet biometric_sim w trybie edytowalnym"
	@echo "  make test            - uruchamia pełny zestaw testów pytest"
	@echo "  make demo            - uruchamia podstawowy skrypt wizualizacji 2D (scripts/run_demo.py)"
	@echo "  make experiment      - uruchamia serię eksperymentów 2D (scripts/eksperymenty.py)"
	@echo "  make person-b-quick  - szybkie demo Osoby B (64D, tabela + wykresy PNG + raport HTML)"
	@echo "  make person-b        - standardowy eksperyment Osoby B (512D, FMR=1%, wykresy + HTML)"
	@echo "  make person-b-full   - pełny pakiet Osoby B (512D + Alg.1 vs Alg.2 + wszystkie formaty + dataset)"
	@echo "  make ui              - uruchamia interaktywny panel Streamlit (app.py)"
	@echo "  make clean           - usuwa wygenerowane wykresy PNG z katalogu reports/"

install:
	$(PYTHON) -m pip install -e ".[dev,ui]"

test:
	$(PYTHON) -m pytest

demo: clean
	PYTHONPATH=src $(PYTHON) scripts/run_demo.py

experiment: clean
	PYTHONPATH=src $(PYTHON) scripts/eksperymenty.py

person-b-quick:
	PYTHONPATH=src $(PYTHON) scripts/run_person_b.py --preset quick --with-baseline-sweep --display terminal markdown png html

person-b:
	PYTHONPATH=src $(PYTHON) scripts/run_person_b.py --preset standard --with-baseline-sweep --display terminal markdown latex png html --save-dataset

person-b-full:
	PYTHONPATH=src $(PYTHON) scripts/run_person_b.py --preset full --display all --save-dataset

ui:
	PYTHONPATH=src $(PYTHON) -m streamlit run app.py

clean:
	rm -f reports/*.png
