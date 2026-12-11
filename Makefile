PYTHON ?= python3

.PHONY: help install demo experiment clean

help:
	@echo "Dostępne komendy:"
	@echo "  make install     - instaluje pakiet biometric_sim w trybie edytowalnym"
	@echo "  make demo        - uruchamia podstawowy skrypt wizualizacji (scripts/run_demo.py)"
	@echo "  make experiment  - uruchamia serię eksperymentów z różnym promieniem i szumem"
	@echo "  make clean       - usuwa wygenerowane wykresy z folderu reports/"

install:
	$(PYTHON) -m pip install -e .

demo:
	PYTHONPATH=src $(PYTHON) scripts/run_demo.py

experiment:
	PYTHONPATH=src $(PYTHON) scripts/eksperymenty.py

demo: clean
	PYTHONPATH=src $(PYTHON) scripts/run_demo.py

experiment: clean
	PYTHONPATH=src $(PYTHON) scripts/eksperymenty.py

clean:
	rm -f reports/*.png