.PHONY: install test lint data reproduce

install:            ## dépendances exactes testées (PyTorch CPU ; prendre la version CUDA pour évaluer)
	pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu

test:               ## 17 tests sur CPU, sans données
	python -m pytest -q

lint:
	ruff check .

data:               ## CIFAR-10 dans data/
	python scripts/download_data.py --data-dir ./data

reproduce: data     ## chiffres du checkpoint soumis sur le test (APGD-CE comme la plateforme ; GPU conseillé)
	python src/evaluate.py --project-dir . --split test --n 10000 --out results/reproduce_test.json
