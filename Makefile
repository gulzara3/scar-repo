.PHONY: help install test verify figures clean

help:
	@echo "make install   install dependencies"
	@echo "make test      run the unit test suite"
	@echo "make verify    recompute every paper claim from results/"
	@echo "make figures   regenerate the publication figures"
	@echo "make clean     remove caches and scratch output"

install:
	pip install -r requirements.txt

test:
	PYTHONPATH=src pytest tests/ -v

verify:
	python scripts/verify_results.py

figures:
	PYTHONPATH=src python -m scar.figures

clean:
	rm -rf .pytest_cache __pycache__ src/scar/__pycache__ tests/__pycache__ scar_runs scar_local
