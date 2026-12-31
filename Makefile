.PHONY: install test lint data train sample export push

install:
	pip install -e ".[dev,data]"

test:
	pytest -q

lint:
	ruff check src tests && ruff format --check src tests

data:
	g3scratch prepare-data --out data --max-docs 200000

train:
	g3scratch train --config configs/tiny.yaml

sample:
	g3scratch generate --checkpoint runs/tiny/best --prompt "Once upon a time"

export:
	g3scratch export-hf --checkpoint runs/tiny/best --out hf_export --repo-id saisanirose/g3scratch-7m

push: export
	g3scratch push --folder hf_export --repo-id saisanirose/g3scratch-7m
