.PHONY: install test lint data train sample export push

install:
	pip install -e ".[dev,data]"

test:
	pytest -q

lint:
	ruff check src tests && ruff format --check src tests

data:
	tinygemma prepare-data --out data --max-docs 200000

train:
	tinygemma train --config configs/tiny.yaml

sample:
	tinygemma generate --checkpoint runs/tiny/best --prompt "Once upon a time"

export:
	tinygemma export-hf --checkpoint runs/tiny/best --out hf_export --repo-id sanikacentric/tinygemma3

push: export
	tinygemma push --folder hf_export --repo-id sanikacentric/tinygemma3
