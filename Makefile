.DEFAULT_GOAL := help
.PHONY: help setup demo results test lint format typecheck ci

help: ## Show this list
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked dependencies
	uv sync --locked

demo: ## Simulate a town, find its households, compare them with the truth (writes data/)
	uv run samehome simulate data/town
	uv run samehome link data/town/events.parquet data/found --graph
	uv run samehome evaluate data/found data/town

results: ## Repeat every experiment, redraw the pictures, refill the README tables
	uv run python experiments/tune.py
	uv run python experiments/compare.py
	uv run python experiments/conditions.py
	uv run python experiments/realism.py
	uv run python experiments/scale.py
	uv run python experiments/charts.py
	uv run python experiments/pictures.py
	uv run python experiments/document.py

test: ## Run the tests
	uv run pytest

lint: ## Lint and check the formatting
	uv run ruff check .
	uv run ruff format --check .

format: ## Fix what the linter can fix and reformat
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## Check the types
	uv run mypy

ci: lint typecheck test ## Everything the CI runs except the demo
