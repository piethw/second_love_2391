PYTHON_VERSION := 3.13.16

# How to make the API run
# Usage: make run_api
run_api:
	uv run uvicorn api.fast:app --reload

# Creates the untrained dummy model (models/dummy_model.keras), needed once before run_api
# Usage: make create_dummy_model
create_dummy_model:
	uv run python api/create_dummy_model.py

py-upgrade:
	uv python install $(PYTHON_VERSION)
	uv venv --python $(PYTHON_VERSION) --clear
	uv sync
	@echo "Python environment successfully upgraded to $(PYTHON_VERSION)"
