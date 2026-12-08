# How to make the API run
# Usage: make run_api
run_api:
	uv run uvicorn api.fast:app --reload

# Creates the untrained dummy model (models/dummy_model.keras), needed once before run_api
# Usage: make create_dummy_model
create_dummy_model:
	uv run python api/create_dummy_model.py
