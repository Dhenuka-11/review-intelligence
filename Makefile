.PHONY: setup download clean eda test app lint

setup:
	pip install -r requirements.txt

download:            ## stage 1: stream + save raw parquet
	python scripts/download_data.py

clean:               ## stage 2: clean -> interim parquet
	python -m src.data.clean

eda:                 ## open the EDA notebook script
	@echo "Open notebooks/01_ingest_and_eda.py in Jupyter/VS Code"

test:
	pytest -q

app:                 ## stage 6: launch the demo
	streamlit run app/streamlit_app.py

lint:
	ruff check . && ruff format --check .

# full thin-slice, end to end
slice: download clean test app
