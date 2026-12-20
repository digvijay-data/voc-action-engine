.PHONY: install data run app test lint

install:
	pip install -r requirements-dev.txt

data:
	python -m voc_engine generate --rows 3000 --out data/reviews.csv

run:
	python -m voc_engine run --input data/reviews.csv --out outputs

app:
	streamlit run app/streamlit_app.py

test:
	pytest -q

lint:
	ruff check .
