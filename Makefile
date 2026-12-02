.PHONY: setup data baseline optimize eval visualize test api run docker-build docker-run docker-compose clean

setup:
	pip install -r requirements.txt

data:
	python -m src.data_prep --config configs/config.yaml

test:
	python -m pytest tests/ -v

baseline:
	python -m src.pipeline --query "Какая ответственность предусмотрена за кражу?" --mode dense

optimize:
	python -m src.pipeline --query "Какая ответственность предусмотрена за кражу?" --mode hybrid

eval:
	python -m src.evaluate --mode hybrid --name optimized

visualize:
	python -m src.visualize

run:
	uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload

api:
	uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t legal-rag:latest .

docker-run:
	docker run -p 8000:8000 -v "C:/Users/Гоша/.cache/huggingface:/root/.cache/huggingface" legal-rag:latest

docker-compose:
	docker compose up --build

clean:
	python -c "import shutil, pathlib; [shutil.rmtree(p) for p in pathlib.Path('.').rglob('__pycache__')]"
