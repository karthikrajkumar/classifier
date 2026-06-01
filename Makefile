.PHONY: venv install train evaluate test run docker-build docker-up

VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
UVICORN := $(VENV)/bin/uvicorn
PYTEST := $(VENV)/bin/pytest

venv:
	python3 -m venv $(VENV)
	$(PIP) install -i https://pypi.org/simple/ -r requirements-dev.txt

install: venv

train:
	$(PY) scripts/train.py

evaluate:
	$(PY) scripts/evaluate.py

test:
	$(PYTEST)

run:
	$(UVICORN) app.main:app --reload --host 127.0.0.1 --port 8000

docker-build:
	docker compose build

docker-up:
	docker compose up
