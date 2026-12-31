# Linux, macOS or WSL. The interface is started with: make install && make run

PYTHON ?= python3
BIN := .venv/bin

.PHONY: install run test

install:
	$(PYTHON) -m venv .venv
	$(BIN)/python -m pip install --no-deps -r requirements.txt

run:
	$(BIN)/python -m app

test:
	QT_QPA_PLATFORM=offscreen $(BIN)/python -m pytest -q
