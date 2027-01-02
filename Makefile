UV ?= $(shell command -v uv 2>/dev/null || echo "")
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
RUN ?= $(if $(UV),$(UV) run --extra dev,$(PYTHON) -m)
PYTHON_RUN ?= $(if $(UV),$(UV) run --extra dev python,$(PYTHON))
PYTEST_CMD ?= $(if $(UV),$(UV) run --extra dev pytest,$(PYTHON) -m pytest)
RUFF_CMD ?= $(if $(UV),$(UV) run --extra dev ruff,$(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,ruff))
MYPY_CMD ?= $(if $(UV),$(UV) run --extra dev mypy,$(PYTHON) -m mypy)
PYTHONPATH_ENV := PYTHONPATH=$(CURDIR)/src:$(CURDIR)/scripts
NATIVE_BIN ?= build/doorbell-webrtc-apm-worker

.PHONY: sync check lint format format-check typecheck compile config-check bench-render bench-check test voice-lab voice-bench e2e-bench calibrate-aec-delay build-native

sync:
	@if [ -z "$(UV)" ]; then \
		echo "uv is required for 'make sync' (https://docs.astral.sh/uv/) or use: python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'" >&2; \
		exit 1; \
	fi
	$(UV) sync --extra dev

check: lint format-check typecheck compile config-check bench-check test

lint:
	$(RUFF_CMD) check src tests scripts

format:
	$(RUFF_CMD) format src tests scripts
	$(RUFF_CMD) check --fix src tests scripts

format-check:
	$(RUFF_CMD) format --check src tests scripts

typecheck:
	$(MYPY_CMD) --config-file pyproject.toml

compile:
	$(PYTHON_RUN) -m compileall -q src tests scripts

config-check:
	$(PYTHONPATH_ENV) $(PYTHON_RUN) -c "import json, pathlib, tomllib; json.loads(pathlib.Path('locks/loom-models.json').read_text()); json.loads(pathlib.Path('locks/rocm-models.json').read_text()); tomllib.loads(pathlib.Path('prompts/utterances.toml').read_text()); from home_voice_agent.loom_lock import load_loom_lock; from home_voice_agent.rocm_lock import load_rocm_lock; load_loom_lock('locks/loom-models.json'); load_rocm_lock('locks/rocm-models.json'); from home_voice_agent.prompts import load_prompt_catalog; cat = load_prompt_catalog(); assert cat.system_prompt_template and cat.greeting_default"

bench-render:
	$(PYTHONPATH_ENV) $(PYTHON_RUN) scripts/render_benchmark_leaderboard.py --write

bench-check:
	$(PYTHONPATH_ENV) $(PYTHON_RUN) scripts/check_benchmarks.py

test:
	$(PYTHONPATH_ENV) $(PYTEST_CMD) -rs -W error::UserWarning -W ignore::starlette.exceptions.StarletteDeprecationWarning tests

voice-lab:
	$(PYTHONPATH_ENV) $(PYTEST_CMD) -q tests/test_full_duplex_lab.py

voice-bench:
	$(PYTHONPATH_ENV) $(PYTHON_RUN) scripts/run_voice_bench.py --dry-run $(ARGS)

e2e-bench:
	$(PYTHONPATH_ENV) $(PYTHON_RUN) scripts/run_e2e_doorbell_bench.py --dry-run --backend all $(ARGS)

calibrate-aec-delay:
	$(PYTHONPATH_ENV) $(PYTHON_RUN) scripts/calibrate_aec_delay.py --self-test $(ARGS)

build-native:
	mkdir -p $(dir $(NATIVE_BIN))
	g++ -std=c++17 -O2 -Wall -Wextra native/doorbell_webrtc_apm_worker.cc \
		-o $(NATIVE_BIN) \
		$$(pkg-config --cflags --libs webrtc-audio-processing-1)
	printf '%s\n' '{"id":1,"type":"hello"}' \
		| $(NATIVE_BIN) --engine native_webrtc_apm --profile build-smoke \
		| grep -q '"ok":true'
