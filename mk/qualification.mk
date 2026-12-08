# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 mk/qualification.mk; shared-component candidate.
# Adapted: only the pattern is kept (qualification targets outside `make
# check`, receipts outside docs/); the targets drive tools/qualify_http.py,
# tools/qualify_service.py and tools/benchmark_serving.py.
#
# Model-backed qualification. Nothing here is part of `make check`, and nothing
# targets an existing endpoint: each tool starts and owns its servers. Receipts
# go to $(QUALIFY_DIR); copy a run's receipts into docs/validation/ by hand
# (docs/serving-qualification.md). See docs/release-readiness.md.
#
#   make qualify-http MODEL=/models/dg THREADS=32
#   make qualify-http-dry-run                       # no model: the CPU fake
#   make qualify-service MODEL=/models/dg THREADS=32 QUALIFY_SERVICE_CONFIRM=yes-i-own-this-host
#   make benchmark-serving MODEL=/models/dg THREADS=16 PROCESSES=2 CLIENTS=1,2,4

QUALIFY_DIR ?= .build/qualification
QUALIFY_DATE := $(shell date +%Y-%m-%d)
QUALIFY_ARGS ?=
PROCESSES ?= 1
CLIENTS ?= 1,2,4

.PHONY: qualify-http qualify-http-dry-run qualify-service benchmark-serving \
	qualify-model-arguments

qualify-model-arguments:
	@test -n "$(MODEL)" || { echo 'MODEL=/path/to/checkpoint is required' >&2; exit 2; }
	@test -n "$(THREADS)" || { echo 'THREADS=N (OMP_NUM_THREADS) is required' >&2; exit 2; }

ifneq ($(filter Linux Darwin FreeBSD OpenBSD NetBSD,$(TARGET_OS)),)

qualify-http: qualify-model-arguments jb jb-serve
	$(PYTHON) tools/qualify_http.py --model "$(MODEL)" --threads $(THREADS) \
	  --report $(QUALIFY_DIR)/http-qualification-$(QUALIFY_DATE).json $(QUALIFY_ARGS)

# Exercises the tool and every lifecycle action without a model; overwrites
# its own receipt.
qualify-http-dry-run: $(SERVING_DIR)/serving-http-host
	rm -f $(QUALIFY_DIR)/http-qualification-dry-run.json $(QUALIFY_DIR)/http-qualification-dry-run.md
	$(PYTHON) tools/qualify_http.py --dry-run --report $(QUALIFY_DIR)/http-qualification-dry-run.json

# Linux with a user systemd manager; installs and removes a throwaway instance.
qualify-service: qualify-model-arguments
	@test "$(QUALIFY_SERVICE_CONFIRM)" = yes-i-own-this-host || { \
	  echo 'Set QUALIFY_SERVICE_CONFIRM=yes-i-own-this-host to install a throwaway user service' >&2; \
	  exit 2; }
	$(PYTHON) tools/qualify_service.py --yes-i-own-this-host --model "$(MODEL)" \
	  --threads $(THREADS) --report $(QUALIFY_DIR)/service-qualification-$(QUALIFY_DATE).json \
	  $(QUALIFY_ARGS)

benchmark-serving: qualify-model-arguments jb-serve
	$(PYTHON) tools/benchmark_serving.py --model "$(MODEL)" --threads $(THREADS) \
	  --processes $(PROCESSES) --clients $(CLIENTS) \
	  --report $(QUALIFY_DIR)/serving-benchmark-$(QUALIFY_DATE).json $(QUALIFY_ARGS)

endif
