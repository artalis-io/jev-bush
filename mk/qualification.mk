# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 mk/qualification.mk; shared-component candidate.
# Adapted: only the pattern is kept (qualification targets outside `make
# check`, receipts outside docs/); the targets drive tools/qualify_http.py,
# tools/qualify_service.py and tools/benchmark_serving.py. The soak and
# scaling-sweep targets (tools/soak_serving.py, benchmark_serving.py --sweep)
# are Jev Bush additions for 0.5.0 (docs/design/cpu-serving-qualification.md).
#
# Model-backed qualification. Only the dry runs (CPU fake, no model) are part of
# `make check`, and nothing targets an existing endpoint: each tool starts and
# owns its servers. Receipts
# go to $(QUALIFY_DIR); copy a run's receipts into docs/validation/ by hand
# (docs/serving-qualification.md). See docs/release-readiness.md.
#
#   make qualify-http MODEL=/models/dg THREADS=32
#   make qualify-http-dry-run                       # no model: the CPU fake
#   make qualify-service MODEL=/models/dg THREADS=32 QUALIFY_SERVICE_CONFIRM=yes-i-own-this-host
#   make qualify-service-live MODEL=/models/dg QUALIFY_SERVICE_CONFIRM=yes-i-own-this-host
#   make benchmark-serving MODEL=/models/dg THREADS=16 PROCESSES=2 CLIENTS=1,2,4
#   make soak-serving MODEL=/models/dg THREADS=32 [HOURS=8]
#   make soak-serving-dry-run                       # about 15 s, the CPU fake
#   make scaling-sweep MODEL=/models/dg [BUDGET=64]
#   make scaling-sweep-dry-run                      # about 15 s, the CPU fake

QUALIFY_DIR ?= .build/qualification
QUALIFY_DATE := $(shell date +%Y-%m-%d)
QUALIFY_ARGS ?=
PROCESSES ?= 1
CLIENTS ?= 1,2,4

.PHONY: qualify-http qualify-http-dry-run qualify-service benchmark-serving \
	qualify-model-arguments soak-serving soak-serving-dry-run scaling-sweep scaling-sweep-dry-run \
	gpu-guard-check qualify-service-live service-live-check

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

# Watchdog expiry, the unusable-session exit (the fault host), CPUAffinity=
# drop-ins and a rolling restart behind HAProxy (docker), on throwaway user
# units; Linux with a user systemd manager. Threads follow the affinity sets, so
# build jb-serve with OpenMP first (make OMPFLAGS=-fopenmp jb-serve).
qualify-service-live: $(SERVING_DIR)/serve-fault-host
	@test -n "$(MODEL)" || { echo 'MODEL=/path/to/checkpoint is required' >&2; exit 2; }
	@test "$(QUALIFY_SERVICE_CONFIRM)" = yes-i-own-this-host || { \
	  echo 'Set QUALIFY_SERVICE_CONFIRM=yes-i-own-this-host to install throwaway user services' >&2; \
	  exit 2; }
	$(PYTHON) tools/qualify_service_live.py --yes-i-own-this-host --model "$(MODEL)" \
	  --fault-host $(SERVING_DIR)/serve-fault-host \
	  --report $(QUALIFY_DIR)/service-live-$(QUALIFY_DATE).json $(QUALIFY_ARGS)

benchmark-serving: qualify-model-arguments jb-serve
	$(PYTHON) tools/benchmark_serving.py --model "$(MODEL)" --threads $(THREADS) \
	  --processes $(PROCESSES) --clients $(CLIENTS) \
	  --report $(QUALIFY_DIR)/serving-benchmark-$(QUALIFY_DATE).json $(QUALIFY_ARGS)

# HOURS defaults to the tool's 8; the receipt is checkpointed every minute.
soak-serving: qualify-model-arguments jb jb-serve
	$(PYTHON) tools/soak_serving.py --model "$(MODEL)" --threads $(THREADS) \
	  $(if $(HOURS),--hours $(HOURS)) \
	  --report $(QUALIFY_DIR)/serving-soak-$(QUALIFY_DATE).json $(QUALIFY_ARGS)

# Nine seconds of load on the fake. Overwrites its own receipt.
soak-serving-dry-run: $(SERVING_DIR)/serving-http-host
	rm -f $(QUALIFY_DIR)/serving-soak-dry-run.json $(QUALIFY_DIR)/serving-soak-dry-run.md
	$(PYTHON) tools/soak_serving.py --dry-run --hours 0.0025 \
	  --report $(QUALIFY_DIR)/serving-soak-dry-run.json

scaling-sweep: jb jb-serve
	@test -n "$(MODEL)" || { echo 'MODEL=/path/to/checkpoint is required' >&2; exit 2; }
	$(PYTHON) tools/benchmark_serving.py --sweep --model "$(MODEL)" \
	  $(if $(BUDGET),--budget-cores $(BUDGET)) \
	  --report $(QUALIFY_DIR)/serving-scaling-$(QUALIFY_DATE).json $(QUALIFY_ARGS)

scaling-sweep-dry-run: $(SERVING_DIR)/serving-http-host
	rm -f $(QUALIFY_DIR)/serving-scaling-dry-run.json $(QUALIFY_DIR)/serving-scaling-dry-run.md
	$(PYTHON) tools/benchmark_serving.py --sweep --dry-run \
	  --report $(QUALIFY_DIR)/serving-scaling-dry-run.json

# The idle-GPU guard against a fake nvidia-smi, including qualify-http on the
# CPU fake with --device cuda. No GPU.
gpu-guard-check: $(SERVING_DIR)/serving-http-host
	$(PYTHON) test/gpu_guard.py $(SERVING_DIR)/serving-http-host

# The dry runs exercise the tools in `make check` (serving-check, mk/serving.mk).
# The live checks' host-independent parts (no systemd, no model).
service-live-check:
	$(PYTHON) test/qualify_service_live.py

serving-check: soak-serving-dry-run scaling-sweep-dry-run gpu-guard-check service-live-check

endif
