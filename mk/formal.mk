# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Adapted from inkleberry 1354ea0 mk/qualification.mk (formal rules); shared-component candidate.
# Formal lifecycle models (docs/design/verification.md). Each scope has:
#   formal-<scope>-data-check  in `make check`: the C driver's regressions, the
#                              decision tables exported from the real code, the
#                              source-map hashes and executed C mutations
#   formal-<scope>-check       the same plus TLC and Lean, with JB_TLA_JAR,
#                              JB_LEAN and (optionally) JB_JAVA set to the tools
#                              pinned in formal/tools.json
# JB_FORMAL_OUTPUT chooses where proof logs and the summary receipt go.

FORMAL_DIR = .build/formal
FORMAL_SCOPES = ring

.PHONY: formal-data-check formal-check $(patsubst %,formal-%-data-check,$(FORMAL_SCOPES)) \
	$(patsubst %,formal-%-check,$(FORMAL_SCOPES))

ifneq ($(filter Linux Darwin FreeBSD OpenBSD NetBSD,$(TARGET_OS)),)

# Drivers include the real source and link the provider double's yyjson.
FORMAL_DRIVER = $(CC) $(SERVING_CFLAGS) -Ivendor/yyjson $< $(SERVING_DIR)/yyjson.o $(LDFLAGS) \
	$(THREAD_LIBS) $(LDLIBS) -o $@

$(FORMAL_DIR)/ring: test/formal_ring.c test/serving_provider.h $(SERVING) $(SERVING_HEADERS) \
	$(SERVING_DIR)/yyjson.o
	@mkdir -p $(dir $@)
	$(FORMAL_DRIVER)

formal-ring-data-check: $(FORMAL_DIR)/ring
	$(PYTHON) tools/formal/ring.py --driver $(FORMAL_DIR)/ring
	$(FORMAL_DIR)/ring
	$(PYTHON) test/formal_ring.py --cc "$(CC)" --yyjson $(SERVING_DIR)/yyjson.o

formal-ring-check: formal-ring-data-check
	$(PYTHON) tools/formal/ring.py --driver $(FORMAL_DIR)/ring --proofs

formal-data-check: $(patsubst %,formal-%-data-check,$(FORMAL_SCOPES))
formal-check: $(patsubst %,formal-%-check,$(FORMAL_SCOPES))
check: formal-data-check

endif
