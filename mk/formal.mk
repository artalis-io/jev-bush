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
FORMAL_SCOPES = ring retirement admission notification logger

.PHONY: formal-scopes
formal-scopes:
	@echo $(FORMAL_SCOPES)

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

# Serving retirement after cleanup, then generation reuse.
$(FORMAL_DIR)/retirement: test/formal_retirement.c test/serving_provider.h $(SERVING) \
	$(SERVING_HEADERS) $(SERVING_DIR)/yyjson.o
	@mkdir -p $(dir $@)
	$(FORMAL_DRIVER)

formal-retirement-data-check: $(FORMAL_DIR)/retirement
	$(PYTHON) tools/formal/retirement.py --driver $(FORMAL_DIR)/retirement
	$(PYTHON) test/formal_retirement.py --cc "$(CC)" --yyjson $(SERVING_DIR)/yyjson.o

formal-retirement-check: formal-retirement-data-check
	$(PYTHON) tools/formal/retirement.py --driver $(FORMAL_DIR)/retirement --proofs

# Queue admission and worker hand-off.
$(FORMAL_DIR)/admission: test/formal_admission.c test/serving_provider.h $(SERVING) \
	$(SERVING_HEADERS) $(SERVING_DIR)/yyjson.o
	@mkdir -p $(dir $@)
	$(FORMAL_DRIVER)

formal-admission-data-check: $(FORMAL_DIR)/admission
	$(PYTHON) tools/formal/admission.py --driver $(FORMAL_DIR)/admission
	$(FORMAL_DIR)/admission
	$(PYTHON) test/formal_admission.py --cc "$(CC)" --yyjson $(SERVING_DIR)/yyjson.o

formal-admission-check: formal-admission-data-check
	$(PYTHON) tools/formal/admission.py --driver $(FORMAL_DIR)/admission --proofs

# Coalesced notifications and acknowledgement clear/acquire/recheck.
$(FORMAL_DIR)/notify: test/formal_notify.c test/serving_provider.h $(SERVING) \
	$(SERVING_HEADERS) $(SERVING_DIR)/yyjson.o
	@mkdir -p $(dir $@)
	$(FORMAL_DRIVER)

formal-notification-data-check: $(FORMAL_DIR)/notify
	$(PYTHON) tools/formal/notification.py --driver $(FORMAL_DIR)/notify
	$(FORMAL_DIR)/notify
	$(PYTHON) test/formal_notification.py --cc "$(CC)" --yyjson $(SERVING_DIR)/yyjson.o

formal-notification-check: formal-notification-data-check
	$(PYTHON) tools/formal/notification.py --driver $(FORMAL_DIR)/notify --proofs

.PHONY: formal-notification-sanitize formal-notification-thread-sanitize
formal-notification-sanitize:
	$(MAKE) SERVING_DIR=.build/serving-asan FORMAL_DIR=.build/formal-asan CC=clang \
	  CFLAGS='-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all' \
	  LDFLAGS='-fsanitize=address,undefined' HARDEN_CFLAGS= .build/formal-asan/notify
	.build/formal-asan/notify

formal-notification-thread-sanitize:
	$(MAKE) SERVING_DIR=.build/serving-tsan FORMAL_DIR=.build/formal-tsan CC=clang \
	  CFLAGS='-O1 -g -fsanitize=thread' LDFLAGS='-fsanitize=thread' HARDEN_CFLAGS= \
	  .build/formal-tsan/notify
	.build/formal-tsan/notify

serving-sanitize: formal-notification-sanitize
serving-thread-sanitize: formal-notification-thread-sanitize

# The diagnostics queue: a separate protocol from the result ring. The driver
# includes the real sink and links the HTTP archive for the record-name tables.
$(FORMAL_DIR)/logger: test/formal_logger.c apps/serve/serve_log.c apps/serve/serve_log.h \
	$(SERVING_DIR)/libjb-serving-http.a $(SERVING_DIR)/libjb-serving.a
	@mkdir -p $(dir $@)
	$(CC) $(SERVING_CFLAGS) $< $(SERVING_DIR)/libjb-serving-http.a $(SERVING_DIR)/libjb-serving.a \
	  $(LDFLAGS) $(THREAD_LIBS) $(LDLIBS) -o $@

formal-logger-data-check: $(FORMAL_DIR)/logger
	$(PYTHON) tools/formal/logger.py --driver $(FORMAL_DIR)/logger
	$(FORMAL_DIR)/logger
	$(PYTHON) test/formal_logger.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)" \
	  --http $(SERVING_DIR)/libjb-serving-http.a --serving $(SERVING_DIR)/libjb-serving.a

formal-logger-check: formal-logger-data-check
	$(PYTHON) tools/formal/logger.py --driver $(FORMAL_DIR)/logger --proofs

formal-data-check: $(patsubst %,formal-%-data-check,$(FORMAL_SCOPES))
formal-check: $(patsubst %,formal-%-check,$(FORMAL_SCOPES))
check: formal-data-check

endif
