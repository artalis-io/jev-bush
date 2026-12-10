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
FORMAL_SCOPES = ring retirement admission notification logger shutdown startup deadlines http-flow \
	cancellation handles classification prefix-scope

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
	$(PYTHON) test/formal_ring.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)" --yyjson $(SERVING_DIR)/yyjson.o

formal-ring-check: formal-ring-data-check
	$(PYTHON) tools/formal/ring.py --driver $(FORMAL_DIR)/ring --proofs

# Serving retirement after cleanup, then generation reuse.
$(FORMAL_DIR)/retirement: test/formal_retirement.c test/serving_provider.h $(SERVING) \
	$(SERVING_HEADERS) $(SERVING_DIR)/yyjson.o
	@mkdir -p $(dir $@)
	$(FORMAL_DRIVER)

formal-retirement-data-check: $(FORMAL_DIR)/retirement
	$(PYTHON) tools/formal/retirement.py --driver $(FORMAL_DIR)/retirement
	$(PYTHON) test/formal_retirement.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)" --yyjson $(SERVING_DIR)/yyjson.o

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
	$(PYTHON) test/formal_admission.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)" --yyjson $(SERVING_DIR)/yyjson.o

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
	$(PYTHON) test/formal_notification.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)" --yyjson $(SERVING_DIR)/yyjson.o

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

ifneq ($(filter Linux Darwin FreeBSD OpenBSD NetBSD,$(TARGET_OS)),)

# Shutdown drain, worker join and HTTP/core teardown over the two-client fixture.
$(FORMAL_DIR)/shutdown: test/formal_shutdown.c test/formal_http_fixture.h \
	test/serving_provider.h $(SERVING) $(SERVING_HEADERS) src/serving/http/server.c \
	$(SERVING_HTTP_PRIVATE) $(SERVING_HTTP_HEADERS) $(SERVING_DIR)/openjev.o $(SERVING_DIR)/yyjson.o
	@mkdir -p $(dir $@)
	$(CC) $(SERVING_CFLAGS) -Ivendor/yyjson $< $(SERVING_DIR)/openjev.o $(SERVING_DIR)/yyjson.o \
	  $(LDFLAGS) $(THREAD_LIBS) $(LDLIBS) -o $@

formal-shutdown-data-check: $(FORMAL_DIR)/shutdown
	$(PYTHON) tools/formal/shutdown.py --driver $(FORMAL_DIR)/shutdown
	$(FORMAL_DIR)/shutdown
	$(PYTHON) test/formal_shutdown.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)" --yyjson $(SERVING_DIR)/yyjson.o \
	  --openjev $(SERVING_DIR)/openjev.o

formal-shutdown-check: formal-shutdown-data-check
	$(PYTHON) tools/formal/shutdown.py --driver $(FORMAL_DIR)/shutdown --proofs

# Composition-root startup and teardown: the real worker and main over the
# linked provider double (Keel for the --cli exit dispositions).
$(FORMAL_DIR)/startup: test/formal_startup.c test/formal_http_fixture.h \
	test/serving_provider.h $(SERVE_SOURCES) $(SERVE_HEADERS) $(SERVING) $(SERVING_HEADERS) \
	src/serving/http/server.c $(SERVING_HTTP_PRIVATE) $(SERVING_HTTP_HEADERS) \
	$(SERVING_KEEL_HEADERS) $(SERVING_DIR)/openjev.o $(SERVING_DIR)/yyjson.o \
	$(SERVING_DIR)/libjb-transport-keel.a $(SERVING_DIR)/libkeel.a
	@mkdir -p $(dir $@)
	$(CC) $(SERVING_CFLAGS) -Ivendor/yyjson $< apps/serve/serve_options.c \
	  apps/serve/serve_log.c apps/serve/serve_device.c $(SERVING_DIR)/openjev.o \
	  $(SERVING_DIR)/yyjson.o $(SERVING_DIR)/libjb-transport-keel.a $(SERVING_DIR)/libkeel.a \
	  $(LDFLAGS) $(THREAD_LIBS) $(SERVE_LIBS) $(LDLIBS) -o $@

formal-startup-data-check: $(FORMAL_DIR)/startup
	$(PYTHON) tools/formal/startup.py --driver $(FORMAL_DIR)/startup
	$(PYTHON) test/formal_startup.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)" --serving $(SERVING_DIR) --build $(FORMAL_DIR)

formal-startup-check: formal-startup-data-check
	$(PYTHON) tools/formal/startup.py --driver $(FORMAL_DIR)/startup --proofs

endif

# Deadline/completion settlement, cleanup ownership, admission and transport cutoff arithmetic.
$(FORMAL_DIR)/deadlines: test/formal_deadlines.c test/serving_provider.h $(SERVING) \
	$(SERVING_HEADERS) src/serving/transports/keel/deadline.h $(SERVING_DIR)/yyjson.o
	@mkdir -p $(dir $@)
	$(FORMAL_DRIVER)

formal-deadlines-data-check: $(FORMAL_DIR)/deadlines
	$(PYTHON) tools/formal/deadlines.py --driver $(FORMAL_DIR)/deadlines
	$(PYTHON) test/formal_deadlines.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)" --yyjson $(SERVING_DIR)/yyjson.o

formal-deadlines-check: formal-deadlines-data-check
	$(PYTHON) tools/formal/deadlines.py --driver $(FORMAL_DIR)/deadlines --proofs

# HTTP collected-answer writes, backpressure, stall, disconnect and retirement. The
# driver includes the real core and coordinator and links the HTTP archive.
$(FORMAL_DIR)/http-flow: test/formal_http_flow.c test/formal_http_fixture.h test/serving_provider.h \
	$(SERVING) \
	$(SERVING_HEADERS) src/serving/http/server.c $(SERVING_HTTP_PRIVATE) $(SERVING_HTTP_HEADERS) \
	$(SERVING_DIR)/libjb-serving-http.a
	@mkdir -p $(dir $@)
	$(CC) $(SERVING_CFLAGS) -Ivendor/yyjson $< $(SERVING_DIR)/libjb-serving-http.a $(LDFLAGS) \
	  $(THREAD_LIBS) $(LDLIBS) -o $@

formal-http-flow-data-check: $(FORMAL_DIR)/http-flow
	$(PYTHON) tools/formal/http_flow.py --driver $(FORMAL_DIR)/http-flow
	$(FORMAL_DIR)/http-flow
	$(PYTHON) test/formal_http_flow.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)" \
	  --http $(SERVING_DIR)/libjb-serving-http.a

formal-http-flow-check: formal-http-flow-data-check
	$(PYTHON) tools/formal/http_flow.py --driver $(FORMAL_DIR)/http-flow --proofs

# Provider drivers include the real provider.c over test/formal_provider.h's library double.
FORMAL_PROVIDER_DRIVER = $(CC) $(CPPFLAGS) $(JB_CFLAGS) -Iinclude -Isrc -Itest $< $(LDFLAGS) \
	$(LDLIBS) -o $@

# Provider cancellation: flag exchange against the run's claims and layer checks.
$(FORMAL_DIR)/cancellation: test/formal_cancel.c test/formal_provider.h src/infer/provider.c \
	$(PUBLIC_HEADERS) $(PRIVATE_HEADERS)
	@mkdir -p $(dir $@)
	$(FORMAL_PROVIDER_DRIVER)

formal-cancellation-data-check: $(FORMAL_DIR)/cancellation
	$(PYTHON) tools/formal/cancellation.py --driver $(FORMAL_DIR)/cancellation
	$(FORMAL_DIR)/cancellation
	$(PYTHON) test/formal_cancellation.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)"

formal-cancellation-check: formal-cancellation-data-check
	$(PYTHON) tools/formal/cancellation.py --driver $(FORMAL_DIR)/cancellation --proofs

# Provider handle ownership: counts, close guards and caller obligations.
$(FORMAL_DIR)/handles: test/formal_handles.c test/formal_provider.h src/infer/provider.c \
	$(PUBLIC_HEADERS) $(PRIVATE_HEADERS)
	@mkdir -p $(dir $@)
	$(FORMAL_PROVIDER_DRIVER)

formal-handles-data-check: $(FORMAL_DIR)/handles
	$(PYTHON) tools/formal/handles.py --driver $(FORMAL_DIR)/handles
	$(FORMAL_DIR)/handles
	$(PYTHON) test/formal_handles.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)"

formal-handles-check: formal-handles-data-check
	$(PYTHON) tools/formal/handles.py --driver $(FORMAL_DIR)/handles --proofs

ifneq ($(filter Linux Darwin FreeBSD OpenBSD NetBSD,$(TARGET_OS)),)

# Worker-step outcome classification (Jev Bush scope): rejection, provider
# faults and the one-result check, exported from the real core.
$(FORMAL_DIR)/classification: test/formal_classification.c test/serving_provider.h $(SERVING) \
	$(SERVING_HEADERS) $(SERVING_DIR)/yyjson.o
	@mkdir -p $(dir $@)
	$(FORMAL_DRIVER)

formal-classification-data-check: $(FORMAL_DIR)/classification
	$(PYTHON) tools/formal/classification.py --driver $(FORMAL_DIR)/classification
	$(PYTHON) test/formal_classification.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)" --yyjson $(SERVING_DIR)/yyjson.o

formal-classification-check: formal-classification-data-check
	$(PYTHON) tools/formal/classification.py --driver $(FORMAL_DIR)/classification --proofs

# Principal-scoped prefix clearing (Jev Bush scope) at bind and before a
# principal change, exported from the real core.
$(FORMAL_DIR)/prefix-scope: test/formal_prefix_scope.c test/serving_provider.h $(SERVING) \
	$(SERVING_HEADERS) $(SERVING_DIR)/yyjson.o
	@mkdir -p $(dir $@)
	$(FORMAL_DRIVER)

formal-prefix-scope-data-check: $(FORMAL_DIR)/prefix-scope
	$(PYTHON) tools/formal/prefix_scope.py --driver $(FORMAL_DIR)/prefix-scope
	$(PYTHON) test/formal_prefix_scope.py --cc "$(CC)" --flags="$(CFLAGS) $(LDFLAGS)" --yyjson $(SERVING_DIR)/yyjson.o

formal-prefix-scope-check: formal-prefix-scope-data-check
	$(PYTHON) tools/formal/prefix_scope.py --driver $(FORMAL_DIR)/prefix-scope --proofs

endif

formal-data-check: $(patsubst %,formal-%-data-check,$(FORMAL_SCOPES))
formal-check: $(patsubst %,formal-%-check,$(FORMAL_SCOPES))
check: formal-data-check

endif
