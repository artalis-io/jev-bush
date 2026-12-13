# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Adapted from inkleberry 23eecb5 Makefile (serving rules); shared-component candidate.
# Optional POSIX serving stack: lifecycle core, OpenJev HTTP coordinator, Keel
# transport and the jb-serve composition root. Copied from Inkleberry Finn's
# serving rules (shared-component candidate). libjb and dist/ never link it.

SERVING_DIR = .build/serving
# The Keel event backend linked: BACKEND (from the environment, as Keel's own
# build reads it) or Keel's default, epoll on Linux and kqueue elsewhere.
# jb-serve reports it at startup and in /metrics (jb_serving_build_info).
KEEL_BACKEND_NAME := $(if $(BACKEND),$(BACKEND),$(if $(filter Linux,$(TARGET_OS)),epoll,kqueue))
KEEL_BACKEND_FLAG = -DJB_KEEL_BACKEND='"$(KEEL_BACKEND_NAME)"'
# Position independent like the executables that link them.
SERVING_CFLAGS = $(CFLAGS) $(WARNFLAGS) $(HARDEN_CFLAGS) $(HARDEN_EXE_CFLAGS) -Iinclude
THREAD_LIBS = -pthread
# jb-serve opens the CUDA driver with dlopen for JB_SERVE_DEVICE=cuda.
ifeq ($(TARGET_OS),Linux)
SERVE_LIBS = -ldl
endif

.PHONY: serving serving-check serving-dependency-check serving-boundary-check \
	serving-sanitize serving-thread-sanitize serving-completion-sanitize serving-options-check \
	http-examples-check \
	serve-device-check serve-fault-check mcp-check

serving-dependency-check:
	$(PYTHON) tools/check_serving_dependencies.py
	$(PYTHON) tools/check_shared_components.py

serving-boundary-check:
	$(PYTHON) tools/check_serving_boundaries.py
	$(PYTHON) test/serving_boundaries.py

generated-check: serving-dependency-check
lint: serving-boundary-check

ifneq ($(filter Linux Darwin FreeBSD OpenBSD NetBSD,$(TARGET_OS)),)

$(SERVING_DIR)/core.o: $(SERVING) $(SERVING_HEADERS) $(PUBLIC_HEADERS) .build/config
	@mkdir -p $(dir $@)
	$(CC) $(SERVING_CFLAGS) -c $< -o $@

$(SERVING_DIR)/server.o: src/serving/http/server.c $(SERVING_HTTP_PRIVATE) $(SERVING_HTTP_HEADERS) \
	$(SERVING_HEADERS) vendor/yyjson/yyjson.h .build/config
	@mkdir -p $(dir $@)
	$(CC) $(SERVING_CFLAGS) -Ivendor/yyjson -c $< -o $@

$(SERVING_DIR)/openjev.o: src/serving/http/openjev.c $(SERVING_HTTP_PRIVATE) $(SERVING_HTTP_HEADERS) \
	$(SERVING_HEADERS) vendor/yyjson/yyjson.h .build/config
	@mkdir -p $(dir $@)
	$(CC) $(SERVING_CFLAGS) -Ivendor/yyjson -c $< -o $@

$(SERVING_DIR)/yyjson.o: vendor/yyjson/yyjson.c vendor/yyjson/yyjson.h .build/config
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(HARDEN_CFLAGS) $(HARDEN_EXE_CFLAGS) -std=c11 -Ivendor/yyjson -c $< -o $@

$(SERVING_DIR)/keel-transport.o: $(SERVING_KEEL) $(SERVING_KEEL_PRIVATE) $(SERVING_KEEL_HEADERS) \
	include/serving/jb_transport.h $(SERVING_HEADERS) .build/config
	@mkdir -p $(dir $@)
	$(CC) $(SERVING_CFLAGS) -Ivendor/keel/include -c $< -o $@

$(SERVING_DIR)/libjb-serving.a: $(SERVING_DIR)/core.o
	$(AR) rcs $@ $^

$(SERVING_DIR)/libjb-serving-http.a: $(SERVING_DIR)/server.o $(SERVING_DIR)/openjev.o \
	$(SERVING_DIR)/yyjson.o
	$(AR) rcs $@ $^

$(SERVING_DIR)/libjb-transport-keel.a: $(SERVING_DIR)/keel-transport.o
	$(AR) rcs $@ $^

# Keel's own build machinery, unmodified, with this build's sanitizer flags.
$(SERVING_DIR)/libkeel.a: config/serving-dependencies.json .build/config
	@mkdir -p $(dir $@)
	env -u MAKEFLAGS -u MFLAGS -u MAKEOVERRIDES -u CFLAGS -u CPPFLAGS -u LDFLAGS $(MAKE) -B \
	  -C vendor/keel CC='$(CC)' KEEL_LIB='$(abspath $@)' OBJDIR='$(abspath $(SERVING_DIR)/keel)' \
	  KEEL_EXTRA_CFLAGS='$(filter -fsanitize% -fno-sanitize% -fno-omit-frame-pointer -g,$(CFLAGS))' \
	  $(abspath $@)

SERVING_LIBS = $(SERVING_DIR)/libjb-serving-http.a $(SERVING_DIR)/libjb-transport-keel.a \
	$(SERVING_DIR)/libkeel.a $(SERVING_DIR)/libjb-serving.a

jb-serve: $(SERVE_SOURCES) $(SERVE_HEADERS) $(SERVING_LIBS) jb.o .build/config
	$(CC) $(SERVING_CFLAGS) $(KEEL_BACKEND_FLAG) $(OMPFLAGS) $(SERVE_SOURCES) $(SERVING_LIBS) jb.o \
	  $(LDFLAGS) $(HARDEN_EXE_LDFLAGS) $(OMPFLAGS) $(THREAD_LIBS) $(SERVE_LIBS) $(LDLIBS) -o $@

serving: jb-serve jb-mcp

# jb-mcp: MCP over stdio to a loopback jb-serve. Keel and the library's JSON
# scanner (src/core/json_scan.c), not libjb.
jb-mcp $(SERVING_DIR)/jb-mcp: $(MCP_SOURCES) $(MCP_HEADERS) $(MCP_LIBRARY_SOURCES) \
	$(PRIVATE_HEADERS) $(PUBLIC_HEADERS) $(SERVING_DIR)/libkeel.a VERSION .build/config
	$(CC) $(SERVING_CFLAGS) -DJB_MCP_VERSION='"$(VERSION)"' -Isrc -Ivendor/keel/include \
	  $(MCP_SOURCES) $(MCP_LIBRARY_SOURCES) $(SERVING_DIR)/libkeel.a \
	  $(LDFLAGS) $(HARDEN_EXE_LDFLAGS) $(THREAD_LIBS) $(LDLIBS) -o $@

$(SERVING_DIR)/serving-test: test/serving.c test/serving_provider.h $(SERVING_DIR)/libjb-serving.a \
	$(SERVING_DIR)/yyjson.o
	$(CC) $(SERVING_CFLAGS) -Ivendor/yyjson test/serving.c $(SERVING_DIR)/libjb-serving.a \
	  $(SERVING_DIR)/yyjson.o $(LDFLAGS) $(THREAD_LIBS) $(LDLIBS) -o $@

$(SERVING_DIR)/serving-http-host: test/serving_http_host.c test/serving_provider.h \
	apps/serve/serve_log.c apps/serve/serve_log.h $(SERVING_LIBS)
	$(CC) $(SERVING_CFLAGS) $(KEEL_BACKEND_FLAG) -Ivendor/yyjson test/serving_http_host.c \
	  apps/serve/serve_log.c \
	  $(SERVING_LIBS) $(LDFLAGS) $(THREAD_LIBS) $(LDLIBS) -o $@

# jb-serve's own main over the provider double, for the live service checks
# (tools/qualify_service_live.py: the unusable-session exit under the unit).
# Never installed or packaged.
$(SERVING_DIR)/serve-fault-host: test/serve_fault_host.c test/serving_provider.h \
	$(SERVE_SOURCES) $(SERVE_HEADERS) $(SERVING_LIBS) .build/config
	$(CC) $(SERVING_CFLAGS) $(KEEL_BACKEND_FLAG) -Ivendor/yyjson test/serve_fault_host.c \
	  $(filter-out apps/serve/serve.c,$(SERVE_SOURCES)) $(SERVING_LIBS) \
	  $(LDFLAGS) $(HARDEN_EXE_LDFLAGS) $(THREAD_LIBS) $(SERVE_LIBS) $(LDLIBS) -o $@

$(SERVING_DIR)/serve-options-test: test/serve_options.c apps/serve/serve_options.c \
	apps/serve/serve_options.h .build/config
	@mkdir -p $(dir $@)
	$(CC) $(SERVING_CFLAGS) test/serve_options.c apps/serve/serve_options.c $(LDFLAGS) $(LDLIBS) -o $@

serving-options-check: $(SERVING_DIR)/serve-options-test
	$(PYTHON) test/serve_options.py $(SERVING_DIR)/serve-options-test

# JB_SERVE_DEVICE=cuda without a GPU: jb-serve's startup device check against
# a fake CUDA driver and NVRTC (test/fake_cuda.c) found on the library path.
ifeq ($(TARGET_OS),Darwin)
FAKE_CUDA_FLAGS = -dynamiclib
else
FAKE_CUDA_FLAGS = -shared -fPIC
endif

$(SERVING_DIR)/fake-cuda/libcuda.so.1: test/fake_cuda.c .build/config
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(WARNFLAGS) $(FAKE_CUDA_FLAGS) test/fake_cuda.c $(THREAD_LIBS) -o $@
	cp $@ $(dir $@)libnvrtc.so

$(SERVING_DIR)/serve-device-test: test/serve_device.c apps/serve/serve_device.c \
	apps/serve/serve_device.h .build/config
	@mkdir -p $(dir $@)
	$(CC) $(SERVING_CFLAGS) test/serve_device.c apps/serve/serve_device.c $(LDFLAGS) \
	  $(HARDEN_EXE_LDFLAGS) $(SERVE_LIBS) $(LDLIBS) -o $@

# jb-serve's main over the provider double: notify, watchdog pings and the exit
# after an unusable session, without systemd (test/serve_fault_host.py).
serve-fault-check: $(SERVING_DIR)/serve-fault-host $(SERVING_DIR)/fake-cuda/libcuda.so.1
	$(PYTHON) test/serve_fault_host.py $(SERVING_DIR)/serve-fault-host $(SERVING_DIR)/fake-cuda

serve-device-check: $(SERVING_DIR)/serve-device-test $(SERVING_DIR)/fake-cuda/libcuda.so.1 jb-serve
	$(PYTHON) test/serve_device.py $(SERVING_DIR)/serve-device-test $(SERVING_DIR)/fake-cuda ./jb-serve

serving-check: $(SERVING_DIR)/serving-test $(SERVING_DIR)/serving-http-host jb-serve \
	serving-options-check serve-device-check serve-fault-check
	$(SERVING_DIR)/serving-test
	$(PYTHON) test/serving_supervisor.py $(SERVING_DIR)/serving-test
	$(PYTHON) test/serving_http.py $(SERVING_DIR)/serving-http-host
	./jb-serve --version
	$(MAKE) qualify-http-dry-run

# examples/http (curl, standard-library and OpenAI SDK clients) against the fake,
# so the examples in docs/serving-operations.md cannot drift from the API.
http-examples-check: $(SERVING_DIR)/serving-http-host
	$(PYTHON) test/http_examples.py $(SERVING_DIR)/serving-http-host

serving-check: http-examples-check

mcp-check: jb-mcp $(SERVING_DIR)/serving-http-host
	$(PYTHON) test/mcp.py ./jb-mcp $(SERVING_DIR)/serving-http-host

serving-check: mcp-check

check: serving-check

serving-sanitize:
	$(MAKE) SERVING_DIR=.build/serving-asan CC=clang \
	  CFLAGS='-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all' \
	  LDFLAGS='-fsanitize=address,undefined' HARDEN_CFLAGS= \
	  .build/serving-asan/serving-test .build/serving-asan/serving-http-host \
	  .build/serving-asan/jb-mcp
	.build/serving-asan/serving-test
	$(PYTHON) test/serving_http.py .build/serving-asan/serving-http-host
	$(PYTHON) test/mcp.py .build/serving-asan/jb-mcp .build/serving-asan/serving-http-host

# The same suites over Keel's completion model: its portable pollcomp backend,
# under ASan/UBSan in a separate build directory. Readiness (the default) is
# what jb-serve qualifies; this keeps the completion path equivalent
# (docs/serving.md, event backends).
serving-completion-sanitize:
	BACKEND=pollcomp $(MAKE) SERVING_DIR=.build/serving-pollcomp CC=clang \
	  CFLAGS='-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all' \
	  LDFLAGS='-fsanitize=address,undefined' HARDEN_CFLAGS= \
	  .build/serving-pollcomp/serving-test .build/serving-pollcomp/serving-http-host \
	  .build/serving-pollcomp/jb-mcp
	.build/serving-pollcomp/serving-test
	$(PYTHON) test/serving_http.py .build/serving-pollcomp/serving-http-host
	$(PYTHON) test/http_examples.py .build/serving-pollcomp/serving-http-host
	$(PYTHON) test/mcp.py .build/serving-pollcomp/jb-mcp .build/serving-pollcomp/serving-http-host

serving-thread-sanitize:
	$(MAKE) SERVING_DIR=.build/serving-tsan CC=clang CFLAGS='-O1 -g -fsanitize=thread' \
	  LDFLAGS='-fsanitize=thread' HARDEN_CFLAGS= \
	  .build/serving-tsan/serving-test .build/serving-tsan/serving-http-host \
	  .build/serving-tsan/jb-mcp
	.build/serving-tsan/serving-test
	$(PYTHON) test/serving_http.py .build/serving-tsan/serving-http-host
	$(PYTHON) test/mcp.py .build/serving-tsan/jb-mcp .build/serving-tsan/serving-http-host

thread-sanitize: serving-thread-sanitize

# The server, its dependency licenses and the user-service templates. Not part
# of `install`: the library installs without the serving stack.
SERVING_SHARE = $(PREFIX)/share/jev-bush
.PHONY: install-serving uninstall-serving serving-install-check
install-serving: jb-serve jb-mcp
	install -d $(DESTDIR)$(BINDIR) $(DESTDIR)$(SERVING_SHARE)/serving-licenses
	install -m 0755 jb-serve $(DESTDIR)$(BINDIR)/jb-serve
	install -m 0755 jb-mcp $(DESTDIR)$(BINDIR)/jb-mcp
	install -m 0644 vendor/keel/LICENSE $(DESTDIR)$(SERVING_SHARE)/serving-licenses/keel.LICENSE
	install -m 0644 vendor/yyjson/LICENSE $(DESTDIR)$(SERVING_SHARE)/serving-licenses/yyjson.LICENSE
	install -m 0644 vendor/serving-licenses/llhttp.LICENSE \
	  $(DESTDIR)$(SERVING_SHARE)/serving-licenses/llhttp.LICENSE
	@# deploy/activate.sh compares the installed unit with the release's
	@# share/jev-bush/jev-bush@.service, so the templates sit directly there.
	install -m 0644 deploy/jev-bush@.service deploy/hardening.conf deploy/service.env.example \
	  deploy/mcp.example.json $(DESTDIR)$(SERVING_SHARE)/
	install -m 0755 deploy/activate.sh $(DESTDIR)$(SERVING_SHARE)/activate.sh

uninstall-serving:
	rm -f $(DESTDIR)$(BINDIR)/jb-serve $(DESTDIR)$(BINDIR)/jb-mcp
	rm -rf $(DESTDIR)$(SERVING_SHARE)/serving-licenses
	rm -f $(DESTDIR)$(SERVING_SHARE)/jev-bush@.service $(DESTDIR)$(SERVING_SHARE)/hardening.conf \
	  $(DESTDIR)$(SERVING_SHARE)/service.env.example $(DESTDIR)$(SERVING_SHARE)/activate.sh \
	  $(DESTDIR)$(SERVING_SHARE)/mcp.example.json

serving-install-check: jb-serve jb-mcp
	rm -rf .build/serving-stage
	$(MAKE) install-serving DESTDIR=$(CURDIR)/.build/serving-stage
	.build/serving-stage$(BINDIR)/jb-serve --version
	.build/serving-stage$(BINDIR)/jb-mcp --version
	.build/serving-stage$(BINDIR)/jb-mcp --check-config \
	  --config .build/serving-stage$(SERVING_SHARE)/mcp.example.json
	test -f .build/serving-stage$(SERVING_SHARE)/serving-licenses/keel.LICENSE
	test -x .build/serving-stage$(SERVING_SHARE)/activate.sh
	cmp deploy/jev-bush@.service .build/serving-stage$(SERVING_SHARE)/jev-bush@.service
	$(MAKE) uninstall-serving DESTDIR=$(CURDIR)/.build/serving-stage
	test ! -e .build/serving-stage$(BINDIR)/jb-serve
	test ! -e .build/serving-stage$(BINDIR)/jb-mcp
	test ! -e .build/serving-stage$(SERVING_SHARE)/jev-bush@.service

install-check: serving-install-check

endif
