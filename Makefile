# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
.DEFAULT_GOAL := all

include mk/toolchain.mk
include config/sources.mk

MODULAR_OBJECTS = $(patsubst %.c,.build/modular/%.o,$(LIBRARY_SOURCES) $(CLI_SOURCES))

.PHONY: cuda-context-check all clean check check-amalgamation debug format install install-hooks lint sanitize \
	thread-sanitize uninstall generated-check abi-contract-check namespace-check cxx-check \
	install-check install-contract-check harden-check fuzz-smoke source-package \
	embedding-package runtime-package packages release-check FORCE

FORCE:

.build:
	mkdir -p $@

# Compiler-option changes are build inputs. Preserve the timestamp when the
# configuration is identical so ordinary incremental builds remain cheap.
.build/config: FORCE | .build
	@printf '%s\n' 'CC=$(CC)' 'CPPFLAGS=$(CPPFLAGS)' 'JB_CFLAGS=$(JB_CFLAGS)' \
	  'OMPFLAGS=$(OMPFLAGS)' 'LDFLAGS=$(LDFLAGS)' 'LDLIBS=$(LDLIBS)' \
	  'SOFLAGS=$(SOFLAGS)' 'HARDEN_EXE=$(HARDEN_EXE_CFLAGS) $(HARDEN_EXE_LDFLAGS)' > $@.tmp
	@cmp -s $@.tmp $@ || mv $@.tmp $@
	@rm -f $@.tmp

.build/jev-bush.pc: jev-bush.pc.in VERSION FORCE | .build
	sed -e 's|@PREFIX@|$(PC_PREFIX)|g' -e 's|@LIBDIR@|$(PC_LIBDIR)|g' \
	  -e 's|@INCLUDEDIR@|$(PC_INCLUDEDIR)|g' -e 's|@VERSION@|$(VERSION)|g' \
	  -e 's|@PRIVATE_LIBS@|$(PRIVATE_LIBS)|g' $< > $@

all: jb libjb.a $(SHARED_NAME)

# The generated distribution. Shipped binaries and libraries build from it.
# tools/amalgamate.py writes dist/jb.c, then the public header copies.
dist/jb.c: $(PUBLIC_HEADERS) $(PRIVATE_HEADERS) $(LIBRARY_SOURCES) $(CLI_SOURCES) \
	config/sources.mk tools/amalgamate.py
	$(PYTHON) tools/amalgamate.py

dist/jb.h dist/jb_infer.h: dist/jb.c
	@:

check-amalgamation:
	$(PYTHON) tools/amalgamate.py --check
	$(PYTHON) tools/check_version.py
	$(PYTHON) tools/check_error_boundaries.py dist/jb.c include/jb.h
	$(PYTHON) tools/check_parallel_regions.py dist/jb.c

format:
	tools/format.sh

lint:
	tools/lint.sh

install-hooks:
	git config core.hooksPath .githooks

jb: $(DIST) .build/config
	$(CC) $(CPPFLAGS) $(JB_CFLAGS) $(HARDEN_EXE_CFLAGS) $(OMPFLAGS) dist/jb.c $(LDFLAGS) \
	  $(HARDEN_EXE_LDFLAGS) $(OMPFLAGS) $(LDLIBS) -o $@

jb.o: $(DIST) .build/config
	$(CC) $(CPPFLAGS) $(JB_CFLAGS) $(OMPFLAGS) -DJB_NO_MAIN -c dist/jb.c -o $@

jb.pic.o: $(DIST) .build/config
	$(CC) $(CPPFLAGS) $(JB_CFLAGS) $(OMPFLAGS) $(SOFLAGS) -c dist/jb.c -o $@

libjb.a: jb.o
	$(AR) rcs $@ $<

$(SHARED_REAL): jb.pic.o
	$(CC) $(SHARED_FLAGS) $(LDFLAGS) $(OMPFLAGS) $< $(LDLIBS) -o $@

$(SHARED_NAME): $(SHARED_REAL)
	ln -sf $(SHARED_REAL) $(SHARED_NAME)
	@if test "$(TARGET_OS)" != Darwin; then ln -sf $(SHARED_REAL) libjb.so.0; fi

# The modular build compiles each source as its own translation unit. It is
# not shipped; check runs its strict self-test, whose kernel results must be
# bit-identical to the amalgamation's.
.build/modular/%.o: %.c $(PUBLIC_HEADERS) $(PRIVATE_HEADERS) .build/config
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(JB_CFLAGS) $(OMPFLAGS) -Iinclude -Isrc -c $< -o $@

jb-modular: $(MODULAR_OBJECTS)
	$(CC) $(MODULAR_OBJECTS) $(LDFLAGS) $(OMPFLAGS) $(LDLIBS) -o $@

test-library-faults: test/library_faults.c libjb.a $(PUBLIC_HEADERS)
	$(CC) $(CPPFLAGS) $(JB_CFLAGS) -Iinclude test/library_faults.c libjb.a $(LDFLAGS) $(OMPFLAGS) $(LDLIBS) -o $@

# The provider contract; with a checkpoint it also runs model-backed checks
# (see .github/workflows/model-release.yml).
test-provider: test/provider.c libjb.a $(PUBLIC_HEADERS)
	$(CC) $(CPPFLAGS) $(JB_CFLAGS) -Iinclude test/provider.c libjb.a $(LDFLAGS) $(OMPFLAGS) $(LDLIBS) \
	  $(if $(filter Linux,$(TARGET_OS)),-lpthread,) -o $@

# SHA-256 against hashlib, through the amalgamation.
.build/sha256: test/sha256.c $(DIST) | .build
	$(CC) $(CPPFLAGS) $(JB_CFLAGS) test/sha256.c $(LDFLAGS) $(LDLIBS) -o $@

test-library-api: test/library_api.c libjb.a $(PUBLIC_HEADERS)
	$(CC) $(CPPFLAGS) $(JB_CFLAGS) -Iinclude test/library_api.c libjb.a $(LDFLAGS) $(OMPFLAGS) $(LDLIBS) -o $@

# On a CUDA host only (not part of check): the caller's context survives
# Jev Bush's calls, and the accelerator is published once ready.
.build/cuda-context: test/cuda_context.c $(DIST) | .build
	$(CC) -O1 -std=c11 -DJB_CUDA test/cuda_context.c -ldl -lpthread -lm -o $@

cuda-context-check: .build/cuda-context
	.build/cuda-context

# White-box regressions for internals (test/internals.c includes dist/jb.c).
.build/internals: test/internals.c $(DIST) | .build
	$(CC) $(CPPFLAGS) $(JB_CFLAGS) test/internals.c $(LDFLAGS) $(OMPFLAGS) $(LDLIBS) -o $@

check: generated-check check-amalgamation jb jb-modular test-library-faults test-library-api \
	test-provider .build/sha256 .build/internals abi-contract-check namespace-check cxx-check
	./jb --selftest
	./jb-modular --selftest
	./test-library-faults
	./test-library-api
	./test-provider
	.build/internals
	$(PYTHON) test/guards.py
	$(PYTHON) test/math_flags.py '$(CC)'
	$(PYTHON) test/sha256.py .build/sha256
	sh tools/check_requests.sh ./jb

# Generated files and version strings match their sources.
generated-check:
	$(PYTHON) tools/amalgamate.py --check
	$(PYTHON) tools/check_version.py

# The public structure layouts and discriminants match the recorded fixture.
.build/abi-contract: test/abi_contract.c libjb.a $(PUBLIC_HEADERS) | .build
	$(CC) $(CPPFLAGS) $(JB_CFLAGS) -Iinclude test/abi_contract.c libjb.a $(LDFLAGS) $(OMPFLAGS) $(LDLIBS) -o $@

abi-contract-check: .build/abi-contract
	$(PYTHON) test/abi_contract.py .build/abi-contract

# Libraries export exactly the public jb_ functions; jb.h stays in jb_/JB_.
namespace-check: libjb.a $(SHARED_REAL)
	$(PYTHON) test/namespace.py libjb.a $(SHARED_REAL)

# jb.h compiles as C++11 and links with C linkage.
.build/cxx-consumer: test/cxx_consumer.cc libjb.a $(PUBLIC_HEADERS) | .build
	$(CXX) -std=c++11 -Wall -Wextra -pedantic -Werror -Iinclude test/cxx_consumer.cc libjb.a \
	  $(LDFLAGS) $(OMPFLAGS) $(LDLIBS) -o $@

cxx-check: .build/cxx-consumer
	$(CXX) -std=c++11 -Wall -Wextra -pedantic -Werror -fsyntax-only -x c++ dist/jb.h
	$(CXX) -std=c++11 -Wall -Wextra -pedantic -Werror -fsyntax-only -Idist -x c++ dist/jb_infer.h
	./.build/cxx-consumer

# A staged install (the configured PREFIX under .build/stage) builds and runs
# C and C++ consumers, shared and static. The static consumers link libjb.a
# alone and must run without a library path. The pkg-config file is
# relocatable for the default layout, which this check assumes.
STAGE = $(CURDIR)/.build/stage
install-check: all
	rm -rf .build/stage
	$(MAKE) install DESTDIR=$(STAGE)
	PKG_CONFIG_PATH=$(STAGE)$(PKGCONFIGDIR) sh -c '\
	  $(CC) -std=c11 test/installed_consumer.c $$(pkg-config --cflags --libs jev-bush) \
	    -Wl,-rpath,$(STAGE)$(LIBDIR) -o .build/installed-consumer && \
	  static_libs=$$(pkg-config --libs-only-other --libs-only-l --static jev-bush | sed "s/-ljb//") && \
	  $(CC) -std=c11 test/installed_consumer.c $$(pkg-config --cflags jev-bush) \
	    $(STAGE)$(LIBDIR)/libjb.a $$static_libs -o .build/installed-static && \
	  $(CXX) -std=c++11 test/cxx_consumer.cc $$(pkg-config --cflags jev-bush) \
	    $(STAGE)$(LIBDIR)/libjb.a $$static_libs -o .build/installed-cxx'
	DYLD_LIBRARY_PATH=$(STAGE)$(LIBDIR) ./.build/installed-consumer
	./.build/installed-static
	./.build/installed-cxx
	$(STAGE)$(BINDIR)/jb --selftest

# Custom directories, pkg-config metadata and a non-destructive uninstall.
install-contract-check:
	$(PYTHON) test/install_contract.py CC='$(CC)'

# ELF hardening of the shipped CLI and shared library (Linux).
harden-check: jb $(SHARED_REAL) jb-serve jb-mcp
	$(PYTHON) tools/check_hardening.py jb $(SHARED_REAL) jb-serve jb-mcp

# Short libFuzzer runs over the seed corpora, from the amalgamation.
fuzz-smoke: | .build
	$(FUZZ_CC) -g -O1 -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all \
	  fuzz/fuzz_json.c -lm -o .build/fuzz-json
	$(FUZZ_CC) -g -O1 -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all \
	  fuzz/fuzz_safetensors.c -lm -o .build/fuzz-safetensors
	$(FUZZ_CC) -g -O1 -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all \
	  fuzz/fuzz_validate.c -lm -o .build/fuzz-validate
	rm -rf .build/fuzz-corpus && mkdir -p .build/fuzz-corpus/json .build/fuzz-corpus/safetensors \
	  .build/fuzz-corpus/validate \
	  .build/fuzz-artifacts
	./.build/fuzz-json -max_total_time=$(FUZZ_SECONDS) -max_len=1048576 -dict=fuzz/json.dict \
	  -artifact_prefix=.build/fuzz-artifacts/ .build/fuzz-corpus/json fuzz/corpus
	./.build/fuzz-safetensors -max_total_time=$(FUZZ_SECONDS) -max_len=1048576 \
	  -dict=fuzz/safetensors.dict -artifact_prefix=.build/fuzz-artifacts/ \
	  .build/fuzz-corpus/safetensors fuzz/safetensors-corpus
	./.build/fuzz-validate -max_total_time=$(FUZZ_SECONDS) -max_len=4096 \
	  -artifact_prefix=.build/fuzz-artifacts/ .build/fuzz-corpus/validate fuzz/validate-corpus

# Deterministic, allowlisted archives with checksum manifests (.build/releases).
source-package: generated-check
	$(PYTHON) tools/release.py source

embedding-package: generated-check
	$(PYTHON) tools/release.py embedding

runtime-package: all
	$(PYTHON) tools/release.py runtime

packages: source-package embedding-package runtime-package

# Package policy, then build and run every archive from its extracted contents.
release-check: generated-check all
	$(PYTHON) test/package_policy.py
	$(PYTHON) test/release.py --cc '$(CC)' --cxx '$(CXX)'

debug:
	$(MAKE) clean
	$(MAKE) CFLAGS='-O0 -g -fno-omit-frame-pointer' WARNFLAGS='$(STRICT_WARNFLAGS)' HARDEN_CFLAGS= check

sanitize:
	$(MAKE) clean
	$(MAKE) CC=clang CXX=clang++ CFLAGS='-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all' WARNFLAGS='$(STRICT_WARNFLAGS)' HARDEN_CFLAGS= LDFLAGS='-fsanitize=address,undefined' check

thread-sanitize:
	$(MAKE) clean
	$(MAKE) CC=clang CXX=clang++ CFLAGS='-O1 -g -fno-omit-frame-pointer -fsanitize=thread -fno-sanitize-recover=all' WARNFLAGS='$(STRICT_WARNFLAGS)' HARDEN_CFLAGS= LDFLAGS='-fsanitize=thread' test-library-faults test-library-api
	./test-library-faults
	./test-library-api

install: jb libjb.a $(SHARED_NAME) $(PUBLIC_HEADERS) .build/jev-bush.pc
	install -d $(DESTDIR)$(BINDIR) $(DESTDIR)$(LIBDIR) $(DESTDIR)$(INCLUDEDIR) $(DESTDIR)$(PKGCONFIGDIR)
	install -m 0755 jb $(DESTDIR)$(BINDIR)/jb
	install -m 0644 libjb.a $(DESTDIR)$(LIBDIR)/libjb.a
	install -m 0755 $(SHARED_REAL) $(DESTDIR)$(LIBDIR)/$(SHARED_REAL)
	ln -sf $(SHARED_REAL) $(DESTDIR)$(LIBDIR)/$(SHARED_NAME)
	@if test "$(TARGET_OS)" != Darwin; then ln -sf $(SHARED_REAL) $(DESTDIR)$(LIBDIR)/libjb.so.0; fi
	install -m 0644 include/jb.h $(DESTDIR)$(INCLUDEDIR)/jb.h
	install -m 0644 include/jb_infer.h $(DESTDIR)$(INCLUDEDIR)/jb_infer.h
	install -m 0644 .build/jev-bush.pc $(DESTDIR)$(PKGCONFIGDIR)/jev-bush.pc

uninstall:
	rm -f $(DESTDIR)$(BINDIR)/jb
	rm -f $(DESTDIR)$(LIBDIR)/libjb.a $(DESTDIR)$(LIBDIR)/$(SHARED_NAME) \
	  $(DESTDIR)$(LIBDIR)/$(SHARED_REAL) $(DESTDIR)$(LIBDIR)/libjb.so.0
	rm -f $(DESTDIR)$(INCLUDEDIR)/jb.h $(DESTDIR)$(INCLUDEDIR)/jb_infer.h \
	  $(DESTDIR)$(PKGCONFIGDIR)/jev-bush.pc

clean:
	rm -f jb jb-modular jb.o jb.pic.o libjb.a libjb.so libjb.so.0 libjb.so.0.2.0 libjb.so.0.3.0 \
	  libjb.so.$(VERSION) libjb.dylib libjb.0.2.0.dylib libjb.0.3.0.dylib libjb.$(VERSION).dylib \
	  test-library-faults test-library-api test-provider jb-serve jb-mcp
	rm -rf .build

# Optional serving stack (POSIX).
include mk/serving.mk
include mk/formal.mk
include mk/qualification.mk
include mk/release-gate.mk
