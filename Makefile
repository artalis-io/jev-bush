# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
.DEFAULT_GOAL := all

include mk/toolchain.mk
include config/sources.mk

MODULAR_OBJECTS = $(patsubst %.c,.build/modular/%.o,$(LIBRARY_SOURCES) $(CLI_SOURCES))

.PHONY: all clean check check-amalgamation debug format install install-hooks lint sanitize \
	thread-sanitize uninstall FORCE

FORCE:

.build:
	mkdir -p $@

# Compiler-option changes are build inputs. Preserve the timestamp when the
# configuration is identical so ordinary incremental builds remain cheap.
.build/config: FORCE | .build
	@printf '%s\n' 'CC=$(CC)' 'CPPFLAGS=$(CPPFLAGS)' 'JB_CFLAGS=$(JB_CFLAGS)' \
	  'OMPFLAGS=$(OMPFLAGS)' 'LDFLAGS=$(LDFLAGS)' 'LDLIBS=$(LDLIBS)' \
	  'SOFLAGS=$(SOFLAGS)' > $@.tmp
	@cmp -s $@.tmp $@ || mv $@.tmp $@
	@rm -f $@.tmp

.build/jev-bush.pc: jev-bush.pc.in VERSION .build/config | .build
	sed -e 's|@VERSION@|$(VERSION)|g' -e 's|@PRIVATE_LIBS@|$(PRIVATE_LIBS)|g' $< > $@

all: jb libjb.a $(SHARED_NAME)

# The generated distribution. Shipped binaries and libraries build from it.
# tools/amalgamate.py writes dist/jb.c, then dist/jb.h.
dist/jb.c: $(PUBLIC_HEADERS) $(PRIVATE_HEADERS) $(LIBRARY_SOURCES) $(CLI_SOURCES) \
	config/sources.mk tools/amalgamate.py
	$(PYTHON) tools/amalgamate.py

dist/jb.h: dist/jb.c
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
	$(CC) $(CPPFLAGS) $(JB_CFLAGS) $(OMPFLAGS) dist/jb.c $(LDFLAGS) $(OMPFLAGS) $(LDLIBS) -o $@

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

test-library-api: test/library_api.c libjb.a $(PUBLIC_HEADERS)
	$(CC) $(CPPFLAGS) $(JB_CFLAGS) -Iinclude test/library_api.c libjb.a $(LDFLAGS) $(OMPFLAGS) $(LDLIBS) -o $@

check: check-amalgamation jb jb-modular test-library-faults test-library-api
	./jb --selftest
	./jb-modular --selftest
	./test-library-faults
	./test-library-api
	sh tools/check_requests.sh ./jb

debug:
	$(MAKE) clean
	$(MAKE) CFLAGS='-O0 -g -fno-omit-frame-pointer' WARNFLAGS='$(STRICT_WARNFLAGS)' HARDEN_CFLAGS= check

sanitize:
	$(MAKE) clean
	$(MAKE) CC=clang CFLAGS='-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all' WARNFLAGS='$(STRICT_WARNFLAGS)' HARDEN_CFLAGS= LDFLAGS='-fsanitize=address,undefined' check

thread-sanitize:
	$(MAKE) clean
	$(MAKE) CC=clang CFLAGS='-O1 -g -fno-omit-frame-pointer -fsanitize=thread -fno-sanitize-recover=all' WARNFLAGS='$(STRICT_WARNFLAGS)' HARDEN_CFLAGS= LDFLAGS='-fsanitize=thread' test-library-faults test-library-api
	./test-library-faults
	./test-library-api

install: libjb.a $(SHARED_NAME) $(PUBLIC_HEADERS) .build/jev-bush.pc
	install -d $(DESTDIR)$(LIBDIR) $(DESTDIR)$(INCLUDEDIR) $(DESTDIR)$(PKGCONFIGDIR)
	install -m 0644 libjb.a $(DESTDIR)$(LIBDIR)/libjb.a
	install -m 0755 $(SHARED_REAL) $(DESTDIR)$(LIBDIR)/$(SHARED_REAL)
	ln -sf $(SHARED_REAL) $(DESTDIR)$(LIBDIR)/$(SHARED_NAME)
	@if test "$(TARGET_OS)" != Darwin; then ln -sf $(SHARED_REAL) $(DESTDIR)$(LIBDIR)/libjb.so.0; fi
	install -m 0644 include/jb.h $(DESTDIR)$(INCLUDEDIR)/jb.h
	install -m 0644 .build/jev-bush.pc $(DESTDIR)$(PKGCONFIGDIR)/jev-bush.pc

uninstall:
	rm -f $(DESTDIR)$(LIBDIR)/libjb.a $(DESTDIR)$(LIBDIR)/$(SHARED_NAME) \
	  $(DESTDIR)$(LIBDIR)/$(SHARED_REAL) $(DESTDIR)$(LIBDIR)/libjb.so.0
	rm -f $(DESTDIR)$(INCLUDEDIR)/jb.h $(DESTDIR)$(PKGCONFIGDIR)/jev-bush.pc

clean:
	rm -f jb jb-modular jb.o jb.pic.o libjb.a libjb.so libjb.so.0 libjb.so.0.2.0 libjb.so.0.3.0 \
	  libjb.so.$(VERSION) libjb.dylib libjb.0.2.0.dylib libjb.0.3.0.dylib libjb.$(VERSION).dylib \
	  test-library-faults test-library-api
	rm -rf .build
