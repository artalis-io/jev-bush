# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Compiler, platform and hardening policy. The root Makefile includes this
# before any rule; override variables on the make command line.

CC ?= cc
AR ?= ar
PYTHON ?= python3
PREFIX ?= /usr/local
LIBDIR ?= $(PREFIX)/lib
INCLUDEDIR ?= $(PREFIX)/include
PKGCONFIGDIR ?= $(LIBDIR)/pkgconfig
VERSION := $(shell cat VERSION)

CFLAGS ?= -O3
WARNFLAGS ?= -std=c11 -Wall -Wextra -pedantic
OMPFLAGS ?=
LDLIBS ?= -lm
SOFLAGS = -fPIC -fvisibility=hidden -DJB_NO_MAIN -DJB_SHARED -DJB_BUILD_SHARED
PRIVATE_LIBS = -lm

ifneq ($(findstring -fopenmp,$(OMPFLAGS)),)
PRIVATE_LIBS += $(OMPFLAGS)
endif
ifneq ($(findstring -DJB_CUDA,$(CPPFLAGS) $(CFLAGS)),)
PRIVATE_LIBS += -ldl -lpthread
endif

TARGET_OS ?= $(shell uname -s 2>/dev/null)
HARDEN_CFLAGS = -fstack-protector-strong
ifeq ($(TARGET_OS),Darwin)
SHARED_NAME = libjb.dylib
SHARED_REAL = libjb.$(VERSION).dylib
SHARED_FLAGS = -dynamiclib -Wl,-install_name,$(LIBDIR)/libjb.dylib
else
SHARED_NAME = libjb.so
SHARED_REAL = libjb.so.$(VERSION)
SHARED_FLAGS = -shared -Wl,-soname,libjb.so.0
HARDEN_CFLAGS += -D_FORTIFY_SOURCE=3
HARDEN_LDFLAGS = -Wl,-z,relro,-z,now,-z,noexecstack
endif

JB_CFLAGS = $(CFLAGS) $(WARNFLAGS) $(HARDEN_CFLAGS)
LDFLAGS += $(HARDEN_LDFLAGS)

# Flags for the debug, sanitizer and thread-sanitizer variants of `check`.
STRICT_WARNFLAGS = -std=c11 -Wall -Wextra -pedantic -Wshadow -Wformat=2 -Werror
