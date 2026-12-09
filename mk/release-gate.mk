# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Original Jev Bush rules. The pull-based release gate (tools/release_gate.py,
# deploy/release-gate/README.md): signature verification with throwaway keys,
# release selection against a stub gh, token policy and plan mode. Never
# contacts GitHub; skips when gpg or git is missing.

.PHONY: release-gate-check

ifneq ($(filter Linux Darwin FreeBSD OpenBSD NetBSD,$(TARGET_OS)),)

release-gate-check:
	$(PYTHON) test/release_gate.py

check: release-gate-check

endif
