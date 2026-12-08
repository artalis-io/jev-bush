----------------------- MODULE HandlesData -----------------------
\* Generated from the real C provider by tools/formal/handles.py; do not edit.
EXTENDS Naturals
ModelCloseAllowed(n) == CASE n = 0 -> 1
    [] n = 1 -> 0
    [] n = 2 -> 0
LoadState(s, f) == CASE s = 0 /\ f = 0 -> 1
    [] s = 0 /\ f = 1 -> 2
    [] s = 1 /\ f = 0 -> 1
    [] s = 1 /\ f = 1 -> 1
    [] s = 2 /\ f = 0 -> 2
    [] s = 2 /\ f = 1 -> 2
SessionCreateAllowed(s) == CASE s = 0 -> 0
    [] s = 1 -> 1
    [] s = 2 -> 0
SessionCloseAllowed(n) == CASE n = 0 -> 1
    [] n = 1 -> 0
    [] n = 2 -> 0
RequestCloseAllowed(s) == CASE s = 0 -> 1
    [] s = 1 -> 0
    [] s = 2 -> 1
    [] s = 3 -> 1
    [] s = 4 -> 1
ClearAllowed(b) == CASE b = 0 -> 1
    [] b = 1 -> 0
==================================================================
