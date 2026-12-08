------------------------ MODULE CancelData ------------------------
\* Generated from the real C provider by tools/formal/cancellation.py; do not edit.
EXTENDS Naturals
Disposition(s, f) == CASE s = 0 /\ f = 0 -> 1
    [] s = 0 /\ f = 1 -> 2
    [] s = 1 /\ f = 0 -> 1
    [] s = 1 /\ f = 1 -> 2
    [] s = 2 /\ f = 0 -> 3
    [] s = 2 /\ f = 1 -> 3
    [] s = 3 /\ f = 0 -> 3
    [] s = 3 /\ f = 1 -> 3
    [] s = 4 /\ f = 0 -> 3
    [] s = 4 /\ f = 1 -> 3
FlagAfter(s, f) == CASE s = 0 /\ f = 0 -> 1
    [] s = 0 /\ f = 1 -> 1
    [] s = 1 /\ f = 0 -> 1
    [] s = 1 /\ f = 1 -> 1
    [] s = 2 /\ f = 0 -> 0
    [] s = 2 /\ f = 1 -> 1
    [] s = 3 /\ f = 0 -> 0
    [] s = 3 /\ f = 1 -> 1
    [] s = 4 /\ f = 0 -> 0
    [] s = 4 /\ f = 1 -> 1
Claims(s) == CASE s = 0 -> 1
    [] s = 1 -> 0
    [] s = 2 -> 0
    [] s = 3 -> 0
    [] s = 4 -> 0
Acquires(b) == CASE b = 0 -> 1
    [] b = 1 -> 0
Decides(f) == CASE f = 0 -> 1
    [] f = 1 -> 0
Classify(o) == CASE o = 0 -> 2
    [] o = 1 -> 3
    [] o = 2 -> 4
    [] o = 3 -> 4
Poisons(o) == CASE o = 0 -> 0
    [] o = 1 -> 0
    [] o = 2 -> 0
    [] o = 3 -> 1
==================================================================
