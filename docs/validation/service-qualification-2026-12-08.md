# Service qualification — 2026-12-08

Throwaway instance `jev-bush@qual-119610172b.service` on port 32903. **Result: passed**.

| Step | Release | MainPID | NRestarts | Unready seen | Seconds |
| --- | --- | --- | --- | --- | --- |
| check-config |  |  |  |  |  |
| initial | a | 2844634 | 0 | False | 0.017 |
| crash-restart | a | 2844971 | 1 | True | 52.95 |
| activate-second | b | 2845404 | 0 | False | 0.012 |
| rollback | a | 2845736 | 0 | False | 0.011 |
| clean-stop |  |  |  |  |  |

Cleanup: worker stopped True, files removed True. Decision probe sha256 `c8d2f25df7fd53130b1818e6909296e77b6347fb79d78782ddb5fd2628b6024a` was identical after every restart and activation.

Not exercised: host reboot, lingering/boot start, the hardening drop-in, watchdog expiry, a failing release start.
