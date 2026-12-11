# Live service checks — 2026-12-12

**Result: passed**.

| Check | Result | Evidence |
| --- | --- | --- |
| Unusable-session exit | pass | poison HTTP 503; old process {'code': 'exited', 'status': '1', 'result': 'exit-code'}; restart after 5.007840882986784 s (RestartSec 5.0); NRestarts (0, 1); decision after HTTP 200 |
| CPUAffinity= drop-ins | pass | live-640b0335-a: set 0–15, systemd applied it, 19 threads (19 pinned to one CPU), masks inside and covering the set, 5491 samples, last-run CPUs outside: 0; live-640b0335-b: set 16–31, systemd applied it, 19 threads (19 pinned to one CPU), masks inside and covering the set, 5491 samples, last-run CPUs outside: 0; load {"200": 69} |
| Rolling restart behind HAProxy | pass | 4 clients, 106 requests, statuses {"200": 106}, served by {"live-640b0335-a": 53, "live-640b0335-b": 53}; live-640b0335-a drained in 3.015 s, back in 61.22 s, live-640b0335-b drained in 2.016 s, back in 59.152 s |
| Watchdog expiry | pass | SIGSTOP; timed out after 18.586 s (WatchdogSec 30.0, expected 14–32 s); old process {'code': 'exited', 'status': '0', 'result': 'watchdog'}; SIGKILL not needed; results ['success', 'watchdog']; restart after 5.111388272838667 s; same answer after: True |

Model `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4`
Proxy: haproxy@sha256:1333a4043a1ede2a5573958dc4cd640248c14f67d046b4db25b7d089ab0dc30f (HAProxy 3.2.28)
Cleanup: instances removed True, proxy removed True.

Throwaway user units from the shipped template, activated by deploy/activate.sh; unit state polled every 0.1 s. The fault host is jb-serve's main over the provider double, not the production binary.
