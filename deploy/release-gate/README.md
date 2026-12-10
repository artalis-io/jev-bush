# Pull-based release gate

`tools/release_gate.py` runs the model-backed release gate on the qualification
host (`core`) for every signed `v*` tag, and publishes its receipt on the tag's
GitHub release. It is driven by a systemd user timer on that host. Design and
decision: [cpu-serving-qualification.md §4](../../docs/design/cpu-serving-qualification.md).

## Why pull-based

The repository is public. A self-hosted GitHub Actions runner on `core` would
run any workflow that a pull request adds, if it targets the runner's labels.
Approval settings and interaction limits reduce that risk, but they expire, and
they depend on someone reading every diff. So there is no runner. Instead, the
host polls GitHub and decides for itself what to run:

- it reads only the release list and the git history; nothing GitHub sends is
  executed;
- it runs a tag only if the tag object carries a good OpenPGP signature by a
  pinned maintainer key (`maintainer.asc`,
  `3D441DD7D59720F49CEC8E34F0F8DBD206844EC1`), names itself like its ref, and
  points at a commit. The signature is checked in a dedicated GnuPG home that
  holds only that key. Lightweight, unsigned, badly signed or foreign-signed
  tags are refused and logged, and never run;
- its only credential is a fine-grained token limited to this repository's
  contents. Only `gh` sees it, through its environment; the build never does.

`.github/workflows/model-release.yml` is still there as a manually dispatched
alternative. Tag pushes no longer trigger it.

## What one tick does

1. Takes `WORKDIR/lock` (`flock`); exits 75 if another tick holds it.
2. Lists releases and selects the non-draft `v*` releases that have no
   `model-release-TAG.json` asset and are not in `ignore_tags`.
3. Fetches the tags into `WORKDIR/mirror.git` and verifies each candidate's
   signature.
4. Checks for competing load: the 1-minute load average, processes using more
   than one core, and `nvidia-smi` compute applications (not counted when a
   `gpu` card is configured; see step 7). If the host is busy, it records what
   it saw in `WORKDIR/state/TAG.json` and exits 75; a later tick tries again.
5. Checks the signed commit out into `WORKDIR/runs/TAG-STAMP/src`. Then it
   verifies the model against that commit's `benchmarks/golden-fixture.json`
   and the dataset against its `eval/fetch_openjev.py`. A missing dataset is
   fetched with that script.
6. Runs the `model-release.yml` steps and `make qualify-http` under
   `nice -n 19 ionice -c3`, with `OMP_NUM_THREADS=THREADS OMP_PROC_BIND=close
   OMP_PLACES=cores`. The steps are build, `jb --selftest`, strict golden and
   invariance, library faults, library concurrency, provider and
   `qualify-http`, followed by the run manifest. Each step has a timeout and
   a log at `runs/TAG-STAMP/logs/STEP.log`.
7. With a `gpu` card in the config, and only when every CPU step passed, runs
   the GPU steps on that card ([CUDA design](../../docs/design/cuda-serving.md)):
   a `-DJB_CUDA` build, `jb --selftest`, strict golden and invariance with
   `CUDA_VISIBLE_DEVICES` set to the card, and `make qualify-http` with
   `--device cuda`. Before each step, the tag's own `tools/gpu_guard.py` must
   find the card idle. If it does not, or the tag predates the guard, the
   receipt says "GPU not qualified" with the reason and the CPU steps decide.
   A GPU step that runs and fails fails the gate.
8. Uploads `http-qualification-TAG.{json,md}` (and `-cuda` for the GPU run),
   then `model-release-TAG.md`, and last `model-release-TAG.json`
   (`gh release upload`, never `--clobber`). The format follows
   `docs/validation/model-release-2026-12-08.json`, plus `tag`, `tag_object`,
   `signer`, `passed`, `failed_step`, `load` and, with a card, `gpu`.

If any step fails, the gate uploads a receipt with `"passed": false` and the
failing step, so the tag is not retried on every tick. If a run is killed
without a receipt (timeout, reboot), it is retried. After `max_attempts` such
runs, the gate uploads an `interrupted` failure receipt. If an upload fails,
the next tick uploads the finished run's receipts without running the gate
again.

Exit codes: 0 nothing to do, or a passing receipt uploaded; 2 configuration
error (including token file permissions); 3 `--tag` refused; 4 gate failed
(failed receipt uploaded); 5 GitHub or upload error; 75 deferred (counts as
success); 1 anything else.

## Install on `core` (user service)

Prerequisites: `python3`, `git`, `gpg`, `gh`, GNU `make`, `gcc` with OpenMP,
`ionice` (util-linux), and the pinned model on local disk. Nothing else is
installed.

Copy the tool, key and units from a checkout of a signed tag (verify it first
with `git verify-tag`):

```sh
install -d -m 700 ~/.local/share/jev-bush-release-gate ~/.config/jev-bush-release-gate
install -d ~/.config/systemd/user
install -m 644 tools/release_gate.py ~/.local/share/jev-bush-release-gate/
install -m 644 deploy/release-gate/README.md ~/.local/share/jev-bush-release-gate/
install -m 644 deploy/release-gate/maintainer.asc ~/.config/jev-bush-release-gate/
install -m 600 deploy/release-gate/release-gate.example.json \
  ~/.config/jev-bush-release-gate/config.json
install -m 644 deploy/release-gate/jev-bush-release-gate.service \
  deploy/release-gate/jev-bush-release-gate.timer ~/.config/systemd/user/
gpg --show-keys --with-fingerprint ~/.config/jev-bush-release-gate/maintainer.asc
```

The fingerprint printed must be `3D44 1DD7 D597 20F4 9CEC 8E34 F0F8 DBD2 0684 4EC1`.
Edit `config.json`: `model`, `dataset`, `threads`, the `load` thresholds and
`ignore_tags`. The field reference is at the top of `tools/release_gate.py`.
For GPU steps, add `"gpu": {"uuid": "GPU-…"}` with the reserved card's UUID
(`nvidia-smi -L`); without it the gate is CPU only, as before.
`ignore_tags` keeps `v0.4.0` out, because that release's receipts were made by
hand under date names. Remove it to gate `v0.4.0` too.

Create the token on GitHub under Settings → Developer settings → Fine-grained
tokens:

- resource owner `artalis-io`;
- repository access *Only select repositories*: `artalis-io/jev-bush`;
- repository permissions *Contents: Read and write* (Metadata: Read is added
  automatically), and nothing else;
- an expiry date you will notice.

Store the token without echoing it or leaving it in shell history:

```sh
umask 077
read -rs token && printf '%s\n' "$token" > ~/.config/jev-bush-release-gate/token; unset token
chmod 600 ~/.config/jev-bush-release-gate/token
```

The tool refuses a token file that is not a regular file owned by you with mode
0600.

Dry run, then enable:

```sh
python3 ~/.local/share/jev-bush-release-gate/release_gate.py --plan \
  --config ~/.config/jev-bush-release-gate/config.json
systemctl --user daemon-reload
systemctl --user enable --now jev-bush-release-gate.timer
sudo loginctl enable-linger "$USER"   # user timers run without a login session
```

`--plan` lists the releases, verifies the candidates' signatures, checks the
inputs and the load, and prints the steps. It builds nothing and uploads
nothing.

## Test with a signed pre-release tag

This is the acceptance test of §4:

```sh
git tag -s v0.5.0-rc1 -m 'Jev Bush 0.5.0 release candidate 1'
git push origin v0.5.0-rc1
gh release create v0.5.0-rc1 --prerelease --verify-tag \
  --title 'Jev Bush 0.5.0-rc1' --notes 'Release gate test.'
```

On the next tick (or `systemctl --user start jev-bush-release-gate.service`),
the release gains `model-release-v0.5.0-rc1.{json,md}` and
`http-qualification-v0.5.0-rc1.{json,md}`. Two quick negative checks: an
unsigned `git tag -a` pre-release, and a lightweight one. Both must show
`REFUSED` in the journal and get no assets.

## Logs and state

```sh
systemctl --user list-timers jev-bush-release-gate.timer
journalctl --user -u jev-bush-release-gate.service -n 200
ls ~/.local/state/jev-bush-release-gate/runs/          # TAG-STAMP/{logs,receipts,src}
cat ~/.local/state/jev-bush-release-gate/state/TAG.json  # attempts, deferrals, upload state
```

`state/TAG.refused.json` records why a tag was refused. The last `keep_runs`
run directories are kept.

To rerun a tag, delete its gate assets. The next tick runs it again:

```sh
for f in model-release-TAG.json model-release-TAG.md \
         http-qualification-TAG.json http-qualification-TAG.md; do
  gh release delete-asset TAG "$f" --yes
done
```

`--tag TAG --once` runs one tag immediately. The tag is still verified and the
load still checked, and `ignore_tags` does not apply.

## Update, key rotation, uninstall

To update, copy `tools/release_gate.py` from a newer signed tag. To rotate the
maintainer key, replace `maintainer.asc` and `allowed_fingerprints` together.
The gate refuses a key file that holds a key not listed there. The tool
rebuilds its GnuPG home on every tick. When the token expires, replace the
token file.

Uninstall:

```sh
systemctl --user disable --now jev-bush-release-gate.timer
rm ~/.config/systemd/user/jev-bush-release-gate.{service,timer}
systemctl --user daemon-reload
rm -rf ~/.local/share/jev-bush-release-gate ~/.config/jev-bush-release-gate \
  ~/.local/state/jev-bush-release-gate
```

Then revoke the token on GitHub. Linger can stay enabled if other user
services rely on it; otherwise run `sudo loginctl disable-linger "$USER"`.
