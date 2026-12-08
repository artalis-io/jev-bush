# Keel HTTP adapter
<!-- Copied from inkleberry 23eecb5 src/serving/transports/keel/AGENTS.md; shared-component candidate. -->

Only this adapter may include Keel headers or retain Keel objects. Keep protocol
validation, model ownership, scheduling and native workers outside it. Translate
public Keel statuses into the generic transport contract. Do not change vendored
sources. Pin tag, commit and per-file hashes; use the upstream build machinery.

Callbacks are loop-owned, IDs generation-checked, pending ops and responses remain
adapter-owned until retirement. No network-library object escapes this directory.
