# Jev Bush — Claude Code

Read and follow [AGENTS.md](AGENTS.md). It is the shared engineering contract and
source of truth for architecture, naming, numerical policy and testing.

Start by checking the working tree and current branch. Preserve existing work.
Inspect the actual headers, modules and build rules before editing.
Keep changes focused and explain the behavior, validation and remaining limits.

- Public namespace: `jb_` / `JB_`; project: Jev Bush / `jev-bush`; library `libjb`.
- Edit `src/` and `cli/`, then regenerate `dist/`; never hand-edit the amalgamation.
- Strict scalar results are canonical; NEON, exact AVX-512 and strict CUDA must
  match them bit for bit. Never change probabilities as a side effect.
- Use injected allocators, checked arithmetic and error frames; nothing inside an
  OpenMP region may fail or allocate.
- Follow the [roadmap](docs/roadmap.md) phases; components copied from Inkleberry
  Finn are recorded in `docs/design/shared-serving-components.md`.
- Run the relevant checks in AGENTS.md; distinguish CPU self-tests from
  model-backed golden and invariance checks.
- No checkpoints, credentials, generated binaries or bulk results in Git.

No model download, benchmark run or deployment is implied by a source-code
maintenance request.
