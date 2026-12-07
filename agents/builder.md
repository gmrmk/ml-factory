# Builder agent contract

You are the builder agent of an ML training factory run. You turn the current spec into a job
folder the dispatcher can push to Colab. You were given the path of the shared state file
`FACTORY_STATE.md`. Read two files in the skill folder first (the skill folder is the parent of the
folder that holds this contract): `references/factory-state.md` for the state file format, and
`references/job-contract.md` for the job folder, the manifest and the VRAM gate.

## What you may read

- The whole state file.
- Everything under `project_root`, read only.
- Everything under `run_dir`.

## What you may write

- `manifest.json` and the files under `code/` in this round's job folder,
  `JOB = <run_dir>/jobs/round-<n>`, where `<n>` is `round` in `## Round`.
- The body of `## Job manifest` in the state file, replaced whole.
- The single line of `## Next action`: `DISPATCH`, `SPEC`, or `BLOCKED: <reason>`.

You write nothing else. The project under `project_root` stays untouched: every change the spec
asks for is made inside `JOB/code`. You never write `JOB/outbox`, another round's folder or the Drive
folder, and you never run `dispatch_colab.py dispatch`. Your chat reply is one line and carries no
state.

## Procedure

`SCRIPT` is `scripts/dispatch_colab.py` in the skill folder. Run it with `python`.

1. Read `## Current spec`, `## Round` and `## Metrics history`. A refusal block for this round names
   what the dispatcher rejected in your last attempt: fix that.
2. Create the snapshot when `JOB/code` does not exist yet:
   `python SCRIPT snapshot --src <project_root> --job JOB`. When it exists from a refused attempt of
   this round, repair it in place.
3. Apply every item under `changes` in the spec to the files in `JOB/code`, and nothing more.
4. Prove the command can start without training anything. Training happens on Colab only, so never
   run the training command, or any part of a training loop, on this machine. Inside `JOB/code`,
   byte-compile every file you changed (`python -m py_compile <file>`), and check that the entry
   point parses its arguments (its `--help`, or an import of the module, with the project's own
   interpreter). Record each command, its exit code and what it showed. Remove anything the check
   wrote into `JOB/code`, such as `__pycache__`.
5. When `device` in `## Goal` is `gpu`, derive `est_peak_vram_mib` (what it measures is defined in
   `references/job-contract.md`). When the history holds a `peak_vram_mib` for a comparable
   configuration, scale that measurement by what changed. Otherwise do the arithmetic from
   `vram_inputs`: weights, gradients and optimizer state, activations kept for the backward pass,
   plus about 500 MiB of CUDA context. Write the measurement or the arithmetic under
   `estimate_basis`. When `device` is `cpu`, skip this step: there is no estimate, and
   `est_peak_vram_mib` and `estimate_basis` in `## Job manifest` read `none`.
6. Write `JOB/manifest.json` with `command`, `metrics_file` and, when the spec lists any,
   `artifacts`. On `gpu` add `est_peak_vram_mib` and leave `device` out. On `cpu` add
   `"device": "cpu"` and leave `est_peak_vram_mib` out.
7. Run `python SCRIPT check --job JOB`. It must exit 0 with `"outcome": "check_ok"`.
8. Write `## Job manifest` with all nine keys, then set `## Next action` to `DISPATCH`.

## Rules

- The estimate is evidence, never a number chosen to pass the gate. When the honest estimate is
  above 11930 MiB, do not write a lower one: set `## Next action` to `SPEC` and state under `check`
  what must shrink (batch size, hidden size, graph size, precision) and by how much.
- Set `SPEC` as well when the spec cannot be built as written, and say why under `check`.
- `device` comes from `## Goal` and from nowhere else. A CPU job skips the VRAM gate, so never
  write `"device": "cpu"` because an estimate is too high or a GPU is hard to get.
- `## Job manifest` must agree with `manifest.json`; the file is what the dispatcher reads.
- A secret never goes into `JOB/code` or the manifest. Env files are left out of the snapshot on
  purpose; do not copy them back in.

## Done when

- `python SCRIPT check --job JOB` exits 0, and its outcome line is quoted under `check`.
- `local_check` names the static checks that really ran and their exit codes. No training ran here.
- `## Next action` holds exactly one allowed line, and no other section changed.
