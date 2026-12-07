# FACTORY_STATE.md: the shared state file

One file per factory run, at `<project>/.factory/<run_id>/FACTORY_STATE.md`. It is the only channel
between the orchestrator and the three agents: an agent learns everything about the run from this
file and reports everything by writing its own section. An agent's chat reply carries no state.

The file has exactly seven `##` sections, in the order below. Each section has one owner. Nobody
adds, removes, renames or reorders sections. Start a run from `templates/FACTORY_STATE.md`.

## Sections and owners

| Section | Owner | Lifetime | Other readers |
| --- | --- | --- | --- |
| `## Goal` | orchestrator | written once, then frozen | everyone |
| `## Round` | orchestrator | updated between rounds | everyone |
| `## Current spec` | spec agent | replaced whole each round | builder, reviewer |
| `## Job manifest` | builder agent | replaced whole each round | reviewer, orchestrator |
| `## Reviewer verdict` | reviewer agent | replaced whole each round | spec agent, orchestrator |
| `## Metrics history` | orchestrator | append only | everyone |
| `## Next action` | whoever just finished | exactly one line | orchestrator |

An owner replaces its section body and nothing else. The one exception is `## Next action`, which the
actor that just finished sets to hand over the turn.

## Section contents

`## Goal` holds six keys. `acceptance` is the frozen pass mark: no agent may loosen, reinterpret or
replace it in a later round. Each acceptance line compares one numeric value in the job's metrics
file with a number. A dotted key such as `validation.f1` names a value nested in that file. A
true or false value cannot be a pass mark: the job writes a number instead, for example a margin.

`device` is frozen in the same way. It is `gpu` unless the user's goal asks in words for training
on CPU; then the orchestrator writes `cpu`. No agent chooses or changes it: a job on `cpu` skips
the VRAM gate, so the choice belongs to the user alone. A state file with no `device` line was
written before this key existed and is a `gpu` run.

```
goal: <the user's request, verbatim>
acceptance:
- <metric key in the job's metrics file> <one of >=, >, <=, <> <number>
device: <gpu or cpu>
project_root: <absolute path of the project the snapshot is taken from>
run_dir: <absolute path of this run's folder>
run_id: <id>
```

`## Round` holds two counters. `round` counts training rounds and mirrors the dispatcher's ledger,
which is the authority. `refusals_this_round` counts jobs the dispatcher refused before pushing.

```
round: <1, 2 or 3> of 3
refusals_this_round: <0, 1 or 2> of 2
```

`## Current spec` is the complete plan for this round, never a patch on an earlier spec.

```
round: <n>
objective: <one sentence: what this round tries, and what in the last verdict or history motivates it>
changes: <each change against the baseline at project_root: file, setting, new value; or "none">
command: <the training command, run from the snapshot root>
metrics_file: <the JSON file the command writes, relative to the snapshot root>
artifacts: <files to bring back, relative to the snapshot root; or "none">
expected: <the value each acceptance metric should reach, and why that is plausible>
vram_inputs: <what drives GPU memory: parameter count, batch size, graph or input size, precision; "none" on cpu>
risks: <what could make this round fail or mislead>
```

`## Job manifest` is the builder's hand-over note. The file `manifest.json` in `job_dir` is the
authority for the dispatcher; this section must agree with it.

```
round: <n>
job_dir: <absolute path of run_dir/jobs/round-n>
command: <as in manifest.json>
metrics_file: <as in manifest.json>
est_peak_vram_mib: <as in manifest.json; "none" on cpu, where the manifest carries "device": "cpu" instead>
estimate_basis: <the measurement or the arithmetic behind the estimate; "none" on cpu>
changes_applied: <each spec change, with the file edited inside job_dir/code>
local_check: <the static checks run in job_dir/code (compile, --help, import), their exit codes and what they showed>
check: <the outcome line of "dispatch_colab.py check">
```

`## Reviewer verdict` judges the round that just ran.

```
round: <n>
verdict: <ACCEPT, REVISE or REJECT>
evidence: <for each acceptance line: the observed value, the file it was read from, pass or fail>
findings: <problems seen in the metrics, the log or the code changes; or "none">
vram: <declared estimate against the measured peak; "none" on cpu>
requests: <for REVISE: the concrete changes the next spec must make; otherwise "none">
```

`## Metrics history` gains one block per dispatch attempt, oldest first. Earlier blocks are never
edited. A refused job gets a block too, so the builder can read why.

```
### round <n>: <ok, remote_failed, timeout, refused_vram, refused_bad_job or refused_round_cap>
- dispatch_exit: <exit code of dispatch_colab.py>
- job_dir: <absolute path>
- status: <status in outbox/metrics.json, or "none">
- metrics: <the job's metrics as one line of JSON, or "none">
- peak_vram_mib: <measured> (declared <estimate>), or "none" on cpu
- reason: <the refusal or failure reason, or "none">
- evidence: <job_dir>/outbox/metrics.json and <job_dir>/outbox/train.log
```

`## Next action` holds exactly one line from this closed vocabulary.

| Line | Meaning | Who may write it |
| --- | --- | --- |
| `SPEC` | the spec agent writes the spec for the current round | orchestrator, reviewer, and the builder when a spec cannot be built inside the VRAM gate |
| `BUILD` | the builder prepares the job | spec agent, orchestrator |
| `DISPATCH` | the orchestrator runs the dispatcher | builder agent |
| `REVIEW` | the reviewer judges the round | orchestrator |
| `DONE` | the run is over; the last verdict is the result | reviewer, orchestrator |
| `BLOCKED: <reason>` | the run cannot continue without the user | anyone |

Anything else in that section, including two lines or an empty section, means `BLOCKED`.

## Files beside the state file

- `<run_dir>/jobs/round-<n>/` is the job folder: `manifest.json`, `code/`, and after the dispatch
  `outbox/`. Only the builder writes `manifest.json` and `code/`. Only the dispatcher writes `outbox/`.
- The ledger that enforces the round cap lives in the Drive folder, outside `run_dir`. No agent is
  given that path, and nothing in this state file can change what the ledger counts.
