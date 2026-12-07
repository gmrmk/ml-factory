---
name: train-factory
description: Runs an autonomous ML training factory, a loop of spec, build, dispatch to Colab through a synced Google Drive folder, and review, with a hard cap of three training rounds and a VRAM gate before every GPU dispatch. Jobs train on a Colab T4, or on a Colab CPU runtime when the goal asks for CPU training. Use when the user types /train-factory with a training goal, asks to train or tune a model on Colab from a machine that has no GPU, or asks to resume a factory run. Not for local CPU training, for running one script once, or for editing model code outside a factory round.
argument-hint: "<training goal with a measurable target> | resume <run_id>"
---

# Train Factory

## Overview

One run takes a training goal with a measurable pass mark and drives it through at most three
training rounds on Colab: on a T4, or on a runtime with no GPU when the goal asks for CPU training.
Three agents do the thinking (spec, builder, reviewer), one script does the dispatch, and one file,
`FACTORY_STATE.md`, carries all state between them. You, the session that loaded this skill, are the
orchestrator: you launch the agents, run the dispatcher, record its results and verify every
hand-over. You never write a spec, a job or a verdict yourself.

Two limits are enforced by `scripts/dispatch_colab.py`, not by this text. The fourth dispatch of a
run exits 4, whatever the state file says. A GPU job whose declared peak VRAM is missing,
unparseable or above 11930 MiB exits 3 and is never pushed. A CPU job has no such gate and cannot
reach a GPU: a runner serves only the jobs that match its runtime.

Training happens on Colab and nowhere else. `scripts/colab_runner.py` refuses every job outside a
Colab VM, and you never run a job's training command on this machine.

The project tree is read only for the whole run. Each round trains a snapshot of it, and every
change a spec asks for is made inside that snapshot.

## When to Use

- The user types `/train-factory <goal>`, or `/train-factory resume <run_id>`.
- The user asks to train or tune a model on Colab from this machine, which has no GPU.

Do not use it for local CPU training, for one run of one script, or to edit model code directly.

## Files

`SKILL` below is this skill's folder, `${CLAUDE_SKILL_DIR}`.

| Path under `SKILL` | Read it when |
| --- | --- |
| `references/factory-state.md` | before you create, edit or check a state file |
| `references/job-contract.md` | before the first dispatch, and to act on an exit code |
| `agents/spec.md`, `agents/builder.md`, `agents/reviewer.md` | not by you; each agent reads its own contract |
| `templates/FACTORY_STATE.md` | you copy it to start a run |
| `scripts/dispatch_colab.py` | you run it; `-h` prints the interface |
| `scripts/colab_runner.py` | the Colab side; the dispatcher copies it to Drive |
| `scripts/test_dispatch_colab.py` | the preflight check |

## Core Process

### 0. Read the invocation

- No argument: print the two usage lines below and stop. Create nothing and launch nothing.
- `resume <run_id>`: open `PROJECT/.factory/<run_id>/FACTORY_STATE.md` and continue at step 3.
- Anything else is the goal of a new run.

```
/train-factory <training goal with a measurable target>
/train-factory resume <run_id>
```

### 1. Preflight, which writes nothing

`PROJECT` is the folder that contains the `.claude` folder this skill lives in. Run the scripts
with `python`, never `python3`; they need only the standard library.

1. Run `python "SKILL/scripts/test_dispatch_colab.py"`. It must end with `OK`. Otherwise stop.
2. Find the Drive folder, `DRIVE` below: the `FACTORY_DRIVE_DIR` variable, or else ask the user
   once. The folder must already exist. Never guess a path, and never create a folder on Drive
   unasked. Pass it to every dispatch with `--drive-dir`: a variable does not last between commands.
3. Find the pass mark: the goal must hold at least one line of the form
   `<metric> <comparator> <number>`. When it does not, ask the user once. Never invent a pass mark.

### 2. Start the run

1. Choose `run_id` as `<YYYYMMDD-HHMM>-<short-slug>` and keep it for the whole run.
   `RUN` is `PROJECT/.factory/<run_id>`.
2. Create `RUN/jobs`. When `PROJECT/.factory/.gitignore` is absent, write it with the single line
   `*`, which keeps snapshots out of git.
3. Copy `SKILL/templates/FACTORY_STATE.md` to `RUN/FACTORY_STATE.md` and fill in `## Goal`. Write
   `device: cpu` only when the goal asks in words for training on CPU; otherwise `device: gpu`.

### 3. Loop on the next action

Read the one line under `## Next action` and act on it. Repeat until it is `DONE` or `BLOCKED`.

**`SPEC`, `BUILD`, `REVIEW`: an agent's turn** (the spec, builder or reviewer agent)

1. Copy `RUN/FACTORY_STATE.md` to `RUN/state.before.md`.
2. Launch one `general-purpose` agent with exactly this prompt: "You are the <role> agent of an ML
   training factory run. Your contract is the file SKILL/agents/<role>.md. Read it in full and
   follow it exactly. The shared state file is RUN/FACTORY_STATE.md." Use absolute paths. Give it
   nothing else, and never the Drive folder. Wait until it has finished before the next step; when
   agents run in the background, that is its completion notice.
3. Verify the hand-over with `git diff --no-index RUN/state.before.md RUN/FACTORY_STATE.md`. Only
   that role's section and `## Next action` may differ, and the new line must be one that role may
   write. When anything else changed, restore the copy and relaunch once, quoting the violation.
   After a second violation set `BLOCKED: <role> broke its contract`.
4. After a builder turn that ends in `SPEC`, add 1 to `refusals_this_round`.
5. After a reviewer turn that ends in `SPEC`: when `round` is 3, set `DONE`; otherwise add 1 to
   `round` and reset `refusals_this_round` to 0.

**`DISPATCH`: your turn** (`JOB` is `job_dir` in `## Job manifest`)

1. Dry run:
   `python "SKILL/scripts/dispatch_colab.py" dispatch --job "JOB" --run-id <run_id> --drive-dir "DRIVE" --dry-run`.
   Its output names the job's `device`. When that is not the `device` in `## Goal`, push nothing:
   append a `refused_bad_job` block with that reason, add 1 to `refusals_this_round` and set `BUILD`.
2. On exit 0, run the same command without `--dry-run` in the background (`run_in_background`), and
   wait for its completion notice. Never poll it and never sleep. A training round takes longer
   than a foreground command may run.
3. On the first dispatch of a run, show the user the Colab cell from `references/job-contract.md`,
   once, and name the runtime type it needs: T4 GPU, or CPU when `device` is `cpu`. Starting the
   Colab runner is the user's step. Drive the notebook in their browser only when they ask you to,
   and leave the Drive access prompt to them unless they hand you that too.
4. Act on the exit code:

| Exit | Do this |
| --- | --- |
| 0 or 6 | append a block to `## Metrics history`, then set `REVIEW` |
| 5 | when `runner.live` in the output is false, tell the user the Colab runner shows no heartbeat, quoting `message`. When `runner.gpu` is false for a `gpu` job or true for a `cpu` job, tell the user the runner is on the wrong runtime type, quoting `message`. Then run the identical command again: it collects the result and spends no round. After two timeouts in a row set `BLOCKED: no result from Colab` and quote the last `message` |
| 2 or 3 | append a block with the reason, add 1 to `refusals_this_round`, set `BUILD` |
| 4 | set `DONE` when a verdict exists, otherwise `BLOCKED: round cap` |
| 1 | set `BLOCKED: <the message>` |

An exit 2 that names the Drive folder or the run id, or that prints usage and no JSON, is a mistake
in your command and not in the job: fix the command and run it again, and count no refusal.

A refusal that would take `refusals_this_round` past 2 sets `BLOCKED: round <n> refused three times`
instead. This bound stops spec and builder from looping on a job that cannot pass.

**`DONE` or `BLOCKED`: stop and report.**

### 4. Report

- State the last verdict. For each round give the acceptance metrics, read by you from
  `JOB/outbox/metrics.json`, not from an agent's text.
- For an accepted round, name `job_dir`, the `changes_applied` list, and where the artifacts are:
  `<drive folder>/<run_id>/round-<n>/outbox/artifacts`.
- Separate what ran from what was only written, and name what stays unverified.
- Applying the accepted changes to `PROJECT` is the user's decision. Offer it; do it on a yes.

## Common Rationalizations

| Excuse | Reality |
| --- | --- |
| "The reviewer almost accepted, so one more round under a new run id is fair." | The cap is three rounds per goal. The script counts per run id only because it cannot see intent. A new run id for the same goal is a fourth round. Stop and report `REJECT`. |
| "The estimate is just over the budget; I will lower it a little." | The estimate is evidence. Lower the real peak (batch size, hidden size, precision) through a new spec and derive the number again. |
| "The dispatch timed out, so I will dispatch a slightly changed job." | A changed job is a new round. The identical command collects the late result at no cost. |
| "The agent said it finished, so the section is fine." | A reply is not state. Run the diff and read the section. |
| "Fixing the builder's manifest myself saves a loop." | Then nobody owns the job. Record the reason and set `BUILD`. |
| "Colab is silent, so I will train on the CPU here instead." | That is a different task with different results. Set `BLOCKED` and tell the user. |
| "Colab has no GPU free, so this round can run as a CPU job." | `device` is the user's choice and is frozen in `## Goal`. A CPU job skips the VRAM gate. Tell the user and wait. |
| "The goal has no number, so I will pick a reasonable threshold." | A pass mark you invent is one you can meet. Ask the user once. |

## Red Flags

- You are about to edit a spec, a manifest, a verdict, or a file under `code/`.
- A second run id is being considered for a goal that already used its rounds.
- `est_peak_vram_mib` changed while `estimate_basis` did not.
- The real dispatch is about to run in the foreground, or a timeout is about to be answered with a
  changed job.
- The Drive folder appears in an agent's prompt, or an agent ran `dispatch`.
- `acceptance` or `device` in `## Goal` differs from what the run started with.
- A manifest says `"device": "cpu"` while `## Goal` says `gpu`.

## Verification

- [ ] Preflight: the check ends with `OK`, and the dry run prints `"outcome": "dry_run_ok"` with
      the `device` that `## Goal` names.
- [ ] Every agent turn: the diff touches only that role's section and `## Next action`, and the new
      line is in that role's allowed set (`references/factory-state.md`).
- [ ] Every round: the dispatcher's exit code, and `job_id` in the copied `JOB/outbox/metrics.json`
      equal to `<run_id>/round-<n>`. One signal alone does not count.
- [ ] `round` in `## Round` equals `rounds_used` in the dispatcher's output.
- [ ] Before reporting `ACCEPT`: you opened `JOB/outbox/metrics.json` and checked every acceptance
      line against its numbers, independently of the reviewer's text.
- [ ] The report separates what ran from what was written and names what is unverified. When the
      run stopped early, it says `BLOCKED:` with the reason; done is the outcome, not the effort.
