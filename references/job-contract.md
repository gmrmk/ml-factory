# Job contract: manifest, VRAM gate, Drive layout, exit codes

`scripts/dispatch_colab.py` is the authority for everything here; `python dispatch_colab.py -h`
prints the short form. The scripts use the standard library only and hold no credentials.

## The job folder

A job is the folder `<run_dir>/jobs/round-<n>/`:

```
manifest.json   written by the builder
code/           the snapshot, created once by "dispatch_colab.py snapshot", then edited by the builder
outbox/         metrics.json and train.log, copied back by the dispatcher after the run
```

`manifest.json` is one JSON object:

| Key | Required | Meaning |
| --- | --- | --- |
| `command` | yes | Shell command the runner executes with the snapshot root as working directory. Chain setup and training in it, for example `pip install -q -r requirements.txt && python train.py --config config/nyc.yaml`. |
| `metrics_file` | yes | JSON file the command writes, relative to the snapshot root. The runner deletes any copy that shipped in the snapshot, so only a file written by this run counts. |
| `est_peak_vram_mib` | yes, for a GPU job | Declared peak GPU memory of the run in MiB, as `nvidia-smi` reports `memory.used`: CUDA context plus everything the framework reserves, not only live tensors. A JSON number. |
| `artifacts` | no | List of files to bring back, relative to the snapshot root, for example the best checkpoint. The Colab disk is discarded with the session, so anything not listed is lost. |
| `device` | no | `"cpu"` makes this a CPU job (see "CPU jobs" below). Absent or `"gpu"` is a GPU job. Any other value is refused (exit 2). |

`metrics_file` and `artifacts` must be relative paths that stay inside the snapshot.

## The VRAM gate

The dispatcher refuses a GPU job unless `est_peak_vram_mib` is a finite JSON number above 0 and at most
**11930 MiB**. A missing key, text such as `"6000"` or `"6 GB"`, `null`, `true`, `NaN` and `Infinity`
are all refusals (exit 3). The budget is a constant in the script; no flag or manifest field moves it.

- T4 figure: 14913 MiB. That is what a Colab Tesla T4 has free when idle, measured through this
  factory on 2026-12-07: `nvidia-smi` reported 15360 MiB total and 14913 MiB free, and torch
  reported 15637086208 bytes. The card is sold as 16 GB. The live check below stays the authority.
- Margin: 20 percent, which leaves about 3 GiB. The estimate is a forecast made on a machine with no
  GPU, framework allocators reserve more than the live tensors, attention over a large graph has
  short spikes, and an out-of-memory crash costs one of only three rounds.

The runner trains on Colab only: outside a Colab VM it refuses every job. On Colab it repeats the
gate on the real GPU before it starts a job: it reads free memory from
`nvidia-smi` and refuses unless the estimate fits in 80 percent of what is free. A GPU that no
longer answers at that point is a refusal. While the job runs the runner samples `memory.used` and
reports the highest value as `peak_vram_mib`: use that measurement for the next round's estimate.

## CPU jobs

A job whose manifest says `"device": "cpu"` trains on a Colab runtime that has no GPU. It names no
`est_peak_vram_mib` (naming one is refused, exit 2), and the VRAM gate does not apply to it.

The gate cannot be left this way, because a runner serves only the jobs that match its runtime. On
a runtime with a GPU it runs GPU jobs and leaves CPU jobs pending on Drive. On a runtime with no GPU
it runs CPU jobs and leaves GPU jobs pending. A job of the other kind is never refused, so it costs
nothing: it waits for a runner on the right runtime, and a waiting dispatcher says so. As a
backstop, a CPU job that reaches a runtime where a GPU answers is refused before it starts.

A CPU job is still Colab only. Its result carries `"device": "cpu"`, no `gpu` block and a
`peak_vram_mib` of 0.

## What a snapshot leaves out

`snapshot` and `dispatch` both skip: `.git`, `.venv`, `venv`, `node_modules`, `__pycache__`,
`.ipynb_checkpoints`, `.claude` and `.factory` at any depth; `cache`, `output` and `checkpoints` at
the snapshot root; files matching `.env*` and `*.pyc`. Env files never reach Drive. A snapshot above
200 MiB is refused (exit 2). A job that needs data must fetch it in its command.

## Drive layout

`FACTORY_DRIVE_DIR` (or `--drive-dir`) names a folder that already exists, for example
`G:\My Drive\ml-factory`. The dispatcher creates everything below it and never creates the folder.

```
<drive_dir>/colab_runner.py            copied in by the dispatcher
<drive_dir>/heartbeat.json             rewritten by the runner about once a minute
<drive_dir>/<run_id>/ledger.json       one entry per training round; the round cap is counted here
<drive_dir>/<run_id>/round-<n>/code.zip
<drive_dir>/<run_id>/round-<n>/manifest.json     written last; adds job_id, round, code_sha256
<drive_dir>/<run_id>/round-<n>/outbox/train.log
<drive_dir>/<run_id>/round-<n>/outbox/artifacts/...
<drive_dir>/<run_id>/round-<n>/outbox/metrics.json   written last by the runner
```

`outbox/metrics.json` always carries `job_id`, `device` and `status` (`ok`, `failed` or `refused`).
With `ok` it carries `metrics` (the content of the job's metrics file); otherwise `reason`. It also
carries `gpu`, `peak_vram_mib`, `est_peak_vram_mib`, `exit_code`, `artifacts`, `duration_s`,
`finished_at`. The dispatcher accepts a result only when `job_id` matches the round it pushed.

`heartbeat.json` says what the runner is doing: `updated_at`, `gpu` (whether its runtime has one),
`state` (`idle` or `running`) and, while a job runs, `job_id`, `elapsed_s`, `peak_vram_mib` and
`last_line`. A waiting dispatcher prints one line per new beat on standard error and calls the
runner live while the newest beat is younger than 300 seconds. When the live runner's runtime is
the wrong kind for the job, the line says that the job stays pending. A runner that has just
stopped still counts as live for up to five minutes, so each of those lines ends with the beat's
age. The heartbeat is a hint only: a missing, stale or unreadable one changes no exit code. The
file stays on Drive after the runner stops.

## Dispatcher exit codes

Standard output is one JSON object with `outcome` and `exit_code`. The round cap is 3 per run id.

| Exit | Outcome | Round spent | What the orchestrator does |
| --- | --- | --- | --- |
| 0 | `ok` | yes | record the metrics, set `REVIEW` |
| 6 | `remote_failed` | yes | record status and reason, set `REVIEW` |
| 5 | `timeout` | yes | run the identical command again; it collects and spends nothing. `runner` and `message` in the output say whether a runner is alive and what it is doing |
| 3 | `refused_vram` | no | record the reason, count a refusal, set `BUILD` |
| 2 | `refused_bad_job` | no | record the reason, count a refusal, set `BUILD` |
| 4 | `refused_round_cap` | no | stop the run; never switch to a new run id |
| 1 | `error` | unknown | set `BLOCKED` with the message |

A job is dispatched at most once: its identity is the job folder name plus a hash of the snapshot and
the manifest. Dispatching the same job again waits for, or returns, the result of its round.

## Starting the Colab side

The user does this once per Colab session, in a Colab notebook whose runtime type is T4 GPU for GPU
jobs, or CPU for CPU jobs:

```python
from google.colab import drive; drive.mount('/content/drive')
%run /content/drive/MyDrive/ml-factory/colab_runner.py --root /content/drive/MyDrive/ml-factory
```

Replace `ml-factory` with the Drive folder's name. The first mount asks for access to Drive. The
first line the runner prints says which kind of job its runtime serves. The runner keeps polling,
so one start serves every round of every run of that kind for as long as the Colab session lives.
Stop the cell and disconnect the runtime when the run is over: an idle runtime still uses compute
units.

When an agent drives the notebook in the user's browser, the consent page opens in a separate window
that the browser tool may not see, and the mount then fails after about two minutes with
`ValueError: mount failed`. Clicking `Connect to Google Drive` with Ctrl and Shift held opens that
page as a tab instead (observed seven times, in Chrome on 2026-12-07). The mount waits about two
minutes for the consent. Once it was given later than that: the cell failed with `mount failed`,
and running the cell again mounted without a second prompt.

## Limits

- Executed on a real Colab T4 on 2026-12-07: the start cell above, the Drive mount, the free-memory
  gate, a smoke job, one full factory round on a toy project, and four Stratum jobs (a 54 minute
  backtest and three rounds of a demo notebook run), each with its artifacts returned through
  Drive. One runner start served the four Stratum jobs in dispatch order. They were dispatched
  directly, with no agent in the loop.
- The agent loop drove one Stratum round on a T4 the same day, on a copy of the Stratum tree. The
  goal was six minutes of training on the seeded synthetic city with the pass mark
  `methods.stratum.auc >= 0.70`. The spec, builder and reviewer agents each changed only their own
  section of the state file. The job came back `ok` after 361 seconds with 0.7557 and a measured
  peak of 1079 MiB against 2500 declared, and the verdict was `ACCEPT` in round 1. The session that
  built this skill ran the orchestrator's steps by hand from `SKILL.md`: `/train-factory` typed in a
  fresh session has not been run.
- The heartbeat ran there the same day with three smoke jobs. Each beat reached the synced folder
  12 to 19 seconds after the runner wrote it. The dispatcher told four cases apart: no runner, an
  idle runner, its own job running, and a runner busy with another job. A fourth dispatch in that
  run was refused at the round cap (exit 4) and wrote nothing to Drive.
- CPU jobs ran on a real Colab CPU runtime the same day (torch 2.14.1+cpu, 2 CPUs, no GPU). One
  CPU smoke job trained for 111 seconds and came back `ok` with `"device": "cpu"`. A GPU job pushed
  to that runner stayed pending, both while the runner was busy and for two minutes while it was
  idle, and the dispatcher named the wrong runtime each time.
- The runner as changed for CPU jobs then ran on a T4. A GPU smoke job came back `ok` with a
  measured peak of 1145 MiB against 2200 declared. A CPU job pushed to that runner stayed pending
  while it was busy and while it was idle. The loop never hands a CPU job to a runtime with a GPU,
  so the refusal behind it was reached by calling `process_job` on that job directly in the
  notebook: the result was `refused`, the job's command never started, and the dispatcher
  collected exit 6.
- A second CPU runtime start that day (12.67 GB of RAM, High-RAM off) served three jobs in
  dispatch order. A CPU job that trained for 900 seconds came back `ok`. While it ran, the waiting
  dispatcher printed one line for each of 16 beats, a minute apart and 16 to 27 seconds old, and
  never reported a missing heartbeat. One full factory round on a toy project ran with
  `device: cpu`: the spec, builder and reviewer agents each took the device from `## Goal`, the
  manifest carried `"device": "cpu"` and no estimate, the job came back `ok` in 8 seconds, and the
  verdict was `ACCEPT`.
- `peak_vram_mib` is the highest of samples taken every 5 seconds, so a shorter spike can be missed.
- Nothing stops a hung training command. Observed on 2026-12-07 with a job that printed one line
  and went silent: the runner kept writing a `running` beat every minute with the same `last_line`,
  the dispatcher exited 5 at its timeout and named the running job and that line, and the identical
  command exited 5 again without spending a round. Interrupting the cell ended the job's process.
  Such a job has no result, so it starts again when the cell runs again, and because the runner
  serves one job at a time in dispatch order it holds up every job behind it. To clear it, remove
  its round folder from Drive (`<drive_dir>/<run_id>/round-<n>`); the removal reached the Colab
  mount within about half a minute.
- Interrupting the cell stops the heartbeat with the runner. The last `running` beat stays on
  Drive, so a dispatcher still reports that job as running until the beat is 300 seconds old. Until
  2026-12-07 a thread of the runner survived the interrupt and went on writing `running` beats for
  the interrupted job (seen for more than three minutes, until the session was restarted). The
  runner now stops that thread, and this was checked on Colab the same day.
- A job can take the notebook kernel down, and nothing counts attempts. Observed on 2026-12-07 with
  a job that killed the kernel process: Colab showed `Your session crashed for an unknown reason`
  and restarted the session by itself, with Drive still mounted. No result reached Drive and the
  heartbeat stayed at its first `running` beat. The waiting dispatcher reported the job as running,
  then, once that beat was 300 seconds old, `no runner heartbeat in the last 300 s`, and it exited
  5 at its timeout. When the cell ran again, the runner started the same job and the session
  crashed again. When a restart of the cell is followed by another dead heartbeat on the same job,
  the job is the cause: remove its round folder from Drive before the cell runs again.
- Sync between Colab and the desktop takes from seconds to minutes; the dispatcher polls through it.
- A job pushed while no runner is alive waits on Drive. The dispatcher exits 5 at its timeout with
  a `message` that names the missing heartbeat, and the identical command collects the result once
  the cell runs again. A job that was interrupted mid-run has no result, so the runner starts it
  again; that spends no extra round. Observed on 2026-12-07: a job waited on Drive for more than
  five hours, then ran and was collected.
- While a job runs, Drive shows only the heartbeat. The runner writes `train.log`, the artifacts and
  `metrics.json` when the job ends. The dispatcher copies `metrics.json` and `train.log` back;
  artifacts stay on Drive under `outbox/artifacts`.
- Colab can refuse a GPU. On 2026-12-07 three starts in a row answered `No backend with GPU
  available`, and a fourth, about six minutes after the first, got a T4. A later start that day
  was refused once and got a T4 a minute later. A runner started on the runtime with no
  accelerator that Colab offers instead leaves every GPU job pending.
- Nothing checks RAM for a CPU job. Observed on 2026-12-07, once on each of two CPU runtimes. With
  12.67 GB of RAM (High-RAM off), a job that took memory in 256 MiB steps was killed when it held
  11264 MiB. With 50.99 GB (High-RAM on), a job that took 1024 MiB steps was killed after it held
  50176 MiB. Both results were `failed` with exit code 137, after 94 and 66 seconds, the round was
  spent (exit 6), and the runner kept running.
- Reported by the session that dispatched the Stratum jobs on 2026-12-07, not seen in the tab that
  started the runner: a Colab tab showed "Runtime disconnected ... due to inactivity" while the
  kernel kept running and finished three more jobs. Judge a run by what reaches Drive.
- Reported by the same session: a job that fetched its map data live ran into its own 25 minute
  limit with 27 of 30 tiles, and the backtest ran because prepared data was staged inside the job's
  `code/` folder. The agent contracts still tell the spec agent to fetch in the command; no agent
  run has used staged data.
