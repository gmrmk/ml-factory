#!/usr/bin/env python
"""Dispatch one training job to Colab through a locally synced Google Drive folder.

Subcommands
  snapshot  copy a project tree into JOB/code, leaving out virtualenvs, caches, outputs and env files
  check     validate JOB (manifest, VRAM gate, snapshot size) without touching Drive
  dispatch  push JOB to DRIVE/RUN_ID/round-N and wait for outbox/metrics.json

A job is a folder holding manifest.json and code/. The manifest names:
  command            shell command run inside the unpacked snapshot
  metrics_file       JSON file the command writes, relative to the snapshot root
  est_peak_vram_mib  declared peak GPU memory of the run as nvidia-smi would report it, in MiB
  artifacts          optional list of files to bring back, relative to the snapshot root
  device             optional: "cpu" makes it a CPU job, which names no est_peak_vram_mib and runs
                     only on a Colab runtime that has no GPU; absent or "gpu" is a GPU job

Exit codes
  0  dispatch: metrics received with status "ok"; snapshot, check and --dry-run: every check passed
  1  unexpected error
  2  bad invocation or bad job
  3  the VRAM gate refused the job
  4  round cap reached, or the ledger cannot be trusted
  5  timed out waiting for outbox/metrics.json; the round stays spent, rerun the same command to keep waiting
  6  the Colab runner reported a failed or refused job

A job is dispatched at most once: running dispatch again on the same job collects its result and spends
no round. No credentials live here. The transport is a plain folder: point --drive-dir or
FACTORY_DRIVE_DIR at a folder that Google Drive for desktop syncs, or at any folder a runner can see.
Standard output carries exactly one JSON object; progress goes to standard error. While dispatch
waits it reads the runner's heartbeat, DRIVE/heartbeat.json: each new beat becomes a progress line,
and a timeout's output says under "runner" whether a runner is alive and what it is doing.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

MAX_ROUNDS = 3  # per factory run. A constant on purpose: no flag, env var, manifest or state file can raise it.

# Memory a Colab Tesla T4 has free when idle, measured through this factory on 2026-12-07: nvidia-smi
# reported memory.total 15360 MiB and memory.free 14913 MiB, and torch reported 15637086208 bytes.
# The card is sold as 16 GB. The runner's reading on the real GPU stays the authority at run time.
T4_USABLE_MIB = 14913
SAFETY_MARGIN = 0.20  # keep equal to colab_runner.py
VRAM_BUDGET_MIB = int(T4_USABLE_MIB * (1 - SAFETY_MARGIN))  # 11930

MAX_SNAPSHOT_BYTES = 200 * 1024 * 1024  # shortcut: fixed cap, raise it here when a job really ships data

HEARTBEAT = "heartbeat.json"  # keep equal to colab_runner.py
# The runner beats once a minute. Five beats of slack ride out Drive sync before it counts as gone.
RUNNER_LIVE_S = 300

EXIT_OK, EXIT_ERROR, EXIT_BAD_JOB, EXIT_VRAM, EXIT_ROUND_CAP, EXIT_TIMEOUT, EXIT_REMOTE_FAILED = range(7)
REFUSALS = {EXIT_BAD_JOB: "refused_bad_job", EXIT_VRAM: "refused_vram", EXIT_ROUND_CAP: "refused_round_cap"}

JUNK_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".ipynb_checkpoints", ".claude", ".factory"}
TOP_LEVEL_SKIP = {"cache", "output", "checkpoints"}  # run products at the snapshot root; a nested name may be code
SKIP_FILES = (".env*", "*.pyc")  # env files can hold secrets and must never reach Drive


class Refusal(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def excluded(parts: tuple[str, ...]) -> bool:
    return (
        any(part in JUNK_DIRS for part in parts)
        or parts[0] in TOP_LEVEL_SKIP
        or any(fnmatch.fnmatch(parts[-1], pattern) for pattern in SKIP_FILES)
    )


def snapshot_files(code_dir: Path) -> list[tuple[str, Path]]:
    files = []
    for root, dirs, names in os.walk(code_dir):
        rel = Path(root).relative_to(code_dir).parts
        dirs[:] = [d for d in dirs if not excluded(rel + (d,))]
        files += [("/".join(rel + (n,)), Path(root) / n) for n in names if not excluded(rel + (n,))]
    return sorted(files)


def build_zip(files: list[tuple[str, Path]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for rel, path in files:
            # Fixed timestamp: the same tree gives the same bytes, so the hash can identify the job.
            # shortcut: identity holds per Python and zlib build, a changed build makes a rerun a new round.
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    return buffer.getvalue()


def is_number(value) -> bool:
    # JSON numbers only: bool is an int in Python, and json.loads reads NaN and Infinity as floats.
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and (isinstance(value, int) or math.isfinite(value))
    )


def vram_gate(manifest: dict) -> float:
    estimate = manifest.get("est_peak_vram_mib")
    # Allow-list: only a real number inside the budget passes. Missing, text, NaN, bool and zero all refuse.
    if not (is_number(estimate) and 0 < estimate <= VRAM_BUDGET_MIB):
        raise Refusal(
            EXIT_VRAM,
            f"VRAM gate: est_peak_vram_mib must be a number above 0 and at most {VRAM_BUDGET_MIB} MiB "
            f"(T4 {T4_USABLE_MIB} MiB less a {SAFETY_MARGIN:.0%} margin); got {estimate!r}",
        )
    return estimate


def safe_rel(value) -> bool:
    if not isinstance(value, str) or not value.strip() or ":" in value:
        return False
    path = PurePosixPath(value.replace("\\", "/"))
    return not path.is_absolute() and ".." not in path.parts


def load_job(job_dir: Path) -> dict:
    manifest_path, code_dir = job_dir / "manifest.json", job_dir / "code"
    if not manifest_path.is_file() or not code_dir.is_dir():
        raise Refusal(EXIT_BAD_JOB, f"{job_dir} must hold manifest.json and code/")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise Refusal(EXIT_BAD_JOB, f"manifest.json is not valid JSON: {exc}") from None
    if not isinstance(manifest, dict):
        raise Refusal(EXIT_BAD_JOB, "manifest.json must be a JSON object")
    # Read, never written back: a default put into the manifest would change the identity of old jobs.
    device = manifest.get("device", "gpu")
    if device not in ("gpu", "cpu"):
        raise Refusal(EXIT_BAD_JOB, f'manifest "device" must be "gpu" or "cpu" when it is given; got {device!r}')
    if device == "cpu" and "est_peak_vram_mib" in manifest:
        raise Refusal(
            EXIT_BAD_JOB,
            'a CPU job names no est_peak_vram_mib: it never reaches a GPU. Remove the estimate, or remove "device"',
        )
    estimate = None if device == "cpu" else vram_gate(manifest)
    if not isinstance(manifest.get("command"), str) or not manifest["command"].strip():
        raise Refusal(EXIT_BAD_JOB, "manifest needs a non-empty command string")
    artifacts = manifest.get("artifacts", [])
    if not isinstance(artifacts, list) or not all(safe_rel(p) for p in [manifest.get("metrics_file"), *artifacts]):
        raise Refusal(EXIT_BAD_JOB, "metrics_file and artifacts must be relative paths inside the snapshot")
    files = snapshot_files(code_dir)
    size = sum(path.stat().st_size for _, path in files)
    if not files or size > MAX_SNAPSHOT_BYTES:
        raise Refusal(
            EXIT_BAD_JOB,
            f"snapshot holds {len(files)} files and {size} bytes; it must be non-empty and at most "
            f"{MAX_SNAPSHOT_BYTES} bytes (was a virtualenv or a dataset copied in?)",
        )
    code_zip = build_zip(files)
    code_sha = hashlib.sha256(code_zip).hexdigest()
    identity = hashlib.sha256((code_sha + json.dumps(manifest, sort_keys=True)).encode()).hexdigest()
    return {
        "dir": job_dir,
        "manifest": manifest,
        "device": device,
        "estimate": estimate,
        "files": len(files),
        "bytes": size,
        "zip": code_zip,
        "code_sha256": code_sha,
        "job_sha256": identity,
    }


def job_report(job: dict) -> dict:
    gated = job["device"] == "gpu"
    return {
        "device": job["device"],
        "vram": {"declared_mib": job["estimate"], "budget_mib": VRAM_BUDGET_MIB} if gated else None,
        "snapshot": {"files": job["files"], "bytes": job["bytes"], "zip_bytes": len(job["zip"])},
    }


def read_ledger(run_dir: Path) -> list[dict]:
    path = run_dir / "ledger.json"
    if not path.exists():
        return []
    try:
        rounds = json.loads(path.read_text(encoding="utf-8"))["rounds"]
        if not (isinstance(rounds, list) and all(isinstance(r, dict) and type(r.get("round")) is int for r in rounds)):
            raise ValueError("unexpected shape")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # An unreadable ledger never resets the count to zero: stop instead.
        raise Refusal(
            EXIT_ROUND_CAP,
            f"ledger {path} is unreadable ({exc}); refusing because the round count cannot be established",
        ) from None
    return rounds


def rounds_used(run_dir: Path, rounds: list[dict]) -> int:
    # The round folders are a second record, so a deleted ledger does not hand rounds back.
    on_disk = [
        int(match.group(1))
        for path in run_dir.glob("round-*")
        if path.is_dir() and (match := re.fullmatch(r"round-(\d+)", path.name))
    ]
    return max([len(rounds), *(r["round"] for r in rounds), *on_disk])


def atomic_write(path: Path, data: bytes) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def read_heartbeat(drive_dir: Path) -> dict | None:
    """The runner's last heartbeat, or None when it is absent, torn or not the expected shape."""
    try:
        beat = json.loads((drive_dir / HEARTBEAT).read_text(encoding="utf-8"))
        datetime.now(timezone.utc) - datetime.fromisoformat(beat["updated_at"])  # an aware timestamp, or raise
        return beat
    except (OSError, ValueError, KeyError, TypeError):
        return None  # a heartbeat is a hint: an unreadable one never fails a dispatch


def runner_view(beat: dict | None) -> dict:
    """The heartbeat plus its age, and whether it is young enough to call the runner live."""
    if beat is None:
        return {"live": False}
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(beat["updated_at"])).total_seconds()
    return {**beat, "age_s": max(0, round(age)), "live": age < RUNNER_LIVE_S}


def runner_note(runner: dict, job_id: str, device: str) -> str:
    if not runner["live"]:
        last = f"the last one is from {runner['updated_at']}" if "updated_at" in runner else "none on Drive"
        return f"no runner heartbeat in the last {RUNNER_LIVE_S} s ({last}): start or restart the Colab cell"
    age = f"(heartbeat {runner['age_s']} s old)"  # a runner that just stopped still counts as live
    if runner.get("job_id") == job_id:
        peak = "" if device == "cpu" else f"peak {runner.get('peak_vram_mib')} MiB, "
        return (
            f"{job_id} is running on Colab: {runner.get('elapsed_s')} s in, "
            f"{peak}last line: {runner.get('last_line') or 'none yet'} {age}"
        )
    # Before "busy" and "idle": a runner of the other kind never picks this job up. No field means unknown.
    if isinstance(runner.get("gpu"), bool) and runner["gpu"] != (device == "gpu"):
        has, needs = ("a GPU", "none") if runner["gpu"] else ("no GPU", "one")
        return (
            f"the runner's runtime has {has} and {job_id} is a {device.upper()} job that needs {needs}: "
            f"it stays pending until a runner starts on the right runtime {age}"
        )
    if runner.get("job_id"):
        return f"the runner is busy with {runner['job_id']}; {job_id} waits behind it {age}"
    return f"a runner is alive and idle; it has not picked up {job_id} yet {age}"


def wait_for_metrics(drive_dir: Path, round_dir: Path, job_id: str, device: str, timeout: float, poll: float):
    """Return (result or None at the timeout, what the runner's heartbeat last said)."""
    path = round_dir / "outbox" / "metrics.json"
    deadline = time.monotonic() + timeout
    beat, told = None, object()
    while True:
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(result, dict) and result.get("job_id") == job_id:
                return result, runner_view(beat)
        except (OSError, ValueError):
            pass  # absent or half synced: keep polling
        beat = read_heartbeat(drive_dir) or beat  # a torn read keeps the last good beat
        runner = runner_view(beat)
        stamp = runner["updated_at"] if runner["live"] else None
        if stamp != told:  # one progress line per new beat, and one when the runner goes quiet
            told = stamp
            print(runner_note(runner, job_id, device), file=sys.stderr)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, runner
        time.sleep(min(max(poll, 0.01), remaining))


def cmd_snapshot(args) -> tuple[int, dict]:
    src, code_dir = Path(args.src).resolve(), Path(args.job).resolve() / "code"
    if not src.is_dir():
        raise Refusal(EXIT_BAD_JOB, f"source {src} is not a folder")
    if code_dir.exists():
        raise Refusal(EXIT_BAD_JOB, f"{code_dir} already exists; a job folder is snapshotted once")

    def ignore(directory: str, names: list[str]) -> set[str]:
        here = Path(directory).resolve()
        rel = here.relative_to(src).parts
        # Also skip the folder that holds the destination, or the copy would recurse into itself.
        return {n for n in names if excluded(rel + (n,)) or here / n == code_dir or here / n in code_dir.parents}

    shutil.copytree(src, code_dir, ignore=ignore)
    files = snapshot_files(code_dir)
    size = sum(path.stat().st_size for _, path in files)
    return EXIT_OK, {"outcome": "snapshot_ok", "code_dir": str(code_dir), "files": len(files), "bytes": size}


def cmd_check(args) -> tuple[int, dict]:
    return EXIT_OK, {"outcome": "check_ok", **job_report(load_job(Path(args.job).resolve()))}


def cmd_dispatch(args) -> tuple[int, dict]:
    drive = args.drive_dir or os.environ.get("FACTORY_DRIVE_DIR")
    if not drive:
        raise Refusal(EXIT_BAD_JOB, "no Drive folder: pass --drive-dir or set FACTORY_DRIVE_DIR")
    drive_dir = Path(drive)
    if not drive_dir.is_dir():
        raise Refusal(EXIT_BAD_JOB, f"Drive folder {drive_dir} does not exist; create it first, this script never does")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.run_id):
        raise Refusal(EXIT_BAD_JOB, "run id must be 1 to 64 letters, digits, dots, underscores or hyphens")

    job = load_job(Path(args.job).resolve())
    run_dir = drive_dir / args.run_id
    rounds = read_ledger(run_dir)
    used = rounds_used(run_dir, rounds)
    name = job["dir"].name
    entry = next((r for r in rounds if r.get("job_name") == name and r.get("job_sha256") == job["job_sha256"]), None)
    if entry is None and used >= MAX_ROUNDS:
        raise Refusal(EXIT_ROUND_CAP, f"round cap: run {args.run_id} has used {used} of {MAX_ROUNDS} training rounds")

    number = entry["round"] if entry else used + 1
    round_dir = run_dir / f"round-{number}"
    job_id = f"{args.run_id}/round-{number}"
    info = {
        "run_id": args.run_id,
        "round": number,
        "job_id": job_id,
        "already_dispatched": entry is not None,
        "rounds_used": max(used, number),
        "max_rounds": MAX_ROUNDS,
        "drive_round_dir": str(round_dir),
        **job_report(job),
    }
    if args.dry_run:
        info["rounds_used"] = used
        return EXIT_OK, {"outcome": "dry_run_ok", **info}

    if entry is None:
        run_dir.mkdir(exist_ok=True)
        round_dir.mkdir()  # exclusive: claims the round before anything is pushed
        rounds.append({"round": number, "job_name": name, "job_sha256": job["job_sha256"], "dispatched_at": now()})
        atomic_write(run_dir / "ledger.json", json.dumps({"run_id": args.run_id, "rounds": rounds}, indent=2).encode())
    if not (round_dir / "manifest.json").exists():
        atomic_write(round_dir / "code.zip", job["zip"])
        runner = Path(__file__).with_name("colab_runner.py").read_bytes()
        if not (drive_dir / "colab_runner.py").exists() or (drive_dir / "colab_runner.py").read_bytes() != runner:
            atomic_write(drive_dir / "colab_runner.py", runner)
        pushed = {
            **job["manifest"],
            "job_id": job_id,
            "run_id": args.run_id,
            "round": number,
            "code_sha256": job["code_sha256"],
            "dispatched_at": now(),
        }
        # Written last: the runner treats a manifest whose zip hash matches as a ready job.
        atomic_write(round_dir / "manifest.json", json.dumps(pushed, indent=2).encode())

    print(f"waiting up to {args.timeout:g} s for {round_dir / 'outbox' / 'metrics.json'}", file=sys.stderr)
    result, runner = wait_for_metrics(drive_dir, round_dir, job_id, job["device"], args.timeout, args.poll)
    if result is None:
        message = (
            f"no metrics for {job_id} after {args.timeout:g} s; {runner_note(runner, job_id, job['device'])}. "
            "Rerun the same command to keep waiting"
        )
        return EXIT_TIMEOUT, {"outcome": "timeout", **info, "runner": runner, "message": message}

    local_outbox = job["dir"] / "outbox"
    local_outbox.mkdir(exist_ok=True)
    for filename in ("metrics.json", "train.log"):
        if (round_dir / "outbox" / filename).is_file():
            shutil.copyfile(round_dir / "outbox" / filename, local_outbox / filename)
    passed = result.get("status") == "ok"
    outcome = {"outcome": "ok" if passed else "remote_failed", **info, "local_outbox": str(local_outbox), "result": result}
    return (EXIT_OK if passed else EXIT_REMOTE_FAILED), outcome


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("snapshot", help="copy SRC into JOB/code without junk")
    sub.add_argument("--src", required=True, help="project folder to copy")
    sub.add_argument("--job", required=True, help="job folder; JOB/code must not exist yet")
    sub = commands.add_parser("check", help="validate a job without touching Drive")
    sub.add_argument("--job", required=True)
    sub = commands.add_parser("dispatch", help="push a job and wait for its metrics")
    sub.add_argument("--job", required=True)
    sub.add_argument("--run-id", required=True, help="factory run; the round cap is counted per run id")
    sub.add_argument("--drive-dir", help="synced Drive folder; default is the FACTORY_DRIVE_DIR variable")
    sub.add_argument("--timeout", type=float, default=7200.0, help="seconds to wait for metrics (default 7200)")
    sub.add_argument("--poll", type=float, default=15.0, help="seconds between looks (default 15)")
    sub.add_argument("--dry-run", action="store_true", help="run every check and print the plan; write nothing")
    args = parser.parse_args(argv)

    try:
        code, summary = {"snapshot": cmd_snapshot, "check": cmd_check, "dispatch": cmd_dispatch}[args.command](args)
    except Refusal as exc:
        code, summary = exc.code, {"outcome": REFUSALS[exc.code], "message": str(exc)}
    except Exception as exc:  # one JSON object on stdout whatever happens
        code, summary = EXIT_ERROR, {"outcome": "error", "message": f"{type(exc).__name__}: {exc}"}
    summary["exit_code"] = code
    if "message" in summary:
        print(summary["message"], file=sys.stderr)
    print(json.dumps(summary, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
