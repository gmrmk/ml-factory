#!/usr/bin/env python
"""Colab-side runner for the ml-factory: trains the jobs that dispatch_colab.py pushes into Drive.

dispatch_colab.py copies this file into the Drive folder. Start it once per Colab session, in a
notebook on a T4 runtime (or on one with no GPU for CPU jobs), with this cell (adjust the folder
name to yours):

    from google.colab import drive; drive.mount('/content/drive')
    %run /content/drive/MyDrive/ml-factory/colab_runner.py --root /content/drive/MyDrive/ml-factory

It polls ROOT/<run_id>/round-N/ for pushed jobs. For each one it checks the snapshot hash, refuses
unless it is inside Colab, checks free VRAM on the real GPU, runs the command, then writes
outbox/train.log and outbox/metrics.json, each through a temp file and a rename, metrics last. A
refusal, a failed command and a runner error all end in a metrics.json too, so the dispatcher never
waits out its timeout on a dead job. About once a minute it rewrites ROOT/heartbeat.json: idle, or
the running job with its elapsed time, peak VRAM so far and last output line. A waiting dispatcher
reads that to tell a long job from a missing runner. Stdlib only. Stop it by interrupting the cell.

A job whose manifest says "device": "cpu" runs only on a runtime with no GPU, and every other job
only on a runtime with one. A runner leaves the other kind pending on Drive and never refuses it,
so a CPU job cannot reach a GPU and the VRAM gate cannot be skipped.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from datetime import datetime, timezone

SAFETY_MARGIN = 0.20  # keep equal to dispatch_colab.py
HEARTBEAT = "heartbeat.json"  # keep equal to dispatch_colab.py
BEAT_EVERY = 60.0  # seconds between heartbeats; the dispatcher calls a runner live for 300 s after one


def query_gpu():
    """Return (name, total_mib, free_mib, used_mib) of GPU 0. Raises when no GPU answers."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30, check=True,
    ).stdout
    name, total, free, used = (part.strip() for part in out.strip().splitlines()[0].split(","))
    return name, int(total), int(free), int(used)


def in_colab():
    """True only inside a Colab VM. Training runs there and nowhere else."""
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def ensure_drive(root):
    """Mount Drive when ROOT is not visible yet. Only Colab has google.colab."""
    if os.path.isdir(root):
        return
    from google.colab import drive
    drive.mount("/content/drive")
    if not os.path.isdir(root):
        raise SystemExit(f"{root} is not a folder on the mounted Drive")


def is_number(value):
    # Same allow-list as the dispatcher: bool is an int, and JSON admits NaN and Infinity.
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and (isinstance(value, int) or math.isfinite(value))
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, data):
    with open(path + ".tmp", "wb") as handle:
        handle.write(data)
    os.replace(path + ".tmp", path)


def atomic_copy(src, dst):
    shutil.copyfile(src, dst + ".tmp")
    os.replace(dst + ".tmp", dst)


def write_heartbeat(root, **fields):
    """Tell waiting dispatchers that this runner is alive and what it is doing. Never raises."""
    body = {"updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields}
    try:
        # In place, not through a rename: a reader skips a torn file, and Drive keeps one file.
        with open(os.path.join(root, HEARTBEAT), "w", encoding="utf-8") as handle:
            json.dump(body, handle)
    except Exception:
        pass  # a heartbeat must never fail a job or stop the runner


def is_cpu_job(manifest):
    # Exactly "cpu" and nothing else: every other manifest is a GPU job and meets the full VRAM gate.
    return manifest.get("device") == "cpu"


def ready_jobs(root, on_gpu):
    """Return (job_dir, manifest) for pushed jobs of this runtime's kind with no result yet, oldest first."""
    found = []
    for manifest_path in glob.glob(os.path.join(glob.escape(root), "*", "round-*", "manifest.json")):
        job_dir = os.path.dirname(manifest_path)
        if os.path.exists(os.path.join(job_dir, "outbox", "metrics.json")):
            continue
        try:
            with open(manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
            if sha256_file(os.path.join(job_dir, "code.zip")) != manifest["code_sha256"]:
                continue  # zip still syncing
            if is_cpu_job(manifest) == on_gpu:
                continue  # the other kind: left pending for a runtime that fits, never refused
        except (OSError, ValueError, KeyError, TypeError):
            continue  # manifest or zip still syncing
        found.append((str(manifest.get("dispatched_at", "")), job_dir, manifest))
    return [(job_dir, manifest) for _, job_dir, manifest in sorted(found, key=lambda item: item[:2])]


def run_job(job_dir, manifest, work, log, result, gpu, colab, sample_every, beat, beat_every):
    cpu_job = is_cpu_job(manifest)
    result["device"] = "cpu" if cpu_job else "gpu"
    if not colab():
        result.update(status="refused", reason="not running in Colab: this runner trains on Colab only")
        return
    try:
        probe, missing = gpu(), None
    except Exception as exc:
        probe, missing = None, exc
    if cpu_job and probe:
        # Backstop for the selection in ready_jobs: a CPU job never starts where it could reach a GPU ungated.
        result.update(status="refused", reason="this runtime has a GPU: a CPU job runs only on a runtime without one")
        return
    if not cpu_job:
        if not probe:
            result.update(status="refused", reason=f"no usable GPU: {missing}")
            return
        name, total, free, _ = probe
        estimate = manifest.get("est_peak_vram_mib")
        budget = int(free * (1 - SAFETY_MARGIN))
        result["gpu"] = {"name": name, "total_mib": total, "free_mib_before": free, "budget_mib": budget}
        if not (is_number(estimate) and 0 < estimate <= budget):
            result.update(
                status="refused",
                reason=f"VRAM gate on the real GPU: declared {estimate!r} MiB, budget {budget} MiB "
                       f"({free} MiB free less a {SAFETY_MARGIN:.0%} margin)",
            )
            return

    with zipfile.ZipFile(os.path.join(job_dir, "code.zip")) as archive:
        archive.extractall(work)
    metrics_path = os.path.join(work, manifest["metrics_file"])
    if os.path.exists(metrics_path):
        os.remove(metrics_path)  # only a file this run writes may count

    peak, done = [0], threading.Event()
    began, last_line, last_beat = time.time(), [""], [0.0]

    def tick():
        if beat and time.time() - last_beat[0] >= beat_every:
            last_beat[0] = time.time()
            beat(state="running", job_id=manifest.get("job_id"), elapsed_s=round(time.time() - began),
                 peak_vram_mib=peak[0], last_line=last_line[0][:200])

    def sample():
        while not done.is_set():
            try:
                if not cpu_job:
                    peak[0] = max(peak[0], gpu()[3])
            except Exception:
                pass
            tick()
            done.wait(sample_every)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        with subprocess.Popen(
            manifest["command"], shell=True, cwd=work,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        ) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                sys.stdout.write(line)
                last_line[0] = line.strip() or last_line[0]
    finally:
        done.set()  # also on a cell interrupt: the sampler must not go on writing "running" beats
    exit_code = process.returncode
    sampler.join()
    result.update(exit_code=exit_code, peak_vram_mib=peak[0], artifacts=[])

    for rel in manifest.get("artifacts") or []:
        src = os.path.join(work, rel)
        if os.path.isfile(src):
            dst = os.path.join(job_dir, "outbox", "artifacts", rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            atomic_copy(src, dst)
            result["artifacts"].append(rel)

    if exit_code != 0:
        result["reason"] = f"command exited with code {exit_code}"
        return
    try:
        with open(metrics_path, encoding="utf-8") as handle:
            result["metrics"] = json.load(handle)
        result["status"] = "ok"
    except (OSError, ValueError) as exc:
        result["reason"] = f"metrics file {manifest['metrics_file']} missing or not JSON: {exc}"


def process_job(job_dir, manifest, gpu=query_gpu, colab=in_colab, sample_every=5.0, beat=None, beat_every=BEAT_EVERY):
    """Run one job and write its outbox. Every outcome ends in outbox/metrics.json."""
    outbox = os.path.join(job_dir, "outbox")
    os.makedirs(outbox, exist_ok=True)
    work = tempfile.mkdtemp(prefix="factory_job_")
    log_path = work + ".log"
    result = {
        "job_id": manifest.get("job_id"),
        "status": "failed",
        "est_peak_vram_mib": manifest.get("est_peak_vram_mib"),
    }
    started = time.time()
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            run_job(job_dir, manifest, work, log, result, gpu, colab, sample_every, beat, beat_every)
    except Exception:
        result.update(status="failed", reason="runner error: " + traceback.format_exc(limit=3))
    result.update(
        duration_s=round(time.time() - started, 1),
        finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    atomic_copy(log_path, os.path.join(outbox, "train.log"))
    # Written last: the dispatcher acts on this file alone.
    atomic_write(os.path.join(outbox, "metrics.json"), json.dumps(result, indent=2).encode("utf-8"))
    shutil.rmtree(work, ignore_errors=True)
    os.remove(log_path)
    return result


def main(argv=None, gpu=query_gpu):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.environ.get("FACTORY_DRIVE_ROOT", "/content/drive/MyDrive/ml-factory"),
                        help="the Drive folder dispatch_colab.py pushes into, as Colab sees it")
    parser.add_argument("--poll", type=float, default=30.0, help="seconds between scans (default 30)")
    parser.add_argument("--once", action="store_true", help="handle at most one ready job, then exit")
    args, _ = parser.parse_known_args(argv)  # a notebook kernel passes its own arguments

    try:  # asked once: a Colab runtime keeps its kind for as long as it lives
        gpu()
        on_gpu = True
    except Exception:
        on_gpu = False

    def beat(**fields):
        write_heartbeat(args.root, gpu=on_gpu, **fields)

    ensure_drive(args.root)
    kind = "a GPU: it runs GPU jobs and leaves CPU jobs" if on_gpu else "no GPU: it runs CPU jobs and leaves GPU jobs"
    print(f"ml-factory runner watching {args.root}; this runtime has {kind} pending", flush=True)
    idle_beat = 0.0
    while True:
        jobs = ready_jobs(args.root, on_gpu)
        if jobs:
            job_dir, manifest = jobs[0]
            print(f"running {manifest.get('job_id')}", flush=True)
            result = process_job(job_dir, manifest, gpu=gpu, beat=beat)
            print(f"{manifest.get('job_id')}: {result['status']} {result.get('reason', '')}", flush=True)
            idle_beat = 0.0  # say "idle" as soon as the queue is empty again
        elif time.time() - idle_beat >= BEAT_EVERY:
            idle_beat = time.time()
            beat(state="idle", job_id=None)
        if args.once:
            return 0
        if not jobs:
            time.sleep(args.poll)


if __name__ == "__main__":
    main()
