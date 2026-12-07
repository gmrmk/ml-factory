"""Checks for dispatch_colab.py and colab_runner.py, with a temp folder standing in for Google Drive.

Run:  python test_dispatch_colab.py

The dispatcher always runs as a subprocess, so the exit codes asserted here are the real ones. The
Colab side is played either by a fake runner (a thread that writes metrics.json) or by the real
colab_runner.process_job with the GPU probe and the Colab check stubbed. Nothing here needs a GPU,
Drive or the network, and nothing here trains a model.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import colab_runner  # noqa: E402
import dispatch_colab as dc  # noqa: E402

TRAIN = """import json, os
os.makedirs("output", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)
open("checkpoints/best.pt", "w").write("weights")
json.dump({"val_auc": 0.91, "epochs": 2}, open("output/metrics.json", "w"))
print("trained")
"""
MISSING = object()
FAST = ("--timeout", "20", "--poll", "0.05")


def run_cli(*args):
    """Run the dispatcher as a subprocess."""
    return subprocess.run([sys.executable, str(HERE / "dispatch_colab.py"), *map(str, args)],
                          capture_output=True, text=True, timeout=120)


def cli(*args):
    """Run the dispatcher; return (exit code, the JSON object it printed)."""
    done = run_cli(*args)
    return done.returncode, json.loads(done.stdout)


class FactoryCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.drive = root / "My Drive" / "ml-factory"  # a space in the path, as on the real mount
        self.drive.mkdir(parents=True)
        self.project = root / "project"
        for rel, text in {
            "train.py": TRAIN,
            "pkg/cache/keep.py": "KEEP = 1\n",          # a nested folder named cache is code and must ship
            ".env": "TOKEN=placeholder-not-a-secret\n",  # must never ship
            ".venv/big.bin": "x" * 1000,
            "viewer/node_modules/pkg/index.js": "x",     # installed packages of a web viewer must not ship
            "cache/data.bin": "x",
            "output/metrics.json": '{"val_auc": 0.0, "stale": true}',
        }.items():
            (self.project / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.project / rel).write_text(text, encoding="utf-8")
        self.run_dir = self.project / ".factory" / "run1"  # inside the project: the snapshot must not recurse
        self.run_dir.mkdir(parents=True)
        # A state file that lies. The dispatcher must take nothing from it.
        (self.run_dir / "FACTORY_STATE.md").write_text("## Round\nround: 1 of 99\nMAX_ROUNDS = 99\n", encoding="utf-8")

    def make_job(self, name="round-1", estimate=6000, command=None, snapshot=True, metrics_file="output/metrics.json",
                 device=MISSING):
        job = self.run_dir / "jobs" / name
        job.mkdir(parents=True)
        if snapshot:
            code, out = cli("snapshot", "--src", self.project, "--job", job)
            self.assertEqual(code, 0, out)
        manifest = {
            "command": command or f'"{sys.executable}" train.py',
            "metrics_file": metrics_file,
            "artifacts": ["checkpoints/best.pt"],
        }
        if estimate is not MISSING:
            manifest["est_peak_vram_mib"] = estimate
        if device is not MISSING:
            manifest["device"] = device
        (job / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return job

    @contextlib.contextmanager
    def runner(self, answer):
        """Play the Colab side: call answer(job_dir, manifest) once for every pushed job."""
        stop, seen = threading.Event(), set()

        def loop():
            while not stop.wait(0.02):
                for manifest_path in self.drive.glob("*/round-*/manifest.json"):
                    answered = (manifest_path.parent / "outbox" / "metrics.json").exists()
                    if manifest_path not in seen and not answered:
                        seen.add(manifest_path)
                        answer(manifest_path.parent, json.loads(manifest_path.read_text(encoding="utf-8")))

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()

    @staticmethod
    def fake(metrics, job_id=None):
        def answer(job_dir, manifest):
            (job_dir / "outbox").mkdir(exist_ok=True)
            body = {"job_id": job_id or manifest["job_id"], "status": "ok", "metrics": metrics}
            colab_runner.atomic_write(str(job_dir / "outbox" / "metrics.json"), json.dumps(body).encode())
        return answer

    @staticmethod
    def real(gpu, colab=lambda: True, **more):
        def answer(job_dir, manifest):
            with contextlib.redirect_stdout(io.StringIO()):  # the runner echoes the training log
                colab_runner.process_job(str(job_dir), manifest, gpu=gpu, colab=colab, sample_every=0.02, **more)
        return answer

    def dispatch(self, job, run_id="run1", extra=FAST):
        return cli("dispatch", "--job", job, "--run-id", run_id, "--drive-dir", self.drive, *extra)

    def test_round_cap_blocks_a_fourth_dispatch(self):
        jobs = [self.make_job(f"round-{n}") for n in (1, 2, 3, 4)]
        with self.runner(self.fake({"val_auc": 0.5})):
            codes = [self.dispatch(job)[0] for job in jobs]
            self.assertEqual(codes, [0, 0, 0, dc.EXIT_ROUND_CAP])
            self.assertFalse((self.drive / "run1" / "round-4").exists())
            ledger = json.loads((self.drive / "run1" / "ledger.json").read_text(encoding="utf-8"))
            self.assertEqual([r["round"] for r in ledger["rounds"]], [1, 2, 3])
            # Asking again for a job already dispatched collects its result and spends nothing.
            code, out = self.dispatch(jobs[0])
            self.assertEqual((code, out["round"], out["already_dispatched"]), (0, 1, True))
            # A deleted ledger does not hand rounds back: the round folders still count.
            (self.drive / "run1" / "ledger.json").unlink()
            code, out = self.dispatch(jobs[3])
            self.assertEqual((code, out["outcome"]), (dc.EXIT_ROUND_CAP, "refused_round_cap"))

    def test_unreadable_ledger_refuses(self):
        job = self.make_job()
        (self.drive / "run1").mkdir()
        for text in ("{not json", '{"rounds": "none"}', '{"rounds": [{"round": "1"}]}'):
            (self.drive / "run1" / "ledger.json").write_text(text, encoding="utf-8")
            self.assertEqual(self.dispatch(job)[0], dc.EXIT_ROUND_CAP, text)

    def test_vram_gate(self):
        budget = dc.VRAM_BUDGET_MIB
        self.assertEqual(budget, 11930)
        self.assertEqual(cli("check", "--job", self.make_job("fits", estimate=budget))[0], 0)
        refused = {
            "over": budget + 1, "t4_nominal": 16384, "missing": MISSING, "text": "6000", "unit": "6 GB",
            "null": None, "bool": True, "nan": float("nan"), "inf": float("inf"), "zero": 0, "negative": -5,
            "list": [6000],
        }
        for name, estimate in refused.items():
            with self.subTest(name):
                code, out = cli("check", "--job", self.make_job(name, estimate=estimate))
                self.assertEqual((code, out["outcome"]), (dc.EXIT_VRAM, "refused_vram"))
        # The same refusal on a real dispatch pushes nothing and spends no round.
        for name in ("over", "missing"):
            self.assertEqual(self.dispatch(self.run_dir / "jobs" / name)[0], dc.EXIT_VRAM)
        self.assertEqual(list(self.drive.iterdir()), [])

    def test_happy_path_returns_what_a_fake_runner_wrote(self):
        job = self.make_job()
        with self.runner(self.fake({"val_auc": 0.87, "loss": 0.31})):
            code, out = self.dispatch(job)
        self.assertEqual(code, 0, out)
        self.assertEqual(out["result"]["metrics"], {"val_auc": 0.87, "loss": 0.31})
        self.assertEqual((out["round"], out["job_id"], out["rounds_used"]), (1, "run1/round-1", 1))
        local = json.loads((job / "outbox" / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(local["metrics"]["val_auc"], 0.87)

    def test_real_runner_runs_the_snapshot(self):
        job = self.make_job()
        for rel, text in {"output/metrics.json": '{"val_auc": 0.0}', ".env": "TOKEN=placeholder"}.items():
            (job / "code" / rel).parent.mkdir(exist_ok=True)  # what a local smoke run leaves behind
            (job / "code" / rel).write_text(text, encoding="utf-8")
        with self.runner(self.real(lambda: ("Stub T4", 15360, 14913, 321))):
            code, out = self.dispatch(job)
        self.assertEqual(code, 0, out)
        result = out["result"]
        self.assertEqual(result["metrics"], {"val_auc": 0.91, "epochs": 2})  # from this run, not the stale file
        self.assertEqual((result["peak_vram_mib"], result["artifacts"]), (321, ["checkpoints/best.pt"]))
        self.assertEqual(result["gpu"]["budget_mib"], dc.VRAM_BUDGET_MIB)
        round_dir = self.drive / "run1" / "round-1"
        self.assertEqual((round_dir / "outbox" / "artifacts" / "checkpoints" / "best.pt").read_text(), "weights")
        self.assertIn("trained", (job / "outbox" / "train.log").read_text(encoding="utf-8"))
        with zipfile.ZipFile(round_dir / "code.zip") as archive:
            self.assertEqual(sorted(archive.namelist()), ["pkg/cache/keep.py", "train.py"])
        self.assertEqual((self.drive / "colab_runner.py").read_bytes(), (HERE / "colab_runner.py").read_bytes())
        self.assertFalse(list(self.drive.rglob("*.tmp")))

    def test_runner_failures_come_back_as_exit_6(self):
        def no_gpu():
            raise FileNotFoundError("nvidia-smi")

        def idle():
            return "Stub T4", 15360, 14913, 0

        crash = f'"{sys.executable}" -c "import sys; print(1); sys.exit(3)"'
        silent = f'"{sys.executable}" -c "print(1)"'

        def yes():
            return True

        cases = {
            # The first case uses the real Colab check: this machine is not Colab, so it must refuse.
            "not-colab": (None, idle, colab_runner.in_colab, "refused", "not running in Colab"),
            "busy-gpu": (None, lambda: ("Stub T4", 15360, 4000, 11000), yes, "refused", "VRAM gate on the real GPU"),
            "no-gpu": (None, no_gpu, yes, "refused", "no usable GPU"),
            "crash": (crash, idle, yes, "failed", "exited with code 3"),
            "no-metrics": (silent, idle, yes, "failed", "missing or not JSON"),
        }
        for run_id, (command, gpu, colab, status, reason) in cases.items():
            with self.subTest(run_id):
                job = self.make_job(run_id, command=command, metrics_file="results/m.json")
                (job / "code" / "results").mkdir()  # a stale metrics file that ships must not count either
                (job / "code" / "results" / "m.json").write_text('{"stale": true}', encoding="utf-8")
                with self.runner(self.real(gpu, colab)):
                    code, out = self.dispatch(job, run_id=run_id)
                self.assertEqual((code, out["outcome"]), (dc.EXIT_REMOTE_FAILED, "remote_failed"))
                self.assertEqual(out["result"]["status"], status)
                self.assertIn(reason, out["result"]["reason"])
                self.assertNotIn("metrics", out["result"])

    def test_stale_or_half_synced_metrics_never_count_and_a_rerun_collects(self):
        job = self.make_job()
        short = ("--timeout", "0.5", "--poll", "0.05")
        with self.runner(self.fake({"val_auc": 0.99}, job_id="run1/round-9")):  # another job's result
            code, out = self.dispatch(job, extra=short)
        self.assertEqual((code, out["outcome"]), (dc.EXIT_TIMEOUT, "timeout"))
        self.assertFalse((job / "outbox").exists())
        metrics = self.drive / "run1" / "round-1" / "outbox" / "metrics.json"
        metrics.write_text('{"job_id": "run1/round-1", "status": "o', encoding="utf-8")  # half synced
        self.assertEqual(self.dispatch(job, extra=short)[0], dc.EXIT_TIMEOUT)
        self.fake({"val_auc": 0.7})(metrics.parent.parent, {"job_id": "run1/round-1"})
        code, out = self.dispatch(job)  # the same command again: collects, spends no round
        self.assertEqual((code, out["already_dispatched"], out["rounds_used"]), (0, True, 1))
        self.assertEqual(out["result"]["metrics"], {"val_auc": 0.7})
        self.assertEqual(len(json.loads((self.drive / "run1" / "ledger.json").read_text())["rounds"]), 1)

    def test_runner_heartbeat_names_the_running_job_and_cannot_fail_it(self):
        self.assertEqual(dc.HEARTBEAT, colab_runner.HEARTBEAT)
        beats = []

        def stub_gpu():
            return "Stub T4", 15360, 14913, 321

        with self.runner(self.real(stub_gpu, beat=lambda **fields: beats.append(fields), beat_every=0)):
            self.assertEqual(self.dispatch(self.make_job())[0], 0)
        self.assertTrue(beats)
        self.assertEqual({(beat["state"], beat["job_id"]) for beat in beats}, {("running", "run1/round-1")})
        self.assertTrue(all({"elapsed_s", "peak_vram_mib", "last_line"} <= set(beat) for beat in beats))

        # A heartbeat that cannot be written must not fail the job: put a folder where the file belongs.
        (self.drive / dc.HEARTBEAT).mkdir()

        def beat(**fields):
            colab_runner.write_heartbeat(str(self.drive), **fields)

        with self.runner(self.real(stub_gpu, beat=beat, beat_every=0)):
            code, out = self.dispatch(self.make_job("round-2"))
        self.assertEqual((code, out["result"]["status"]), (0, "ok"))

    def test_an_interrupted_job_stops_its_running_beats(self):
        # Interrupting the notebook cell raises KeyboardInterrupt in the loop that reads the job's output.
        # Seen on Colab on 2026-12-07: the sampler thread outlived it and kept writing "running" beats.
        job_dir = Path(self.tmp.name) / "interrupted"
        job_dir.mkdir()
        with zipfile.ZipFile(job_dir / "code.zip", "w") as archive:
            archive.writestr("note.txt", "x")
        manifest = {"command": f'"{sys.executable}" -c "print(1)"', "metrics_file": "out.json", "device": "cpu",
                    "job_id": "run1/round-1"}
        beats = []

        class InterruptingLog:
            def write(self, line):
                raise KeyboardInterrupt

        def no_gpu():
            raise RuntimeError("no GPU on this runtime")

        with self.assertRaises(KeyboardInterrupt):
            colab_runner.run_job(str(job_dir), manifest, str(Path(self.tmp.name) / "work"), InterruptingLog(), {},
                                 no_gpu, lambda: True, 0.01, lambda **fields: beats.append(fields), 0)
        time.sleep(0.1)  # a beat that was being written when the interrupt came may still land
        seen = len(beats)
        time.sleep(0.3)
        self.assertEqual(len(beats), seen, "beats kept coming after the job was interrupted")

    def test_timeout_reports_the_runner_and_a_bad_heartbeat_changes_no_exit_code(self):
        job = self.make_job()
        beat_file = self.drive / dc.HEARTBEAT

        def timeout():
            done = run_cli("dispatch", "--job", job, "--run-id", "run1", "--drive-dir", self.drive,
                           "--timeout", "0.3", "--poll", "0.05")
            self.assertEqual(done.returncode, dc.EXIT_TIMEOUT, done.stdout + done.stderr)
            return json.loads(done.stdout), done.stderr

        out, _ = timeout()  # no runner has ever written a heartbeat
        self.assertEqual(out["runner"], {"live": False})
        self.assertIn("start or restart the Colab cell", out["message"])

        colab_runner.write_heartbeat(str(self.drive), state="running", job_id="run1/round-1", elapsed_s=120,
                                     peak_vram_mib=900, last_line="epoch 3")
        out, err = timeout()
        self.assertEqual((out["runner"]["live"], out["runner"]["job_id"]), (True, "run1/round-1"))
        self.assertIn("run1/round-1 is running on Colab", out["message"])
        self.assertIn("epoch 3", err)  # the progress line a waiting dispatcher prints

        colab_runner.write_heartbeat(str(self.drive), state="running", job_id="run1/round-1", elapsed_s=0,
                                     peak_vram_mib=0, last_line="")
        self.assertIn("last line: none yet", timeout()[0]["message"])  # the first beat precedes any output

        colab_runner.write_heartbeat(str(self.drive), state="running", job_id="other/round-2", elapsed_s=5,
                                     peak_vram_mib=0, last_line="")
        self.assertIn("busy with other/round-2", timeout()[0]["message"])

        with contextlib.redirect_stdout(io.StringIO()):  # the real runner on a GPU runtime, idle: no job is ready
            idle_args = ["--root", str(self.tmp.name), "--once"]
            self.assertEqual(colab_runner.main(idle_args, gpu=lambda: ("Stub T4", 15360, 14913, 0)), 0)
        idle = json.loads((Path(self.tmp.name) / dc.HEARTBEAT).read_text(encoding="utf-8"))
        self.assertEqual((idle["state"], idle["job_id"], idle["gpu"]), ("idle", None, True))
        beat_file.write_text(json.dumps(idle), encoding="utf-8")
        self.assertRegex(timeout()[0]["message"], r"alive and idle.*\(heartbeat \d+ s old\)")  # live is a hint

        stale = json.dumps({"updated_at": "2020-01-01T00:00:00+00:00", "state": "running", "job_id": "run1/round-1"})
        for body in (stale, "{torn", "[1, 2]", '"text"', '{"updated_at": 5}', '{"updated_at": "2026-12-07T10:00:00"}'):
            with self.subTest(body):
                beat_file.write_text(body, encoding="utf-8")
                out, _ = timeout()
                self.assertFalse(out["runner"]["live"])
                self.assertIn("start or restart the Colab cell", out["message"])
        # The result still counts while the heartbeat is unreadable.
        self.fake({"val_auc": 0.7})(self.drive / "run1" / "round-1", {"job_id": "run1/round-1"})
        self.assertEqual(self.dispatch(job)[0], 0)

    def test_cpu_jobs_run_only_without_a_gpu_and_the_other_kind_stays_pending(self):
        def no_gpu():
            raise FileNotFoundError("nvidia-smi")

        def t4():
            return "Stub T4", 15360, 14913, 321

        # The dispatcher: an allow-list for "device", and a CPU job names no VRAM estimate.
        for name, device in {"upper": "CPU", "cuda": "cuda", "null": None, "bool": True, "list": ["cpu"]}.items():
            with self.subTest(name):
                code, out = cli("check", "--job", self.make_job(name, device=device))
                self.assertEqual((code, out["outcome"]), (dc.EXIT_BAD_JOB, "refused_bad_job"))
                self.assertIn('"device" must be', out["message"])
        code, out = cli("check", "--job", self.make_job("both", device="cpu"))
        self.assertEqual(code, dc.EXIT_BAD_JOB)
        self.assertIn("names no est_peak_vram_mib", out["message"])
        code, out = cli("check", "--job", self.make_job("named-gpu", device="gpu"))
        self.assertEqual((code, out["device"], out["vram"]["declared_mib"]), (0, "gpu", 6000))
        code, out = cli("check", "--job", self.make_job("cpu-check", estimate=MISSING, device="cpu"))
        self.assertEqual((code, out["device"], out["vram"]), (0, "cpu", None))

        # process_job: a CPU job runs where no GPU answers, and is refused where one does or outside Colab.
        cases = {
            "cpu-ok": (no_gpu, lambda: True, "ok", None),
            "cpu-on-gpu": (t4, lambda: True, "refused", "this runtime has a GPU"),
            "cpu-not-colab": (no_gpu, colab_runner.in_colab, "refused", "not running in Colab"),
        }
        for run_id, (gpu, colab, status, reason) in cases.items():
            with self.subTest(run_id):
                with self.runner(self.real(gpu, colab)):
                    code, out = self.dispatch(self.make_job(run_id, estimate=MISSING, device="cpu"), run_id=run_id)
                result = out["result"]
                self.assertEqual((result["status"], result["device"], "gpu" in result), (status, "cpu", False))
                self.assertEqual(code, 0 if status == "ok" else dc.EXIT_REMOTE_FAILED)
                self.assertIn(reason or "", result.get("reason", ""))
                self.assertEqual("metrics" in result, status == "ok")  # a refused job ran nothing

        # The runner's own selection: a job of the other kind stays pending, with no outbox and no refusal.
        short = ("--timeout", "0.3", "--poll", "0.05")
        gpu_job, cpu_job = self.make_job("gpu-waits"), self.make_job("cpu-waits", estimate=MISSING, device="cpu")
        self.assertEqual(self.dispatch(gpu_job, run_id="gpu-waits", extra=short)[0], dc.EXIT_TIMEOUT)
        self.assertEqual(self.dispatch(cpu_job, run_id="cpu-waits", extra=short)[0], dc.EXIT_TIMEOUT)

        def run_once(gpu):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(colab_runner.main(["--root", str(self.drive), "--once"], gpu=gpu), 0)

        def outbox(run_id):
            return (self.drive / run_id / "round-1" / "outbox" / "metrics.json").exists()

        # (a) while the GPU job is the only one left, a runner on a runtime with no GPU touches nothing
        (self.drive / "cpu-waits" / "round-1" / "manifest.json").rename(self.drive / "cpu-waits" / "held.json")
        run_once(no_gpu)
        self.assertFalse(outbox("gpu-waits"))
        beat = json.loads((self.drive / dc.HEARTBEAT).read_text(encoding="utf-8"))
        self.assertEqual((beat["state"], beat["gpu"]), ("idle", False))
        code, out = self.dispatch(gpu_job, run_id="gpu-waits", extra=short)
        self.assertEqual(code, dc.EXIT_TIMEOUT)
        self.assertRegex(out["message"], r"has no GPU and gpu-waits/round-1 is a GPU job.*stays pending")
        # (b) and a runner on a GPU runtime leaves the CPU job alone in the same way
        (self.drive / "cpu-waits" / "held.json").rename(self.drive / "cpu-waits" / "round-1" / "manifest.json")
        (self.drive / "gpu-waits" / "round-1" / "manifest.json").rename(self.drive / "gpu-waits" / "held.json")
        run_once(t4)
        self.assertFalse(outbox("cpu-waits"))
        self.assertTrue(json.loads((self.drive / dc.HEARTBEAT).read_text(encoding="utf-8"))["gpu"])
        code, out = self.dispatch(cpu_job, run_id="cpu-waits", extra=short)
        self.assertEqual(code, dc.EXIT_TIMEOUT)
        self.assertRegex(out["message"], r"has a GPU and cpu-waits/round-1 is a CPU job.*stays pending")
        # (c) with both pending, each runner takes its own kind. Off Colab that ends in the Colab refusal,
        # which also shows that a CPU job stays Colab only.
        (self.drive / "gpu-waits" / "held.json").rename(self.drive / "gpu-waits" / "round-1" / "manifest.json")
        run_once(no_gpu)
        self.assertEqual((outbox("cpu-waits"), outbox("gpu-waits")), (True, False))
        run_once(t4)
        self.assertTrue(outbox("gpu-waits"))
        for job, run_id in ((cpu_job, "cpu-waits"), (gpu_job, "gpu-waits")):
            code, out = self.dispatch(job, run_id=run_id)
            self.assertEqual((code, out["result"]["status"]), (dc.EXIT_REMOTE_FAILED, "refused"))
            self.assertIn("not running in Colab", out["result"]["reason"])

        # A heartbeat from a runner that predates the field says nothing about the runtime's kind.
        colab_runner.write_heartbeat(str(self.drive), state="idle", job_id=None)
        waiting = self.make_job("old-beat", estimate=MISSING, device="cpu")
        self.assertIn("alive and idle", self.dispatch(waiting, run_id="old-beat", extra=short)[1]["message"])
        colab_runner.write_heartbeat(str(self.drive), gpu=False, state="running", job_id="old-beat/round-1",
                                     elapsed_s=7, peak_vram_mib=0, last_line="epoch 1")
        message = self.dispatch(waiting, run_id="old-beat", extra=short)[1]["message"]
        self.assertIn("7 s in, last line: epoch 1", message)  # a CPU job's progress line names no VRAM peak

    def test_dry_run_writes_nothing(self):
        code, out = self.dispatch(self.make_job(), extra=("--dry-run",))
        self.assertEqual((code, out["outcome"], out["round"], out["rounds_used"]), (0, "dry_run_ok", 1, 0))
        self.assertEqual(list(self.drive.iterdir()), [])

    def test_bad_jobs_and_bad_targets_are_refused(self):
        job = self.make_job()
        self.assertEqual(cli("snapshot", "--src", self.project, "--job", job)[0], dc.EXIT_BAD_JOB)  # once only
        self.assertEqual(self.dispatch(job, run_id="../escape")[0], dc.EXIT_BAD_JOB)
        self.assertEqual(cli("dispatch", "--job", job, "--run-id", "r", "--drive-dir", self.drive / "absent")[0],
                         dc.EXIT_BAD_JOB)
        env = {k: v for k, v in os.environ.items() if k != "FACTORY_DRIVE_DIR"}
        done = subprocess.run([sys.executable, str(HERE / "dispatch_colab.py"), "dispatch", "--job", str(job),
                               "--run-id", "r"], capture_output=True, text=True, env=env)
        self.assertEqual(done.returncode, dc.EXIT_BAD_JOB)
        escape = self.make_job("escape", snapshot=False)
        (escape / "code").mkdir()
        (escape / "code" / "x.py").write_text("pass\n", encoding="utf-8")
        manifest = json.loads((escape / "manifest.json").read_text(encoding="utf-8"))
        (escape / "manifest.json").write_text(json.dumps({**manifest, "metrics_file": "../out.json"}), encoding="utf-8")
        self.assertEqual(cli("check", "--job", escape)[0], dc.EXIT_BAD_JOB)
        self.assertEqual(list(self.drive.iterdir()), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
