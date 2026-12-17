"""Ordered PROTEINS benchmark queue for one Linux GPU."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text())


def live(pid, token):
    if not pid or not token:
        return False
    try:
        return process_token(pid) == token
    except OSError:
        return False


def process_token(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return fields[19] if fields[0] != "Z" else None


def gpu_pids(gpu):
    result = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"], check=True, text=True, capture_output=True
    )
    return {int(line.strip()) for line in result.stdout.splitlines() if line.strip()}


def failure(log, code):
    tail = log.read_bytes()[-32768:].decode(errors="replace").lower()
    for category, tokens in {
        "cuda_oom": ("cuda out of memory", "outofmemoryerror"),
        "dependency": ("modulenotfounderror", "importerror"),
        "input": ("filenotfounderror", "permissionerror"),
        "python_error": ("traceback (most recent call last)",),
    }.items():
        if any(token in tail for token in tokens):
            return category
    return "signal" if code < 0 or code >= 128 else "nonzero_exit"


def worker(folder):
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    job = load(folder / "job.json")
    write_json(folder / "worker.json", {"pid": os.getpid(), "token": process_token(os.getpid())})
    log = folder / "console.log"
    with log.open("xb") as stream:
        try:
            code = subprocess.run(job["argv"], cwd=job["cwd"], stdout=stream,
                                  stderr=subprocess.STDOUT).returncode
        except OSError as exc:
            stream.write((str(exc) + "\n").encode())
            code = 127
    write_json(folder / "result.json", {"exit_code": code, "status": "failed" if code else "completed",
                                       "failure": failure(log, code) if code else None})


def manifest(root):
    jobs = load(root / "jobs.json")
    keys = [job["id"] for job in jobs]
    if len(keys) != len(set(keys)) or any(not re.fullmatch(r"[a-z0-9_]+", key) for key in keys):
        raise ValueError("Invalid or duplicate job ID")
    return jobs


def event(root, name, **data):
    record = {"time": datetime.datetime.now().astimezone().isoformat(), "event": name, **data}
    with (root / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def tick(root, gpu, capacity):
    jobs = manifest(root)
    states, reserved = {}, 0
    for job in jobs:
        key = job["id"]
        folder = root / key
        result, proc = folder / "result.json", folder / "worker.json"
        if result.exists():
            states[key] = load(result)["status"]
        elif folder.exists():
            if (proc.exists() and not live(**load(proc))) or (not proc.exists() and time.time() - folder.stat().st_mtime > 60):
                write_json(result, {"status": "failed", "failure": "worker_lost", "exit_code": None})
                event(root, "worker_lost", job=key)
                states[key] = "failed"
            else:
                # Reserve launches before they appear in nvidia-smi.
                reserved += 1
                states[key] = "running"
        elif job.get("prior_result"):
            states[key] = "completed_prior"
        else:
            states[key] = "ready" if job.get("argv") else "awaiting_adapter"
    candidate = next((job for job in jobs
                      if states[job["id"]] in {"awaiting_adapter", "ready"}), None)
    if candidate and states[candidate["id"]] == "ready":
        try:
            observed = gpu_pids(gpu)
            groups = set()
            for pid in observed:
                try:
                    info = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                    groups.add(int(info[2]))
                except (OSError, ValueError, IndexError):
                    continue
            # Workers use their own session/process group. Count unobserved launches once.
            seen_workers = sum(1 for job in jobs if states[job["id"]] == "running"
                               and (root / job["id"] / "worker.json").exists()
                               and load(root / job["id"] / "worker.json")["pid"] in groups)
            occupied = len(observed) + reserved - seen_workers
            # The pre-existing queue can submit two jobs independently when the GPU empties.
            legacy = Path("/proc/2109312/cmdline")
            try:
                if b"class_baselines_gpu3.7lNrw2oB/queue.sh" in legacy.read_bytes():
                    occupied += 2
            except OSError:
                pass
        except (OSError, ValueError, subprocess.CalledProcessError):
            occupied = capacity
        if occupied < capacity:
            key = candidate["id"]
            folder = root / key
            folder.mkdir()
            write_json(folder / "job.json", candidate)
            try:
                child = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "worker", str(folder)],
                    start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                states[key] = "running"
                event(root, "launched", job=key, pid=child.pid)
            except OSError as exc:
                write_json(folder / "result.json", {"status": "failed", "failure": str(exc), "exit_code": None})
                states[key] = "failed"
                event(root, "launch_failed", job=key, error=str(exc))
    write_json(root / "state.json", states)
    return all(state in {"completed", "completed_prior", "failed"} for state in states.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preview", "run", "worker"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--poll", type=float, default=5)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "worker":
        worker(root)
        return
    if args.action == "preview":
        for job in manifest(root):
            print(job["id"], "completed_prior" if job.get("prior_result") else
                  "ready" if job.get("argv") else "awaiting_adapter")
        return
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    with (root / "scheduler.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("An existing scheduler owns this manifest")
        event(root, "scheduler_started", gpu=3, capacity=10)
        while not tick(root, 3, 10):
            time.sleep(max(1, args.poll))
        event(root, "queue_finished")


if __name__ == "__main__":
    main()
