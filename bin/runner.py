"""Run the job lines of a file on a few GPUs, one job per GPU at a time; each job's output goes to logs/<n>.log.

    python bin/runner.py jobs.txt 6,4 [--logs logs]

A job is a shell line (chain steps with &&). Jobs skip their own finished work (embed.py on meta.json, benchmark.py
on its run JSON), so a stopped runner is relaunched as is.
"""
import argparse
import os
import queue
import shlex
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("gpus")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--cpus", default=None, help="first CPU of worker 0's block of 8, e.g. 176; jobs see 8 CPUs")
    ap.add_argument("--mem", default=None, help="RAM limit of each job's cgroup, e.g. 32G (systemd-run --user --scope)")
    args = ap.parse_args()
    os.makedirs(args.logs, exist_ok=True)
    with open(args.jobs) as jobs:
        lines = [line.strip() for line in jobs if line.strip() and not line.lstrip().startswith("#")]
    todo: queue.Queue = queue.Queue()
    for i, line in enumerate(lines):
        todo.put((i, line))
    lock = threading.Lock()
    failed = threading.Event()

    def worker(gpu: str, cpus: str):
        while True:
            try:
                i, line = todo.get_nowait()
            except queue.Empty:
                return
            started = time.time()
            with open(os.path.join(args.logs, f"{i:05d}.log"), "w") as log:
                command = f"taskset -c {cpus} bash -c {shlex.quote(line)}" if cpus else line
                if args.mem:
                    command = (f"systemd-run --user --scope --quiet -p MemoryMax={args.mem} -p MemorySwapMax=0 "
                               f"bash -c {shlex.quote(command)}")
                code = subprocess.run(command, shell=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                                      stdout=log, stderr=subprocess.STDOUT).returncode
            if code:
                failed.set()
            with lock:
                print(f"{time.strftime('%m-%d %H:%M:%S')} gpu{gpu} job {i} exit {code} {time.time() - started:.0f}s "
                      f"| {line[:160]}", flush=True)

    gpus = args.gpus.split(",")
    blocks = [f"{int(args.cpus) + 8 * i}-{int(args.cpus) + 8 * i + 7}" if args.cpus else "" for i in range(len(gpus))]
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        workers = [pool.submit(worker, gpu, block) for gpu, block in zip(gpus, blocks)]
        for future in workers:
            future.result()
    if failed.is_set():
        raise SystemExit("Some jobs failed. Check the per-job logs.")


if __name__ == "__main__":
    main()
