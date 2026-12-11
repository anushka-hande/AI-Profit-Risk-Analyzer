"""Run a command in a container with Render's free-tier limits and report time and peak memory.

Render's free web services get 0.1 CPU and 512 MB. Timing our slow steps under the same limits
early tells us whether they will survive the deploy (PRD ML-5).

A batch job is measured until it finishes. A server never finishes, so pass --ready with a
pattern from the line it prints once it's up, and it's measured until that line.

Run from the project folder (it's mounted at /work inside the container):
    python tools/run_limited.py python:3.11-slim -- python -c "print(sum(range(10**7)))"
    python tools/run_limited.py eclipse-temurin:17-jre --ready "Started \\w+ in" \
        -e SPRING_DATASOURCE_URL=jdbc:postgresql://db:5432/profit_copilot \
        -- java -jar backend/target/backend-0.0.1-SNAPSHOT.jar
"""
import argparse
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
# The network docker compose creates, so the container can reach the database as "db".
COMPOSE_NETWORK = "ai-profit-risk-analyzer_default"
DONE_MARKER = "__run_limited_done__"

# Runs the command, then prints a marker and stays alive, so the memory counter can still be
# read: it disappears with the container.
WRAPPER = f'"$@"; echo "{DONE_MARKER} exit=$?"; sleep 600'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     usage="%(prog)s [options] image -- command ...")
    parser.add_argument("image", help="Docker image to run the command in")
    parser.add_argument("--cpus", default="0.1")
    parser.add_argument("--memory", default="512m")
    parser.add_argument("--ready", help="regex of the line a server prints once it's up")
    parser.add_argument("--timeout", type=int, default=900, help="seconds before giving up")
    parser.add_argument("--network", default=COMPOSE_NETWORK)
    parser.add_argument("--env-file", default=str(PROJECT_DIR / ".env"))
    parser.add_argument("-e", dest="env", action="append", default=[],
                        help="KEY=VALUE, overrides the env file (repeatable)")
    # Everything after "--" is the command, so its own flags never mix with ours.
    argv = sys.argv[1:]
    if "--" not in argv or argv.index("--") == len(argv) - 1:
        parser.error("give the command to run after --")
    split = argv.index("--")
    args = parser.parse_args(argv[:split])
    args.command = argv[split + 1:]
    return args


def docker_run_command(args, name):
    command = ["docker", "run", "-d", "--name", name,
               "--cpus", args.cpus, "--memory", args.memory, "--memory-swap", args.memory,
               "--network", args.network,
               "-v", f"{PROJECT_DIR}:/work", "-w", "/work"]
    if Path(args.env_file).exists():
        command += ["--env-file", args.env_file]
    for pair in args.env:
        command += ["-e", pair]
    return command + [args.image, "sh", "-c", WRAPPER, "sh", *args.command]


def peak_memory_mb(name):
    """Peak memory of the container, from cgroup v2 (Docker Desktop uses it)."""
    result = subprocess.run(["docker", "exec", name, "cat", "/sys/fs/cgroup/memory.peak"],
                            capture_output=True, text=True)
    if result.returncode != 0:
        return None
    return int(result.stdout.strip()) / 1024 / 1024


def watch_output(name, ready, timeout):
    """Stream the container's output until it's ready or done. Returns (seconds, exit code)."""
    started = time.monotonic()
    logs = subprocess.Popen(["docker", "logs", "-f", name], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    # The loop only checks the time when a line arrives, so a silent hang needs a timer.
    timer = threading.Timer(timeout, logs.kill)
    timer.start()
    try:
        for line in logs.stdout:
            elapsed = time.monotonic() - started
            if line.startswith(DONE_MARKER):
                return elapsed, int(line.split("exit=")[1])
            print(line, end="")
            if ready and re.search(ready, line):
                return elapsed, None
            if elapsed > timeout:
                break
        return time.monotonic() - started, "timeout or the container stopped"
    finally:
        timer.cancel()
        logs.kill()


def main():
    args = parse_args()
    name = f"run-limited-{uuid.uuid4().hex[:8]}"
    # Docker's messages stay visible: the first run of an image downloads it, which can take minutes.
    started = subprocess.run(docker_run_command(args, name), stdout=subprocess.DEVNULL)
    if started.returncode != 0:
        sys.exit("docker run failed (see the message above)")
    try:
        seconds, outcome = watch_output(name, args.ready, args.timeout)
        peak = peak_memory_mb(name)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)

    print(f"\n--- limits: {args.cpus} CPU, {args.memory} memory")
    print(f"time:        {seconds:.1f} s" + (" (until ready)" if outcome is None else ""))
    print(f"peak memory: {peak:.0f} MB" if peak is not None else "peak memory: unavailable (no cgroup v2)")
    if outcome == 137:
        print("result:      killed, most likely out of memory")
    elif outcome not in (None, 0):
        print(f"result:      failed ({outcome})")
    sys.exit(0 if outcome in (None, 0) else 1)


if __name__ == "__main__":
    main()
