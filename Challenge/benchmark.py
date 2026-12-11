"""Benchmark of the building-safety methods (Role E).

Two methods exist: ``"baseline_v0"`` (the ported Part 1 code, ``baseline_v0.py``, box computed with
``f(centre) -/+ D_x . half_width``) and ``"baseline_v1"`` (``baseline_v1.py``, same pipeline but the
box is computed by evaluating the dynamics at the two corners of the cell). Both expose the same
API, so they share one measurement function. When the others publish theirs, add them to
``METHODS`` (the spec calls them ``"explicit"`` and ``"local"``); nothing else in this file has to
change as long as they follow the same API, otherwise write a runner like ``run_baseline``.

How it measures
    * ONE PROCESS PER RUN. Peak memory is a maximum over the whole process, so N = 5 run after
      N = 4 in the same process would report N = 5's peak for N = 4 as well (and the memoised
      abstraction would make a second run artificially fast). The parent process only launches
      workers (``python benchmark.py --worker N method``) and collects their JSON line.
    * T_abs  = ``fill_transition_cache()``: building the whole abstraction.
      T_ctrl = ``safety()``: the fixed point, reading the filled cache.
      Both use ``time.perf_counter``. Imports and setting N are not counted.
    * peak_mem_MB = peak resident memory of the whole worker process (includes Python and NumPy,
      about start_mem_MB). The memory of the abstraction itself is roughly peak - start.
    * controllable_pct = 100 * |R| / Nx**N.  iterations = number of Pre applications.
    * The soundness check runs AFTER the timed part. Doing it before would warm the memoised
      abstraction and shorten T_abs. After the fill it only reads the cache.
    * A run that exceeds ``timeout_s`` or the memory cap is recorded with a status instead of
      hanging or freezing the machine. Two guards: RLIMIT_AS inside the worker (Linux only) and a
      watchdog in the parent that polls the worker's memory with ``psutil`` and kills it
      (every platform, needs ``pip install psutil``). On Windows and macOS without psutil only
      the timeout protects you, and ``peak_mem_MB`` is NaN on Windows.
    * ``run_all`` repeats each (N, method), keeps the median of the successful repeats and
      writes ``results.csv``. A failed (N, method) is not repeated.

Usage::

    python benchmark.py                 # N = 3, 4, 5 with 3 repeats, all methods, writes results.csv
    python benchmark.py 3 4 --repeats 1
    python benchmark.py 3 4 --methods baseline_v1   # only some methods
    python benchmark.py --worker 3 baseline_v1      # what a worker does (prints one JSON line)
"""
import argparse
import csv
import importlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time

# ------------------------------------------------------------------------------------------
# Measurement helpers
# ------------------------------------------------------------------------------------------


def peak_memory_mb() -> float:
    """Peak resident memory of this process in MB (NaN if it cannot be measured)."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports kilobytes, macOS reports bytes.
        return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
    except ImportError:                                   # Windows has no `resource`
        try:
            import psutil
            return psutil.Process().memory_info().peak_wset / (1024 * 1024)
        except Exception:
            return float("nan")


def current_memory_mb() -> float:
    """Current resident memory in MB (Linux /proc, else psutil, else NaN)."""
    try:
        with open("/proc/self/statm") as statm:
            return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except OSError:
        pass
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return float("nan")


def hardware_description() -> str:
    """One line: CPU, RAM, OS, Python and NumPy versions."""
    import numpy
    try:
        ram = f"{os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024 ** 3:.1f} GB RAM"
    except (ValueError, OSError, AttributeError):       # Windows has no sysconf
        try:
            import psutil
            ram = f"{psutil.virtual_memory().total / 1024 ** 3:.1f} GB RAM"
        except ImportError:
            ram = "RAM unknown"
    cpu = platform.processor() or platform.machine()
    return (f"{cpu}, {os.cpu_count()} cores, {ram}, {platform.system()} {platform.release()}, "
            f"Python {platform.python_version()}, NumPy {numpy.__version__}")


def limit_memory(limit_mb: int) -> None:
    """Make allocations fail with MemoryError beyond ``limit_mb`` (Linux only, best effort)."""
    if os.environ.get("BENCHMARK_NO_RLIMIT"):       # testing hook: leave only the psutil watchdog
        return
    try:
        import resource
        limit = limit_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, ValueError, OSError):
        pass


# ------------------------------------------------------------------------------------------
# Methods. Each takes N and returns the measured values; it runs INSIDE a worker process.
# ------------------------------------------------------------------------------------------
def run_baseline(module_name: str, N: int) -> dict:
    """Time a baseline module: fill the abstraction (T_abs), then safety (T_ctrl).

    ``module_name`` is imported INSIDE the worker, so a worker only ever loads the one method it
    measures (their memory and caches never mix).
    """
    import numpy as np
    b = importlib.import_module(module_name)

    b.set_number_of_rooms(N)
    start_mem = current_memory_mb()

    t0 = time.perf_counter()
    entries = b.fill_transition_cache()
    t1 = time.perf_counter()
    R, iterations = b.safety()
    t2 = time.perf_counter()
    peak = peak_memory_mb()

    # Soundness on the filled cache (see module docstring for why it is after the timing).
    rng = np.random.default_rng(0)
    violations = 0
    for _ in range(5000):
        symbolic_state = int(rng.integers(0, b.Nx ** N))
        symbolic_command = int(rng.integers(0, b.Nu ** N))
        successors = b.transition_function(symbolic_state, symbolic_command)
        if not successors:
            continue
        lower, upper = b.get_cell_bounds(symbolic_state)
        next_state = b.system_dynamics(rng.uniform(lower, upper),
                                       b.concretization_interface(symbolic_command))
        inside = not (np.any(next_state < b.x_min - b.eps) or np.any(next_state > b.x_max + b.eps))
        if not inside or b.abstraction_interface(np.clip(next_state, b.x_min, b.x_max)) not in successors:
            violations += 1

    return {
        "status": "ok",
        "states": b.Nx ** N,
        "inputs": b.Nu ** N,
        "cache_entries": entries,
        "T_abs": t1 - t0,
        "T_ctrl": t2 - t1,
        "peak_mem_MB": peak,
        "start_mem_MB": start_mem,
        "controllable_pct": 100 * len(R) / b.Nx ** N,
        "iterations": iterations,
        "soundness_violations": violations,
    }


def run_baseline_v0(N: int) -> dict:
    return run_baseline("baseline_v0", N)


def run_baseline_v1(N: int) -> dict:
    return run_baseline("baseline_v1", N)


METHODS = {"baseline_v0": run_baseline_v0,
           "baseline_v1": run_baseline_v1}      # add "explicit", "local" here when they exist


# ------------------------------------------------------------------------------------------
# Worker / orchestrator
# ------------------------------------------------------------------------------------------
def worker(N: int, method: str, memory_cap_mb: int) -> None:
    """Entry point of a worker process: run one measurement and print it as one JSON line."""
    limit_memory(memory_cap_mb)
    try:
        result = METHODS[method](N)
    except MemoryError:
        result = {"status": "out_of_memory"}
    print(json.dumps(result))


def run(N: int, method: str = "baseline_v0", timeout_s: int = 600, memory_cap_mb: int = 4096) -> dict:
    """One measurement in a fresh process.

    Args:
        N: number of rooms.
        method: key of ``METHODS``.
        timeout_s: kill the worker after this many seconds (status ``timeout``).
        memory_cap_mb: address-space cap of the worker (status ``out_of_memory``), Linux only.

    Returns:
        Dict with keys N, method, status, states, inputs, T_abs, T_ctrl, peak_mem_MB,
        controllable_pct, iterations, hardware, plus start_mem_MB, cache_entries and
        soundness_violations. On failure only N, method, status and hardware are meaningful.
    """
    base = {"N": N, "method": method, "hardware": hardware_description()}
    command = [sys.executable, os.path.abspath(__file__), "--worker", str(N), method,
               "--memory-cap-mb", str(memory_cap_mb)]
    try:
        import psutil
    except ImportError:
        psutil = None

    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            stdout, stderr = process.communicate(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            # Still running: apply the two guards, whatever the platform.
            status = None
            if time.monotonic() > deadline:
                status = "timeout"
            elif psutil is not None:
                try:
                    if psutil.Process(process.pid).memory_info().rss > memory_cap_mb * 1024 * 1024:
                        status = "out_of_memory"
                except psutil.Error:
                    pass
            if status:
                process.kill()
                process.communicate()
                return {**base, "status": status}

    if process.returncode != 0 or not stdout.strip():
        tail = stderr.strip().splitlines()[-1:] or ["no output"]
        return {**base, "status": f"failed: {tail[0][:80]}"}
    return {**base, **json.loads(stdout.strip().splitlines()[-1])}


def memory_guard_available() -> bool:
    """True if a run that eats all the RAM will be stopped: RLIMIT_AS on Linux, or the psutil watchdog."""
    try:
        import psutil  # noqa: F401
        return True
    except ImportError:
        return sys.platform.startswith("linux")


COLUMNS = ["N", "method", "status", "states", "inputs", "T_abs", "T_ctrl", "peak_mem_MB",
           "start_mem_MB", "controllable_pct", "iterations", "cache_entries",
           "soundness_violations", "repeats", "hardware"]


def run_all(Ns: list[int], repeats: int = 3, methods: list[str] | None = None,
            timeout_s: int = 600, memory_cap_mb: int = 4096, path: str = "results.csv") -> None:
    """Measure every (N, method), keep the median of the repeats, write ``path``."""
    if not memory_guard_available():
        print("WARNING: no memory guard on this platform. Run `pip install psutil` first, or a run "
              "that needs more RAM than you have (N = 5) will use it all until the timeout.")
    rows = []
    for method in methods or list(METHODS):
        for N in Ns:
            runs = []
            for repeat in range(repeats):
                result = run(N, method, timeout_s, memory_cap_mb)
                print(f"N={N} {method} repeat {repeat + 1}/{repeats}: {result['status']}", flush=True)
                runs.append(result)
                if result["status"] != "ok":
                    break                                   # a failed configuration is not repeated
            good = [r for r in runs if r["status"] == "ok"]
            if not good:
                rows.append({**runs[-1], "repeats": 0})
                continue
            row = dict(good[0])
            for key in ("T_abs", "T_ctrl", "peak_mem_MB", "start_mem_MB"):
                row[key] = statistics.median(r[key] for r in good)
            row["soundness_violations"] = max(r["soundness_violations"] for r in good)
            row["repeats"] = len(good)
            rows.append(row)

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("Ns", nargs="*", type=int, default=[3, 4, 5])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=600, help="seconds per run")
    parser.add_argument("--memory-cap-mb", type=int, default=4096)
    parser.add_argument("--output", default="results.csv", help="CSV file to write")
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=None,
                        help="methods to measure (default: all)")
    parser.add_argument("--worker", nargs=2, metavar=("N", "METHOD"))
    arguments = parser.parse_args()
    if arguments.worker:
        worker(int(arguments.worker[0]), arguments.worker[1], arguments.memory_cap_mb)
    else:
        run_all(arguments.Ns, arguments.repeats, methods=arguments.methods, timeout_s=arguments.timeout,
                memory_cap_mb=arguments.memory_cap_mb, path=arguments.output)
