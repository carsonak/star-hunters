"""Shared modular helpers for the Star Hunters stress-test and resource-profiling suite."""

from __future__ import annotations

from lib.host import (
    apply_cpu_affinity,
    compute_dynamic_coadd_workers,
    copy_db_group,
    percentiles,
    pick_free_port,
    probe_host_resources,
    select_physical_first_cpus,
    unlink_db_group,
)
from lib.http_load import fetch_patch_and_frames, summarize_endpoints, timed_get
from lib.instrumentation import (
    compute_function_stats_delta,
    instrument_backend_functions,
    instrument_cache,
    register_bench_stats_route,
    seed_benchmark_ephemeris,
)
from lib.paths import (
    BENCH_DIR,
    DATA_DIR,
    DEFAULT_BACKEND_DIR,
    RESULTS_DIR,
    ensure_runtime_dirs,
    resolve_backend_dir,
)
from lib.telemetry import ProcTelemetrySampler
from lib.upstream_replay import (
    ReplayCorpus,
    ReplayServerProcess,
    install_loopback_upstream_redirect,
    rewrite_upstream_url,
    run_replay_server_blocking,
)

__all__ = [
    "BENCH_DIR",
    "DATA_DIR",
    "DEFAULT_BACKEND_DIR",
    "RESULTS_DIR",
    "ProcTelemetrySampler",
    "ReplayCorpus",
    "ReplayServerProcess",
    "apply_cpu_affinity",
    "compute_dynamic_coadd_workers",
    "compute_function_stats_delta",
    "copy_db_group",
    "ensure_runtime_dirs",
    "fetch_patch_and_frames",
    "install_loopback_upstream_redirect",
    "instrument_backend_functions",
    "instrument_cache",
    "percentiles",
    "pick_free_port",
    "probe_host_resources",
    "register_bench_stats_route",
    "resolve_backend_dir",
    "rewrite_upstream_url",
    "run_replay_server_blocking",
    "seed_benchmark_ephemeris",
    "select_physical_first_cpus",
    "summarize_endpoints",
    "timed_get",
    "unlink_db_group",
]
