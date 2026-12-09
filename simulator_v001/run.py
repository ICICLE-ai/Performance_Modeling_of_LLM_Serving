#!/usr/bin/env python3
"""All-in-one simulator run from a self-contained resource folder.

    python run.py --resource-path RESOURCE --sim-output-dir OUT

The resource folder (e.g. demos/cardinal_PowerMoE-3b_azure_code) must contain:

    run_config.yml            serving config + SIM_* switches + trace name
    regressors_map.yml        cluster -> regressor folder (resource-relative)
    cluster/cluster_model.joblib
    cluster/summary.csv       cluster-level calibration
    regressors/cluster_N/     per-cluster operator regressors
    step_error_regressors/    step-error / gap-power regressors
    configs/infer_columns_config.yml
    configs/model_archi_configs.yml
    configs/*_fixed_operator_costs.yml
    shape_compute/<model>.py
    <trace>.jsonl             the trace run_config.yml names

Flow: build the server command from the folder, launch it in the
background, wait for /health, replay the trace with AIPerf, shut the
server down. The regressors map is generated at run time from the
folders actually present, so the resource folder works from any path.

Outputs under --sim-output-dir:
    rank_N.csv                per-rank step CSVs (the simulator's result)
    aiperf/                   AIPerf artifacts (metrics, per-request records)
    sim-server.log            server log
"""

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

import yaml

HEALTH_TIMEOUT_S = 180


def single_match(folder: str, pattern: str) -> str:
    names = sorted(n for n in os.listdir(folder) if re.fullmatch(pattern, n))
    if len(names) != 1:
        sys.exit(f"[run] expected exactly one {pattern} in {folder}, found {names}")
    return os.path.join(folder, names[0])


def wait_for_health(url: str, server: subprocess.Popen, log_path: str) -> None:
    deadline = time.time() + HEALTH_TIMEOUT_S
    while time.time() < deadline:
        if server.poll() is not None:
            break
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(2)
    print(f"[run] server not ready in {HEALTH_TIMEOUT_S}s; last log lines:",
          file=sys.stderr)
    with open(log_path) as f:
        sys.stderr.writelines(f.readlines()[-30:])
    if server.poll() is None:
        server.send_signal(signal.SIGINT)
    sys.exit(1)


def stop_server(server: subprocess.Popen) -> None:
    if server.poll() is not None:
        return
    server.send_signal(signal.SIGINT)
    try:
        server.wait(timeout=15)
    except subprocess.TimeoutExpired:
        print("[run] server still alive after 15s; killing it", file=sys.stderr)
        server.kill()
        server.wait()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resource-path", required=True,
                        help="self-contained resource folder (see docstring)")
    parser.add_argument("--sim-output-dir", required=True,
                        help="where rank CSVs, AIPerf artifacts and logs land")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    resource = os.path.abspath(args.resource_path)
    out_dir = os.path.abspath(args.sim_output_dir)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(resource, "run_config.yml")) as f:
        config = yaml.safe_load(f)

    configs_dir = os.path.join(resource, "configs")
    # The map's values are relative to the resource folder; the server is
    # launched WITH the resource folder as its working directory (below),
    # so the file is used as it is — nothing is generated.
    map_path = os.path.join(resource, "regressors_map.yml")
    trace_path = os.path.join(resource, config["trace"])
    if not os.path.isfile(trace_path):
        sys.exit(f"[run] trace not found: {trace_path}")
    if shutil.which("aiperf") is None:
        sys.exit("[run] aiperf not found on PATH (pip install aiperf)")

    # Environment: run_config env entries, unless already set outside.
    env = os.environ.copy()
    for key, value in (config.get("env") or {}).items():
        env.setdefault(key, str(value))
    # Bundled HuggingFace cache (config + tokenizer), relative to the
    # resource folder; used by both the server and the AIPerf tokenizer.
    if config.get("hf_home"):
        env.setdefault("HF_HOME", os.path.join(resource, config["hf_home"]))
    # Make the simulator package importable no matter where run.py is called
    # from: its parent directory goes on PYTHONPATH.
    package_dir = os.path.dirname(os.path.abspath(__file__))
    package_parent = os.path.dirname(package_dir)
    package_name = os.path.basename(package_dir)
    env["PYTHONPATH"] = package_parent + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    server_cmd = [
        sys.executable, "-u", "-m", f"{package_name}.server",
        "--host", args.host,
        "--port", str(args.port),
        "--model", config["model"],
        "--max-num-seqs", str(config["max_num_seqs"]),
        "--dp", str(config["dp"]),
        "--tp", str(config["tp"]),
        "--pp", str(config["pp"]),
        "--num-blocks", str(config["num_blocks"]),
        "--max-num-batched-tokens", str(config["max_num_batched_tokens"]),
        "--sim-output-dir", out_dir,
        "--cluster-model", os.path.join(resource, "cluster", "cluster_model.joblib"),
        "--regressors-map", map_path,
        "--cluster-calibration", os.path.join(resource, "cluster", "summary.csv"),
        "--step-error-regressors", os.path.join(resource, "step_error_regressors"),
        "--regressor-folder", os.path.join(resource, "regressors", "cluster_0"),
        "--shape-compute-folder", os.path.join(resource, "shape_compute"),
        "--operator-config", os.path.join(configs_dir, "infer_columns_config.yml"),
        "--archi-config", os.path.join(configs_dir, "model_archi_configs.yml"),
        "--fixed-cost-config", single_match(configs_dir, r".*_fixed_operator_costs\.yml"),
    ]
    if config.get("max_model_len"):
        server_cmd += ["--max-model-len", str(config["max_model_len"])]
    if config.get("hf_overrides"):
        server_cmd += ["--hf-overrides", config["hf_overrides"]]
    if config.get("ep"):
        server_cmd += ["--ep"]
    if config.get("prefix_caching"):
        server_cmd += ["--prefix-caching"]

    aiperf_config = config.get("aiperf") or {}
    aiperf_dir = os.path.join(out_dir, "aiperf")
    os.makedirs(aiperf_dir, exist_ok=True)
    client_cmd = [
        "aiperf", "profile",
        "--model", config["model"],
        "--tokenizer", config["model"],
        "--url", f"http://{args.host}:{args.port}",
        "--endpoint-type", aiperf_config.get("endpoint_type", "completions"),
        "--input-file", trace_path,
        "--custom-dataset-type", "mooncake_trace",
        "--ui", "none",
        # The simulator is CPU-only; without this AIPerf probes localhost:9400
        # for a DCGM exporter and hangs at shutdown when one answers with
        # records its schema cannot parse (seen on ascend debug-quad nodes).
        "--no-gpu-telemetry",
        "--output-artifact-dir", aiperf_dir,
    ]
    if aiperf_config.get("fixed_schedule", True):
        client_cmd += ["--fixed-schedule"]
    if aiperf_config.get("streaming"):
        client_cmd += ["--streaming"]
    if aiperf_config.get("concurrency"):
        client_cmd += ["--concurrency", str(aiperf_config["concurrency"])]
    if aiperf_config.get("ignore_eos", True):
        client_cmd += ["--extra-inputs", "ignore_eos:true"]

    log_path = os.path.join(out_dir, "sim-server.log")
    print(f"[run] resource:       {resource}")
    print(f"[run] model:          {config['model']}  "
          f"dp/tp/pp={config['dp']}/{config['tp']}/{config['pp']}")
    print(f"[run] endpoint:       http://{args.host}:{args.port}")
    print(f"[run] output dir:     {out_dir}")
    print(f"[run] trace:          {trace_path}")
    print(f"[run] server log:     {log_path}")
    print(f"[run] server cmd:     {' '.join(server_cmd)}")
    print(f"[run] client cmd:     {' '.join(client_cmd)}")

    with open(log_path, "w") as log:
        server = subprocess.Popen(server_cmd, stdout=log, stderr=log, env=env,
                                  cwd=resource)
    print(f"[run] server pid={server.pid}; waiting for /health ...")
    wait_for_health(f"http://{args.host}:{args.port}/health", server, log_path)
    print("[run] server ready")

    client_rc = subprocess.run(client_cmd, env=env).returncode
    print(f"[run] aiperf exit code: {client_rc}")
    stop_server(server)
    print("[run] server stopped")

    rank_csvs = sorted(n for n in os.listdir(out_dir)
                       if re.fullmatch(r"rank_\d+\.csv", n))
    if not rank_csvs:
        sys.exit(f"[run] FAILED — no rank CSVs in {out_dir} (see {log_path})")
    for name in rank_csvs:
        path = os.path.join(out_dir, name)
        with open(path) as f:
            lines = sum(1 for _ in f)
        print(f"[run] {path}: {lines} lines")
    sys.exit(client_rc)


if __name__ == "__main__":
    main()
