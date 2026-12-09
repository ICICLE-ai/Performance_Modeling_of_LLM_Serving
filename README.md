# Performance Modeling of LLM Serving

A CPU-only simulator for performance and energy modeling of LLM inference serving. It mocks vLLM's CUDA execution with learned XGBoost regressors that predict per-step latency and energy, replays production request traces against a real OpenAI-compatible server endpoint via AIPerf, and needs no GPU, no model weights, and no network access. It ships as source (`simulator_v001/`) and as a ready-to-run Docker image.

**Tags:** CI4AI

### License

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## References

- Docker image: [`docker.io/biyaozhang/llm-infer-simulator:v001`](https://hub.docker.com/r/biyaozhang/llm-infer-simulator)
- [vLLM](https://github.com/vllm-project/vllm) — the serving engine whose scheduler and API the simulator reuses (v0.19.1, CUDA kernels mocked)
- [AIPerf](https://pypi.org/project/aiperf/) — the load generator used to replay request traces (mooncake_trace format)
- [ibm-research/PowerMoE-3b](https://huggingface.co/ibm-research/PowerMoE-3b) — the model used by the bundled demo
- [XGBoost](https://xgboost.readthedocs.io/) — the regressor family behind the per-step time/energy predictions

## Acknowledgements

*National Science Foundation (NSF) funded AI institute for Intelligent Cyberinfrastructure with Computational Learning in the Environment (ICICLE) (OAC 2112606)*

## Issue reporting

Please report bugs and feature requests via [GitHub Issues](https://github.com/ICICLE-ai/Performance_Modeling_of_LLM_Serving/issues).

---

# Tutorials

## Run the bundled demo with Docker (recommended)

The demo simulates a PowerMoE-3b deployment on the *cardinal* cluster replaying an Azure code trace. Everything it needs is baked into the image; `run.py` is the image ENTRYPOINT, and arguments after the image name go straight to it:

```bash
docker pull biyaozhang/llm-infer-simulator:v001

docker run --rm -v "$PWD/out":/out biyaozhang/llm-infer-simulator:v001 \
    --resource-path /workspace/simulator_v001/demos/cardinal_PowerMoE-3b_azure_code \
    --sim-output-dir /out
```

The run starts the simulated server, waits for `/health`, replays the bundled trace with AIPerf on its original timestamps, shuts the server down, and exits. Results land in `./out/` on the host (see **Output layout** below).

If you received the image as an exported archive (`llm-infer-simulator_v001.tar.gz`, ~9.3 GB) instead of pulling from Docker Hub, load it first — note the loaded image is named `llm-infer-simulator:v001`, without the `biyaozhang/` prefix:

```bash
docker load -i llm-infer-simulator_v001.tar.gz
docker run --rm -v "$PWD/out":/out llm-infer-simulator:v001 \
    --resource-path /workspace/simulator_v001/demos/cardinal_PowerMoE-3b_azure_code \
    --sim-output-dir /out
```

## Run the demo on an HPC cluster (Slurm + Podman)

On HPC clusters without Docker, rootless Podman works as a drop-in. The Slurm script below loads the exported archive and runs the demo on a compute node — note the Podman storage must live on the node-local disk (`$TMPDIR`), because rootless overlayfs does not work on NFS/GPFS homes, and Slurm jobs have no systemd user session, hence `--cgroup-manager cgroupfs`:

```bash
#!/bin/bash
#SBATCH --job-name=sim_v001_demo_from_tar
#SBATCH --account=<your_account>
#SBATCH --partition=<your_partition>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#
# Demo run from the exported image tar. Submit from the folder holding the
# tar.gz:
#   sbatch run_demo_from_tar.slurm
# Results: ./out/   Job log: ./slurm-<jobid>.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# podman on a compute node: image layers on the node-local disk ($TMPDIR),
# cgroupfs because slurm jobs have no systemd user session.
mkdir -p "$TMPDIR/containers/storage" "$TMPDIR/containers/run" out
PODMAN=(podman --root "$TMPDIR/containers/storage" --runroot "$TMPDIR/containers/run"
        --cgroup-manager cgroupfs --events-backend file)

"${PODMAN[@]}" load --input llm-infer-simulator_v001.tar.gz

"${PODMAN[@]}" run --rm --volume "$PWD/out":/out llm-infer-simulator:v001 \
    --resource-path /workspace/simulator_v001/demos/cardinal_PowerMoE-3b_azure_code \
    --sim-output-dir /out
```

## Run the demo from source

Requires a Python environment with vLLM 0.19.1, xgboost, scikit-learn, pandas, joblib, treelite, and aiperf (see the `pip install` line in `simulator_v001/Dockerfile` for exact versions). The simulator is CPU-only — single-thread the math libraries:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd simulator_v001
python run.py --resource-path demos/cardinal_PowerMoE-3b_azure_code --sim-output-dir <out>
```

---

# How-To Guides

## How to run your own simulation (custom resource folder)

A simulation is fully described by one self-contained *resource folder* (see **Explanation** for its layout). The image is not tied to the bundled demo — bind-mount your folder and point `--resource-path` at the mount:

```bash
docker run --rm -v /path/to/my_resources:/resources -v "$PWD/out":/out \
    biyaozhang/llm-infer-simulator:v001 \
    --resource-path /resources --sim-output-dir /out
```

To create a new resource folder, copy `simulator_v001/demos/cardinal_PowerMoE-3b_azure_code/` and replace its contents: the serving configuration (`run_config.yml`), the trained regressors, the trace, and the HF config/tokenizer cache for your model.

## How to get a resource folder (work in progress)

A resource folder is produced by a **sampling + regressor-build pipeline** that is not part of this release yet:

1. **Sampling** — profile the target model on the target GPU cluster: per-operator latency/energy measurements across systematically varied tensor shapes and batch compositions, plus step-level traces from live serving.
2. **Regressor build** — compute shape features, cluster the sampled steps, train the per-cluster XGBoost time/energy regressors and the step-error / gap-power correction models, and calibrate them against measured runs.

The output of that pipeline is exactly the folder documented under **Resource folder layout** below. Until the pipeline is released, the bundled demo (`simulator_v001/demos/cardinal_PowerMoE-3b_azure_code/` — PowerMoE-3b on the cardinal cluster) is the reference resource folder; for other model/cluster combinations, open a GitHub Issue.

## How to run a different trace against the demo models

Drop your trace (mooncake_trace `.jsonl`) into a copy of the demo folder, set its filename under `trace:` in `run_config.yml`, and run as above. AIPerf replays requests on their original timestamps (`--fixed-schedule`).

---

# Explanation

## What the simulator does

The simulator runs a real vLLM 0.19.1 OpenAI-compatible server in which all CUDA execution is monkey-patched away: model weights are never loaded (`--load-format dummy`) and each engine step is *predicted* instead of executed. Per-operator tensor shapes are computed analytically from the model architecture; a clustering model routes each step to a cluster-specific set of XGBoost regressors that predict step latency and energy, with step-level error-correction and inter-step gap-power models on top. Because the server, scheduler, batching, and HTTP API are real vLLM, replaying a production trace with AIPerf yields realistic request-level latency/throughput together with per-step energy estimates — on a CPU-only machine.

## Resource folder layout

A resource folder is the single input to `run.py` (`--resource-path`). It is fully self-contained — all paths inside it are resource-relative, so it works offline, on any machine, inside or outside the container:

```
cardinal_PowerMoE-3b_azure_code/
├── run_config.yml                 # master config: serving params, SIM_* env, hf_home, trace, aiperf
├── regressors_map.yml             # cluster_N -> regressors/cluster_N (resource-relative paths)
│
├── regressors/                    # per-step time/energy XGBoost regressors
│   ├── cluster_0/
│   ├── ...
│   └── cluster_4/
├── cluster/
│   ├── cluster_model.joblib       # step -> cluster classifier
│   └── summary.csv                # per-cluster calibration
├── step_error_regressors/         # step-level error-correction + inter-step power models
├── shape_compute/
│   └── PowerMoE-3b.py             # per-operator tensor shapes (regressor input features)
│
├── configs/
│   ├── infer_columns_config.yml           # regressor feature-column definitions
│   ├── model_archi_configs.yml            # model architecture parameters
│   └── cardinal_fixed_operator_costs.yml  # fixed operator costs measured on the cluster
│
├── p20s0_azure_code.jsonl         # request trace to replay (mooncake_trace format)
└── hf_cache/                      # HF config + tokenizer only (no weights), offline
```

`run_config.yml` + `regressors_map.yml` tell `run.py` and the server **how to run**; `regressors/`, `cluster/`, `step_error_regressors/`, `shape_compute/`, `configs/` are the simulator's **models and parameters**; the trace `.jsonl` is the **workload to replay**; `hf_cache/` provides the **offline tokenizer/config**.

## Output layout

After a run, `--sim-output-dir` contains:

```
<sim-output-dir>/
├── rank_0.csv                       # per-step simulation results, one CSV per rank
│                                    #   (rank_1.csv, ... when tp/pp/dp > 1): step id,
│                                    #   start/end timestamps, step_time(us), step_energy(uj),
│                                    #   inter_step_gap(us) + gap energy, num_reqs, token counts,
│                                    #   attention shape features, rank/parallelism info
├── sim-server.log                   # full stdout/stderr of the simulator server
└── aiperf/                          # AIPerf client artifacts
    ├── profile_export_aiperf.csv    #   summary metrics table (TTFT, ITL, latency, throughput)
    ├── profile_export_aiperf.json   #   same summary as JSON
    ├── profile_export_console.txt   #   the console summary AIPerf prints
    ├── profile_export.jsonl         #   per-request records (timestamps, in/out tokens, latency)
    ├── server_metrics_export.csv    #   server-side metrics over time
    ├── server_metrics_export.json   #   same as JSON
    └── logs/aiperf.log              #   AIPerf's own log
```

The main scientific output is `rank_N.csv` (per-step time and energy predictions); `aiperf/` gives the request-level latency/throughput view of the same replay.

### `rank_N.csv` structure

One row per engine step. Real sample (first rows of a demo run):

```csv
step,step_start(us),step_end(us),step_time(us),step_energy(uj),inter_step_gap(us),inter_step_gap_energy(uj),num_reqs,total_tokens,world_total_tokens,is_dummy,atten_num_actual_tokens,atten_seqlens_q,atten_seqused_k,atten_block_table_shape,atten_req_blocks,atten_total_req_blocks,atten_total_kv_blocks,global_rank,pp_rank,pp_size,tp_rank,tp_size,dp_rank,dp_size
1,1796195002288039.5,1796195002446721.5,37603.137,11454152.410,,,1,2830,2830,False,2830,[2830],[2830],"[1, 1024]",[177],177,78104,0,0,1,0,1,0,1
2,1796195002450981.8,1796195002495947.0,44888.974,15451889.635,4260.2,1294735.1,6,6157,6157,False,6157,"[2122, 651, 1035, 2327, 21, 1]","[2122, 651, 1035, 2327, 21, 2831]","[6, 1024]","[133, 41, 65, 146, 2, 177]",564,78104,0,0,1,0,1,0,1
3,1796195002496646.2,1796195002534333.2,37606.355,13216497.377,699.2,239827.8,7,3405,3405,False,3405,"[3399, 1, 1, 1, 1, 1, 1]","[3399, 2832, 2123, 652, 1036, 2328, 22]","[7, 1024]","[213, 177, 133, 41, 65, 146, 2]",777,78104,0,0,1,0,1,0,1
```

| Column group | Columns | Meaning |
|---|---|---|
| Step timing / energy | `step`, `step_start(us)`, `step_end(us)`, `step_time(us)`, `step_energy(uj)` | Step id and the predicted execution window, duration (µs) and energy (µJ) of the step |
| Inter-step gap | `inter_step_gap(us)`, `inter_step_gap_energy(uj)` | Idle time since the previous step and the energy predicted for that gap (empty on the first step) |
| Batch composition | `num_reqs`, `total_tokens`, `world_total_tokens`, `is_dummy` | Requests in the batch, tokens processed by this rank / by all ranks, and whether the step is a dummy (no real work) |
| Attention shape features | `atten_num_actual_tokens`, `atten_seqlens_q`, `atten_seqused_k`, `atten_block_table_shape`, `atten_req_blocks`, `atten_total_req_blocks`, `atten_total_kv_blocks` | Per-request query lengths, KV lengths and KV-cache block usage — the shape features the regressors see (lists have one entry per request) |
| Parallelism identity | `global_rank`, `pp_rank`, `pp_size`, `tp_rank`, `tp_size`, `dp_rank`, `dp_size` | Which rank wrote the row and the tp/pp/dp topology |

In the sample above, step 1 is a pure prefill of one 2830-token request; step 2 batches five new prefills with one decode token of the first request (`atten_seqlens_q` ends in `1`); step 3 is mostly decode (six `1`-token entries) plus one new 3399-token prefill.
