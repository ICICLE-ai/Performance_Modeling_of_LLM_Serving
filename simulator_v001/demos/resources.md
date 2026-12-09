# Resource Folder Layout

A resource folder is a fully self-contained package for one simulation demo.
`run.py` takes it as `--resource-path` and builds every server / AIPerf argument
from it, so nothing outside the folder is needed (works offline, on any machine,
inside or outside the container):

```bash
python run.py --resource-path demos/cardinal_PowerMoE-3b_azure_code --sim-output-dir <out>
```

Same thing from the Docker image (`run.py` is the ENTRYPOINT; arguments after
the image name go straight to it):

```bash
docker load -i llm-infer-simulator_v001.tar.gz
docker run --rm -v "$PWD/out":/out llm-infer-simulator:v001 \
    --resource-path /workspace/simulator_v001/demos/cardinal_PowerMoE-3b_azure_code \
    --sim-output-dir /out
```

Results land in `./out/` on the host. To run a resource folder that is NOT
baked into the image, bind-mount it and point `--resource-path` at the mount:

```bash
docker run --rm -v /path/to/my_resources:/resources -v "$PWD/out":/out \
    llm-infer-simulator:v001 \
    --resource-path /resources --sim-output-dir /out
```

Example: `demos/cardinal_PowerMoE-3b_azure_code/` (cardinal cluster,
PowerMoE-3b, Azure code trace). To make a new demo, copy this structure and
replace the files.

## Directory layout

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

## Required files

### Entry configuration (read by run.py)

| File | Purpose |
|---|---|
| `run_config.yml` | The demo's master config: model name, tp/pp/dp, num_blocks, max_model_len, hf_overrides, `env:` block with SIM_* simulator switches, `hf_home:`, trace file name, and AIPerf options. run.py assembles the full server and aiperf command lines from it. |
| `regressors_map.yml` | Maps each step cluster to its regressor folder (`cluster_N: regressors/cluster_N`). Values are RELATIVE to the resource folder — run.py launches the server with the resource folder as its working directory, so they resolve as-is. |

### Performance / energy models (loaded by the server)

| Path | Purpose |
|---|---|
| `regressors/cluster_0/ ... cluster_4/` | XGBoost regressors, one folder per step cluster. Predict per-step time and energy. |
| `cluster/cluster_model.joblib` | Clustering model: decides which cluster a step belongs to, routing it to the matching regressor folder. |
| `cluster/summary.csv` | Per-cluster calibration table. |
| `step_error_regressors/` | Step-level error-correction models (XGBoost .joblib). The one named by `SIM_STEP_ERROR_MODEL` in `run_config.yml` is used; the rest are alternatives. Also holds `inter_step_power_xgboost.joblib` (inter-step gap power model). |
| `shape_compute/<Model>.py` | Computes per-operator tensor shapes from the model architecture — the regressors' input features. One script per model. |

### Static configs (`configs/`, loaded by the server)

| File | Purpose |
|---|---|
| `infer_columns_config.yml` | Definition of the regressors' input feature columns. |
| `model_archi_configs.yml` | Model architecture parameters (layers, hidden size, number of experts, ...). |
| `*_fixed_operator_costs.yml` | Fixed operator costs measured on the target cluster (run.py picks the single file matching `*_fixed_operator_costs.yml`). |

### Workload data

| Path | Purpose |
|---|---|
| `<trace>.jsonl` | The request trace to replay (mooncake_trace format), named by `trace:` in `run_config.yml`. AIPerf replays it on its original timestamps (`--fixed-schedule`). |
| `hf_cache/` | HuggingFace hub cache holding ONLY the model's config + tokenizer (no weights — the server uses `--load-format dummy`). Lets the demo run fully offline; `hf_home:` in `run_config.yml` points here. |

## Summary

- `run_config.yml` + `regressors_map.yml` tell run.py/server **how to run**;
- `regressors/`, `cluster/`, `step_error_regressors/`, `shape_compute/`, `configs/` are the simulator's **models and parameters**;
- the trace `.jsonl` is the **workload to replay**;
- `hf_cache/` provides the **offline tokenizer/config**.
