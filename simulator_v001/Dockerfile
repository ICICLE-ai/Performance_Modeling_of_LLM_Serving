# ═══════════════════════════════════════════════════════════════════════════
# simulator_v001 image — CPU-only vLLM inference simulator (mocked kernels)
#
# Base: the official prebuilt vLLM image for the exact version the simulator
# patches (vllm 0.19.1 + torch 2.10 cu128 + python 3.12). vllm is never
# pip-installed; it ships inside the base. The CUDA stack is inert — the
# simulator mocks every kernel, so no GPU, no nvidia runtime, no --gpus.
#
# Build (from this folder):
#   docker build -t llm-infer-simulator:v001 .
#
# DEMO (baked-in resource folder; everything lands in ./out):
#   docker run --rm -v "$PWD/out":/out llm-infer-simulator:v001
#
# The entrypoint is run.py: server from the resource folder → AIPerf trace
# replay → shutdown. Arguments after the image name replace the default CMD,
# e.g. to run a mounted resource folder of your own:
#   docker run --rm -v "$PWD/my_resource":/resource -v "$PWD/out":/out \
#     llm-infer-simulator:v001 \
#     --resource-path /resource --sim-output-dir /out
#
# Shell instead of the demo:
#   docker run --rm -it --entrypoint bash llm-infer-simulator:v001
# ═══════════════════════════════════════════════════════════════════════════

FROM vllm/vllm-openai:v0.19.1

# Cost-model stack, pinned to the reference conda env (A100_vllm0190).
# Plain wheels — nothing compiles. torch / transformers / numpy / pyyaml /
# fastapi / uvicorn / requests already ship with the base image.
# The base image's blinker 1.4 is a distutils install that pip cannot
# uninstall; aiperf's dependency chain needs a newer one, so overwrite it
# in place first.
RUN pip install --no-cache-dir --ignore-installed blinker && \
    pip install --no-cache-dir \
        xgboost==3.3.0 \
        scikit-learn==1.9.0 \
        pandas==2.3.3 \
        joblib==1.5.3 \
        treelite==4.7.2 \
        aiperf==0.12.0

# vllm's C extension links against the CUDA DRIVER library (libcuda.so.1),
# which only exists on hosts with a GPU driver. The toolkit's stub provides
# the symbols, which is all the import needs — the simulator mocks every
# kernel, so no CUDA call ever runs.
RUN stub="$(find /usr -name 'libcuda.so*' -path '*stubs*' 2>/dev/null | head -n 1)" \
    && test -n "$stub" \
    && ln -s "$stub" /usr/lib/x86_64-linux-gnu/libcuda.so.1 \
    && ldconfig

# The code imports itself as the `simulator_v001` package — this folder
# becomes /workspace/simulator_v001 and /workspace goes on PYTHONPATH.
# The demo resource folder rides along, fully self-contained (regressors,
# calibration, configs, trace, and the HuggingFace config + tokenizer in
# hf_cache/, so the demo needs no network).
WORKDIR /workspace
COPY . /workspace/simulator_v001
ENV PYTHONPATH=/workspace

# Single-thread the math libs for the per-operator regressors (the predict
# pool manages its own parallelism; thread pools add ~30x per-call cost).
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Default output dir (mount -v "$PWD/out":/out to keep the results).
RUN mkdir -p /out

ENTRYPOINT ["python3", "/workspace/simulator_v001/run.py"]
CMD ["--resource-path", "/workspace/simulator_v001/demos/cardinal_PowerMoE-3b_azure_code", \
     "--sim-output-dir", "/out"]
