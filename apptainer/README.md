# Containers

Use pre-staged images appropriate for the GPU driver and host architecture. Olivia's Grace CPUs use aarch64. Container builds/pulls belong on site-approved hosts with adequate disk space; do not commit SIFs.

```bash
source setup_env.sh
bash apptainer/tensorrt_llm/pull_container.sh
# Preferred: configure the path to your existing custom vLLM image.
# If you have the actual custom definition:
bash apptainer/vllm/build_container.sh /path/to/custom-vllm.def
# Optional alternative, requires validation:
bash apptainer/vllm/pull_container.sh
```

The helper leaves the default custom image path unchanged; explicitly set `VLLM_IMAGE` to the alternative after testing. Check architecture, CUDA driver compatibility, vLLM/Ray versions, `aiohttp`, host NCCL/OFI load, then run the course preflights. Use `apptainer exec --nv` only inside a GPU allocation when importing GPU frameworks. CPU-only benchmark uses no `--nv`.

The custom vLLM definition was not provided, so it is intentionally not fabricated. See [vLLM Docker documentation](https://docs.vllm.ai/en/v0.12.0/deployment/docker/) and [TensorRT-LLM release container](https://catalog.ngc.nvidia.com/orgs/nvidia/TensorRT-LLM/containers/release/1.2.0rc4).

## Running vLLM with Apptainer on ARM64

Set `PROJECT_ROOT` to the directory where Apptainer and Hugging Face cache files should be stored:

```bash
export PROJECT_ROOT="/cluster/work/projects/nn9997k/$USER"
```

Create the required directories:

```bash
mkdir -p \
    "$PROJECT_ROOT/.cache/apptainer" \
    "$PROJECT_ROOT/.cache/apptainer-tmp" \
    "$PROJECT_ROOT/.cache/huggingface"
```

### Pull the ARM64 Apptainer image

Configure project-local Apptainer cache directories:

```bash
export APPTAINER_CACHEDIR="$PROJECT_ROOT/.cache/apptainer"
export APPTAINER_TMPDIR="$PROJECT_ROOT/.cache/apptainer-tmp"
```

Pull the image:

```bash
nohup apptainer pull --arch arm64 \
    "$PROJECT_ROOT/vllm-openai-arm64.sif" \
    docker://vllm/vllm-openai:nightly-3d7020db2ea8e435eee38150c48bb758d9e34749 \
    > "./pull_vllm.log" 2>&1 &
```

The command runs in the background and writes both standard output and errors to:
```bash
pull_vllm.log
```

To monitor progress:
```bash
tail -f "./pull_vllm.log"
```

To display the background process ID:
```bash
echo $!
```

### Run the vLLM server

Configure the Hugging Face cache:

```bash
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
```

Run the container:

```bash
apptainer run --nv \
    --bind "$HF_HOME:/root/.cache/huggingface" \
    --env "HF_TOKEN=$HF_TOKEN" \
    "$PROJECT_ROOT/vllm-openai-arm64.sif" \
    --model Qwen/Qwen3-0.6B
```

The vLLM server normally listens on port `8000`:

```text
http://localhost:8000
```

For OpenAI-compatible clients, use:

```text
http://localhost:8000/v1
```

### Disable Apptainer's pull cache

To disable Apptainer's layer cache:

```bash
export APPTAINER_DISABLE_CACHE=true
export APPTAINER_TMPDIR="$PROJECT_ROOT/.cache/apptainer-tmp"
```

Then pull the image:

```bash
apptainer pull --arch arm64 \
    "$PROJECT_ROOT/vllm-openai-arm64.sif" \
    docker://vllm/vllm-openai:latest
```

The final SIF image is still written to:

```text
$PROJECT_ROOT/vllm-openai-arm64.sif
```

### Use a temporary Hugging Face cache

To avoid persistent Hugging Face caching:

```bash
export HF_HOME="$PROJECT_ROOT/.tmp/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"

mkdir -p "$HF_HOME"
```

Run the container with the temporary cache:

```bash
apptainer run --nv \
    --bind "$HF_HOME:/root/.cache/huggingface" \
    --env "HF_TOKEN=$HF_TOKEN" \
    "$PROJECT_ROOT/vllm-openai-arm64.sif" \
    --model Qwen/Qwen3-0.6B
```

The model must be downloaded again if the temporary cache is deleted.

