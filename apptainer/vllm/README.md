# vLLM container

Use the course owner's tested `vllm0.12_cu131_py3.12_arm_custom.sif` and configure `VLLM_IMAGE`. `build_container.sh` takes the original `.def` as an argument; the actual definition is not included. `pull_container.sh` obtains an alternative upstream aarch64 image for validation only.
