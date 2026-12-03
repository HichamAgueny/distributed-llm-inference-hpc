# Online serving

Start with `./submit.sh vllm 1gpu serve`. Inspect the log before connecting. The API binds to 127.0.0.1, port 8000 by default. Use `./utils/connect_server.sh JOBID` and the common benchmark. Repeat on four GPUs and two nodes. The new serving mode has not yet been executed on Olivia; validate before class. Offline jobs do not have a persistent API.
