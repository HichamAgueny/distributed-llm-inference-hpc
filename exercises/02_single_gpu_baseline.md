# Exercise 2 — Single GPU baseline

**Goal:** establish a baseline for both engines. Start `./submit.sh vllm 1gpu offline` and inspect generated outputs. Start `./submit.sh vllm 1gpu serve`, verify API startup, connect with `./utils/connect_server.sh JOBID`, and run the quick benchmark from the root README. Record metrics and cancel. Repeat with `./submit.sh trtllm 1gpu serve`. Why can a 1B model fit on one GH200? How do offline and online performance measurements differ?
