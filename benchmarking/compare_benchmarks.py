#!/usr/bin/env python3
import csv,sys
from pathlib import Path
if len(sys.argv)<2: raise SystemExit('Usage: compare_benchmarks.py RESULTS_DIR ...')
print('run,concurrency,output_tok_s,mean_ttft_ms,mean_tpot_ms,mean_e2el_ms')
for path in map(Path,sys.argv[1:]):
    with (path/'summary.csv').open() as f:
        for r in csv.DictReader(f):
            if int(r['failed']) or int(r['length_mismatches']): continue
            print(','.join([path.name]+[r[k] for k in ('concurrency','output_tok_s','mean_ttft_ms','mean_tpot_ms','mean_e2el_ms')]))
