#!/usr/bin/env python3
import argparse,csv
from pathlib import Path
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('directories',nargs='+',type=Path); p.add_argument('--output',type=Path,default=Path('results/plots')); a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
for key,label in [('output_tok_s','Output throughput (tokens/s)'),('request_throughput','Request throughput (req/s)'),('mean_ttft_ms','Mean TTFT (ms)'),('p99_ttft_ms','P99 TTFT (ms)'),('mean_tpot_ms','Mean TPOT (ms/token)'),('mean_e2el_ms','Mean E2E (ms)'),('mean_itl_ms','Mean inter-event latency (ms)')]:
    fig,ax=plt.subplots(figsize=(8,5))
    for d in a.directories:
        with (d/'summary.csv').open() as f: rows=sorted(csv.DictReader(f),key=lambda r:int(r['concurrency']))
        valid=[r for r in rows if r[key] and int(r['failed'])==0 and int(r['length_mismatches'])==0]
        ax.plot([int(r['concurrency']) for r in valid],[float(r[key]) for r in valid],marker='o',label=d.name)
    ax.set(xlabel='Client concurrency',ylabel=label,xscale='log'); ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(a.output/f'{key}.png',dpi=160); plt.close(fig)
print(a.output)
