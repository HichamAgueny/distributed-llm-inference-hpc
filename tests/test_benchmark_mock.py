#!/usr/bin/env python3
"""Local CPU test; does not require Slurm, CUDA or model weights."""
import argparse, asyncio, csv, importlib.util, json, tempfile
from pathlib import Path
from aiohttp import web
root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('bench',root/'benchmarking/benchmark_serving.py'); bench=importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)

async def models(request): return web.json_response({'data':[{'id':'mock-model'}]})

async def completions(request):
    payload=await request.json(); assert payload['model']=='mock-model' and payload['stream'] and payload['ignore_eos']
    response=web.StreamResponse(headers={'Content-Type':'text/event-stream'}); await response.prepare(request)
    async def emit(event): await response.write(('data: '+json.dumps(event)+'\n\n').encode())
    for _ in range(payload['max_tokens']):
        await asyncio.sleep(.001); await emit({'choices':[{'text':'x','finish_reason':None}]})
    await emit({'choices':[{'text':'','finish_reason':'length'}]})
    await emit({'choices':[],'usage':{'prompt_tokens':len(payload['prompt']),'completion_tokens':payload['max_tokens']}})
    await response.write(b'data: [DONE]\n\n'); await response.write_eof(); return response

async def test():
    app=web.Application(); app.router.add_get('/v1/models',models); app.router.add_post('/v1/completions',completions)
    runner=web.AppRunner(app); await runner.setup(); site=web.TCPSite(runner,'127.0.0.1',0); await site.start()
    port=runner.addresses[0][1]
    try:
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); tokenizer=d/'tokenizer.json'; tokenizer.write_text(json.dumps({'model':{'vocab':{'a':0,'b':1,'c':2}},'added_tokens':[]}))
            args=argparse.Namespace(base_url=f'http://127.0.0.1:{port}',tokenizer=tokenizer,output=d/'out',framework='trtllm',job_id='mock',isl=4,osl=3,requests=4,warmup=1,seed=42,concurrency=[1,2])
            await bench.main(args)
            with (args.output/'summary.csv').open() as f: rows=list(csv.DictReader(f))
            assert len(rows)==2 and all(int(x['successful'])==4 and int(x['length_mismatches'])==0 and int(x['total_output_tokens'])==12 for x in rows)
            assert all(float(x['mean_ttft_ms'])>=0 for x in rows)
            print('MOCK STREAMING BENCHMARK PASSED')
    finally: await runner.cleanup()

if __name__=='__main__': asyncio.run(test())
