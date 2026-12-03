#!/usr/bin/env python3
"""CPU-only closed-loop online benchmark for both OpenAI-compatible servers."""
import argparse, asyncio, csv, json, math, random, statistics, time
from pathlib import Path
import aiohttp


def percentile(values, p):
    if not values: return None
    s=sorted(values); x=(len(s)-1)*p/100; lo=math.floor(x); hi=math.ceil(x)
    return s[lo]+(s[hi]-s[lo])*(x-lo)


def metrics(values, name):
    v=[1000*x for x in values]
    return {f'{k}_{name}_ms': val for k,val in [('mean',statistics.mean(v) if v else None),('p50',percentile(v,50)),('p90',percentile(v,90)),('p95',percentile(v,95)),('p99',percentile(v,99))]}


async def request(session, a, model, prompt, i):
    payload={'model':model,'prompt':prompt,'max_tokens':a.osl,'temperature':0.0,'ignore_eos':True,'stream':True,'stream_options':{'include_usage':True}}
    start=time.perf_counter(); first=None; last=None; usage=None; done=False; finished=False; intervals=[]
    try:
        async with session.post(a.base_url+'/v1/completions',json=payload,allow_redirects=False) as resp:
            if resp.status!=200: raise RuntimeError(f'HTTP {resp.status}: {(await resp.text())[:500]}')
            async for raw in resp.content:
                now=time.perf_counter(); line=raw.decode().strip()
                if not line.startswith('data:'): continue
                data=line[5:].strip()
                if data=='[DONE]': done=True; break
                event=json.loads(data)
                if event.get('error'): raise RuntimeError(str(event['error']))
                if event.get('usage'): usage=event['usage']
                choices=event.get('choices') or []
                if not choices: continue
                c=choices[0]; text=c.get('text'); reason=c.get('finish_reason')
                if reason is not None: finished=True
                if text is None or (not text and reason is not None): continue
                if first is None: first=now
                elif last is not None: intervals.append(now-last)
                last=now
        end=time.perf_counter()
        if not (done or finished) or first is None or usage is None: raise RuntimeError('Incomplete stream or missing token usage')
        n_in=int(usage['prompt_tokens']); n_out=int(usage['completion_tokens'])
        if n_out<=0: raise RuntimeError('Zero output tokens')
        return dict(id=i,success=True,input_tokens=n_in,output_tokens=n_out,ttft=first-start,tpot=(end-first)/(n_out-1) if n_out>1 else None,e2el=end-start,itl=intervals)
    except Exception as exc:
        return dict(id=i,success=False,error=repr(exc))


async def workload(session,a,model,prompts,concurrency):
    sem=asyncio.Semaphore(concurrency)
    async def worker(i,p):
        async with sem: return await request(session,a,model,p,i)
    start=time.perf_counter(); results=await asyncio.gather(*(worker(i,p) for i,p in enumerate(prompts)))
    return results,time.perf_counter()-start


def aggregate(results,duration,c,a):
    ok=[r for r in results if r['success']]; n_in=sum(r['input_tokens'] for r in ok); n_out=sum(r['output_tokens'] for r in ok)
    d=dict(framework=a.framework,job_id=a.job_id,concurrency=c,requests=len(results),successful=len(ok),failed=len(results)-len(ok),duration_s=duration,total_input_tokens=n_in,total_output_tokens=n_out,request_throughput=len(ok)/duration,output_tok_s=n_out/duration,total_tok_s=(n_in+n_out)/duration,length_mismatches=sum(r['input_tokens']!=a.isl or r['output_tokens']!=a.osl for r in ok))
    for name in ('ttft','tpot','e2el'): d.update(metrics([r[name] for r in ok if r[name] is not None],name))
    d.update(metrics([x for r in ok for x in r['itl']],'itl'))
    return d


async def main(a):
    a.base_url=a.base_url.rstrip('/')
    vocab=json.loads(a.tokenizer.read_text()); ids=sorted(set(vocab['model']['vocab'].values())-{t['id'] for t in vocab.get('added_tokens',[])})
    if not ids: raise ValueError('No regular token IDs')
    rng=random.Random(a.seed)
    # Repeat the identical measured workload at every concurrency and framework.
    prompts=[rng.choices(ids,k=a.isl) for _ in range(a.requests)]
    warmup=[rng.choices(ids,k=a.isl) for _ in range(a.warmup)]
    a.output.mkdir(parents=True,exist_ok=True)
    summary=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300,connect=10),connector=aiohttp.TCPConnector(limit=max(a.concurrency)),trust_env=False) as session:
        async with session.get(a.base_url+'/v1/models') as resp:
            resp.raise_for_status(); model=(await resp.json())['data'][0]['id']
        meta={**vars(a),'tokenizer':str(a.tokenizer),'output':str(a.output),'model_id':model,'note':'closed-loop; ITL is inter-stream-event estimate; TPOT includes terminal overhead'}
        (a.output/'metadata.json').write_text(json.dumps(meta,indent=2))
        for c in a.concurrency:
            print(f'Concurrency {c}: warmup',flush=True)
            if warmup:
                w,_=await workload(session,a,model,warmup,min(c,len(warmup)))
                if any(not x['success'] for x in w): raise RuntimeError(f'Warmup failed: {w}')
            results,duration=await workload(session,a,model,prompts,c)
            row=aggregate(results,duration,c,a); summary.append(row)
            (a.output/f'concurrency_{c}.json').write_text(json.dumps(row,indent=2))
            (a.output/f'requests_{c}.json').write_text(json.dumps(results,indent=2))
            with (a.output/'summary.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
            print(json.dumps(row,indent=2),flush=True)
            if row['failed'] or row['length_mismatches']:
                print('WARNING: failures or length mismatches; do not use for fair comparisons.',flush=True)
                for x in results:
                    if not x['success']: print(x,flush=True)
                raise RuntimeError('Benchmark validation failed; inspect saved results')
    print(f'Completed. Results in {a.output}')


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url',default='http://127.0.0.1:8000'); p.add_argument('--tokenizer',required=True,type=Path); p.add_argument('--output',required=True,type=Path)
    p.add_argument('--framework',choices=['vllm','trtllm'],required=True); p.add_argument('--job-id',default='manual')
    p.add_argument('--isl',type=int,default=512); p.add_argument('--osl',type=int,default=128); p.add_argument('--requests',type=int,default=32); p.add_argument('--warmup',type=int,default=2); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--concurrency',type=int,nargs='+',default=[1,4,8,16])
    a=p.parse_args()
    if min(a.isl,a.osl,a.requests,*a.concurrency)<=0 or a.warmup<0 or len(set(a.concurrency))!=len(a.concurrency): p.error('Positive lengths/counts and distinct positive concurrency required')
    if max(a.concurrency)>a.requests: p.error('Concurrency cannot exceed request count')
    return a

if __name__=='__main__': asyncio.run(main(parse_args()))
