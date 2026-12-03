"""Offline prompt inference. New course example; not the original unpublished recipe."""
import argparse, json, time
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model', required=True); p.add_argument('--prompt-file', required=True)
    p.add_argument('--lora-path', default=''); p.add_argument('--quantization', default='None')
    p.add_argument('--max-lora-rank', type=int, default=64)
    p.add_argument('--tensor-parallel-size', type=int, default=1); p.add_argument('--pipeline-parallel-size', type=int, default=1)
    p.add_argument('--backend', choices=['mp','ray'], default='mp'); p.add_argument('--max-model-len', type=int, default=2048)
    p.add_argument('--max-tokens', type=int, default=128)
    a=p.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    data=json.loads(Path(a.prompt_file).read_text())
    prompts=[x if isinstance(x,str) else x['prompt'] for x in data]
    if not prompts: raise ValueError('No prompts')
    options=dict(model=a.model,tensor_parallel_size=a.tensor_parallel_size,pipeline_parallel_size=a.pipeline_parallel_size,distributed_executor_backend=a.backend,max_model_len=a.max_model_len,dtype='bfloat16',gpu_memory_utilization=0.8,enable_lora=bool(a.lora_path))
    if a.lora_path: options['max_lora_rank']=a.max_lora_rank
    if a.quantization.lower()!='none': options['quantization']=a.quantization
    llm=LLM(**options)
    tokenizer=llm.get_tokenizer()
    prompts=[tokenizer.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True) for p in prompts]
    params=SamplingParams(temperature=0,max_tokens=a.max_tokens)
    def run(label, adapter=None):
        start=time.perf_counter(); outputs=llm.generate(prompts,params,lora_request=adapter); elapsed=time.perf_counter()-start
        tokens=sum(len(x.outputs[0].token_ids) for x in outputs)
        for i,out in enumerate(outputs): print(f'[{label}] Prompt {i+1}: {out.outputs[0].text}',flush=True)
        print(f'{label}: {len(outputs)} requests, {tokens} output tokens, {elapsed:.3f} s, {tokens/elapsed:.2f} tokens/s')
    run('Base')
    if a.lora_path: run('LoRA',LoRARequest('course-adapter',1,a.lora_path))
    print('ALL INFERENCE COMPLETED SUCCESSFULLY')

if __name__=='__main__': main()
