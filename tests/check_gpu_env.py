import os, socket, torch
print('host:',socket.gethostname(),'visible:',os.environ.get('CUDA_VISIBLE_DEVICES'))
print('torch:',torch.__version__,'CUDA:',torch.version.cuda,'NCCL:',torch.cuda.nccl.version())
print('CUDA available:',torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(i,torch.cuda.get_device_name(i),torch.cuda.get_device_capability(i))
