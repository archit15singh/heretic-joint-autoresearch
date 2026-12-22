import os, subprocess, sys
jobs=[subprocess.Popen([sys.executable,'-u','worker.py',str(i)],
      env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),TOKENIZERS_PARALLELISM='false')) for i in range(2)]
codes=[p.wait() for p in jobs]
print('EXIT',codes)
if any(codes): raise RuntimeError(codes)
