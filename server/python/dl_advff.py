import os, sys
from huggingface_hub import hf_hub_download

out = '/mnt/e/SATYA-V-2.0/server/python/datasets/eval_tmp/advff_all'
os.makedirs(out, exist_ok=True)
p = hf_hub_download('yoctta/advanced_faceforensics', 'adv_ff.tar.gz',
                    repo_type='dataset', local_dir=out)
print('DONE', p)
