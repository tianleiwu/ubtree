"""resume_to_fp32.py <resume dir> <checkpoint of the same step> <out>: the FP32 weights of a training state as a checkpoint"""
import os, shutil, sys
import torch
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
resume, checkpoint, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
dcp_to_torch_save(resume, out + "/state.pt")
state = torch.load(out + "/state.pt", map_location="cpu", weights_only=False)["model"]
os.remove(out + "/state.pt")
rounded = load_file(checkpoint + "/model.safetensors")
missing = set(rounded) ^ set(state)
assert not missing, sorted(missing)[:5]
same = sum(bool((state[k].to(torch.bfloat16) == rounded[k]).all()) for k in rounded)
print(f"{len(rounded)} tensors, {same} equal to the checkpoint after rounding, dtypes {set(v.dtype for v in state.values())}")
assert same == len(rounded)
save_file({k: v.float().contiguous().clone() for k, v in state.items()}, out + "/model.safetensors", metadata={"format": "pt"})
shutil.copy(checkpoint + "/config.json", out)
