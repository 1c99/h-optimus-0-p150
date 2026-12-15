"""Write the timm state dict the device loads (img_size=224, pos_embed already resampled) as fp32 safetensors.

  python code/scripts/export_weights.py standin    -> data/weights/standin-224.safetensors
  python code/scripts/export_weights.py hoptimus0  -> data/weights/hoptimus0-224.safetensors (needs the gated file)
"""

import hashlib
import json
import sys

import torch
from safetensors.torch import save_file

from tt_hoptimus.reference.hoptimus import DATA, build_model

torch.set_num_threads(4)
name = sys.argv[1]
m = build_model(weights=name)
sd = {k: v.contiguous() for k, v in m.state_dict().items()}
out = DATA / "weights" / f"{name}-224.safetensors"
save_file(sd, str(out), metadata={"source": name})
h = hashlib.sha256()
with open(out, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
        h.update(chunk)
print(json.dumps({"file": out.name, "sha256": h.hexdigest(), "tensors": len(sd),
                  "params": sum(v.numel() for v in sd.values())}))
