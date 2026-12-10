"""Sanity check a checkpoint before using it in the demo.

    python3 check_ckpt.py path/to/best.pt

Prints the epoch, the recorded hold-out IoU, the parameter count and whether the
weights match the architecture used by demo_app.py (4-level U-Net, base 32, 1.93 M).
"""
import sys

import torch

import demo_app as A

path = sys.argv[1] if len(sys.argv) > 1 else "best.pt"
ckpt = torch.load(path, map_location="cpu")
print("file        :", path)
if isinstance(ckpt, dict):
    print("keys        :", sorted(ckpt.keys())[:6])
    for k in ("epoch", "val_iou", "val_f1"):
        if k in ckpt:
            print("%-12s: %s" % (k, ckpt[k]))
    state = ckpt.get("model", ckpt)
else:
    state = ckpt

model = A.build_model()
own = model.state_dict()
n_own = sum(v.numel() for v in own.values())
print("this app    : %d tensors, %.2f M parameters" % (len(own), n_own / 1e6))
print("checkpoint  : %d tensors, %.2f M parameters"
      % (len(state), sum(v.numel() for v in state.values() if hasattr(v, "numel")) / 1e6))

missing = [k for k in own if k not in state]
shape_bad = [k for k in own if k in state and tuple(own[k].shape) != tuple(state[k].shape)]
if not missing and not shape_bad:
    model.load_state_dict(state)
    model.eval()
    print("RESULT      : architecture matches - usable for the demo")
else:
    print("RESULT      : MISMATCH")
    if missing:
        print("  missing keys:", missing[:5])
    if shape_bad:
        for k in shape_bad[:5]:
            print("  shape %s: app %s vs file %s" % (k, tuple(own[k].shape), tuple(state[k].shape)))
