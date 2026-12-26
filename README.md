# UNSUP_ObjectCentric_SlotAttention

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `representation.feature_embedding` |
| Learning paradigm (method) | unsupervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 5).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | synthetic multi-object scenes |
| Verdict | **pass** - converged, better than the reference |
| Metric | foreground ARI = **0.7286** (reference: chance / trivial baseline = -0.0001) |
| Training loss, first 10 % → last 10 % | 0.08512 → 0.01694 |
| Compute | 0.133 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

Slot Attention autoencoder (Locatello et al. 2020), own PyTorch code, 6 slots, 3 iterations, spatial broadcast decoder; 20000 training scenes, batch 32; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/phys_train.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/phys_train.py --model slot_attention
python - <<'EOF'
import json; print(json.load(open("runs/phys_slot_attention/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
