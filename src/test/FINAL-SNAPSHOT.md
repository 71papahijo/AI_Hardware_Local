# Final SmallVTA and SmallTVM snapshot

The source base is GitHub branch `4` at
`bb11f1a30aad3444e34477e9918bb658c141b9e4`, matching the backed-up
`SmallTVM-branch4` checkout. The four `Test*_*.py` SPI calibration
scripts and the final benchmark records in `results/` came from the
attached backup. The active reliability and batching scripts are the
tracked branch 4 versions.

## FPGA and Pi

- `rtl/`, `icezero.pcf`, and `Makefile` describe the FPGA design and build.
- `release/smallvta-v4.bin` is the prebuilt V4 bitstream. Both backup
  checkouts have this exact binary. Run `sha256sum -c release/SHA256SUMS`
  from the project root to verify it.
- `v4.py` is the Raspberry Pi SPI driver. It checks the board signature,
  version 4, and eight MAC lanes. This identifies the protocol and does
  not read back the image currently stored on the hardware.
- `smalltvm.py`, `smalltvm_cost.py`, and `smalltvm_compiler.py` implement
  dispatch, cost estimation, scheduling, and fusion.

## Saved results

| File or directory in results/ | Contents |
| --- | --- |
| v4_hardware_20261215_110430/ | SPI and single-GEMM sweeps with 100 trials per point, and five trials per repeat length |
| reliability.csv | Separate workload correctness suite with ten trials per case |
| batch_scaling.csv | Sequential and batched execution |
| cpu_vs_fpga_3750000.csv | Separate NumPy versus FPGA comparison used in the presentation |
| penalty_20261215_094443_233132/ | SPI calibration measurements and fitted cost model |
| smalltvm_20261215_102435_654068/ | Scheduling and held-out evaluation |
| compiler_unseen.csv | Unseen graphs and shared-weight fusion |
| pytorch_final.txt | Measured medians for CPU, FPGA, and automatic placement |

For a CPU smoke test from the project root, run:

```bash
PYTHONPATH=. python3 SmallTVM_PyTorch_Demo/run_torch_smalltvm.py \
  SmallTVM_PyTorch_Demo/torch_tile_model.npz --policy CPU --runs 5
```

For SPI calibration on a Pi with the V4 board connected, run:

```bash
python3 Test4_Residency_Penalty.py --hz 3750000 --runs 30
```

Use README.md for the hardware benchmark and build procedures.
