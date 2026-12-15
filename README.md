# SmallVTA v4 | IceZero, eight lanes, SPI only

The included release bitstream was built and routed for the same target and pins as the supplied v3 project. Simulations passed here. Physical tests require the Pi and IceZero. This is a synthetic numerical test, not a trained classifier.

## Fast path on the Raspberry Pi

Keep a copy of your known-good v3 binary. The --flash command replaces IceZero boot flash. Use it only on the matching TE0876-02 board and configuration GPIO controller. It uses the original project programmer and existing configuration pins. Inference uses SPI0 CE0 only. The default controller is /dev/gpiochip0. Set CHIP to override if your known-working setup differs. Check the pin map in icezero.pcf and programmer/icezprog.c before flashing a different board.

From the folder containing the ZIP on the Pi, with SPI enabled, make, a C compiler, Python 3, NumPy and spidev installed, run

```bash
unzip SmallVTA-v4.zip
cd SmallVTA-v4
bash run_pi.sh --flash --hz 2000000 --runs 3
```

This verifies the binary checksum, compiles the programmer locally, writes and verifies flash, checks CDONE, verifies signature/version/lanes, runs the CNN first, compares 16 separate and batched GEMMs, and tests repeats up to 10,000. Each passing workload is saved to v4_2000000.csv. Timing excludes verification and cycle reads. The CNN timing includes host preparation, loading weights, transfers, pooling readout and dense scheduling. Repeat timing includes both operands, count, command, polling and raw result. The repeat baseline is a NumPy loop with matching requantization between steps. The 16-tile comparison preloads the shared weight for both paths. Results depend on Linux scheduling, SPI clock and driver.

For another run without rewriting flash, use

```bash
bash run_pi.sh --hz 3000000 --runs 5
```

If signature or correctness fails, retry at 1 MHz, confirm board configuration and save the error. A simulator frequency sweep does not guarantee physical SPI timing. To restore your v3 build if it remains in the handoff location, use

```bash
sudo ./build/icezprog /dev/gpiochip0 ~/Downloads/SmallVTA-v3/build/smallvta.bin
```

## Architecture

The nested v2 archive supplied the bank-per-column design and synchronous prefetch schedule. The independent repeat RTL was absent, so v4 implements a new controller. The v3 register protocol, quantizer and persistent INT32 partial sums carry forward. Eight signed INT8 multipliers feed eight INT32 accumulators at 25 MHz. Each memory holds 16 slots of 8x8. A and B use signed bytes, C uses signed 32-bit words. Inputs and weights remain resident until overwritten. Values outside the active dimensions are unspecified. The controller ignores host writes while busy.

- Single GEMM computes A times B using m rows, n columns and k terms. Each row takes k+2 clocks. Full tiles take 80 clocks.
- Repeat computes C = A @ B and, between steps only, A = clip(C >> shift, lower, 127). Lower is 0 for ReLU or -128 otherwise. B stays resident. Raw C from the final step remains available. Load A and B once, issue one repeat start, then read one result. For a matrix power, load the same matrix as A and B and use exponent minus one steps. Intermediate quantization means this can differ from exact matrix powers. The 16-bit count is 1 to 65,535. Full tiles take 80 + 146*(steps-1) clocks including 66 for each pipelined copy.
- Batch computes C[g] = sum over j of A[g*K+j] @ B[j]. K is the number of weight tiles. Up to 16 A tiles fit in a command. Set preserve only with initialized corresponding C slots, allowing longer reductions. Pool only on the last reduction. Pool groups each four consecutive rows into one 2x2 spatial window for each channel. Read the two maxima from rows 3 and 7 via opcode 24. Shift, ReLU and saturation are monotone, so applying them after max gives the same output as applying them before max.
- The synthetic CNN uses 28x28x1 input, valid 3x3 convolutions with 4 and 8 channels, ReLU, shifts of 2 and 4, 2x2 max pooling, and a 200-to-10 dense layer. The Pi prepares patches, discards the second convolution's unpooled border, and schedules 11 + 5 + 4 batch starts. The FPGA performs all dot products, K reductions, activations and pooling. Dense uses two groups of 16 + 9 reduction tiles per output block and reads just the active row. The Pi still transfers pooled tensors between layers. No external SRAM or general DMA is required or implemented.

## SPI reference

Mode 0, MSB first. A register frame is [opcode,address,value,0]. Reads return the fourth byte. Burst frames use [opcode,slot,0] followed by payload or dummy bytes. Hold CS low per frame. All identifiers below are hex.

| Opcode | Meaning |
|---|---|
| 00 / 01 | Register write / read |
| 20 / 21 | A / B contiguous load, 64 bytes per tile up to 16 tiles |
| 22 | Read one C slot, up to 256 bytes little endian |
| 23 | Stream quantized slots, 64 bytes each |
| 24 | Stream pooled slots, 16 bytes each |
| 25 | Load only row zero of successive A slots, 8 bytes each |

Use slots 0 through 15. Avoid crossing slot 15 or the address wraps. Single cell A/B writes use register ranges 40–7F and 80–BF in slot 0. The host library checks shapes and groups and uses slot zero for streams.

| Register | Meaning |
|---|---|
| 00 | Write 01 single, 03 repeat, 05 batch. Read bits 0 busy, 1 done, 2 invalid |
| 01–03 | m,n,k from 1 to 8. Batch requires n=k=8. Pool and repeat require all 8 |
| 04 / 07 / 12 | Signature A5, version 04, lanes 08 |
| 05 | Shift bits 3:0, ReLU bit 4 |
| 06 | Write 1 for manual C to A quantized copy, full slot 0 |
| 08–0B | Last command cycles, little endian |
| 0C | Preserve C for single or batch reduction |
| 0D–0E | Repeat count, little endian |
| 0F / 10 | A tile count minus one / K tile count minus one |
| 11 | Enable pooled batch output |

## Reproduce

Run make test with Python, NumPy, Icarus Verilog and vvp. Then run python3 tests/long.py, python3 tests/sweep.py and python3 tests/suite.py. The last script replays the Pi benchmark through simulated SPI. Ignore simulator wall time. Run make with Yosys, nextpnr-ice40 and IceStorm to regenerate build/smallvta.bin. The prebuilt release stays separate. After make, run python3 tests/gate.py /usr/share/yosys with the matching Yosys data path for netlist checks.

The build inherits --hx8k --package tq144:4k from v3. Its fit depends on resources beyond nominal HX4K specifications. Confirm on your specific board. The Yosys top-level MISO tri-state warning is recorded in the synthesis log. A routed timing pass cannot verify board wiring or signal integrity.
