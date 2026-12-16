# SmallVTA v4 verification

All results below are simulation or build results. No physical board was attached. No end-to-end Pi speedup has been measured for v4.

| Check | Result |
|---|---|
| Icarus 12.0 through top-level SPI | Signed GEMM, partial sums, invalid commands, manual copy, repeat, batching, pooling and full CNN passed |
| Yosys 0.52 | Synthesized, 0 check errors, MISO tri-state warning |
| nextpnr-ice40 0.7 | Routed at 25 MHz, reported 50.78 MHz after routing |
| Resource use | 6,572/7,680 logic cells, 26/32 block RAMs, 8/8 global buffers |
| Synthesized netlist | Five-step feedback and multi-output pooled batch passed |
| SPI half-period sweep | 500, 250, 167 and 143 ns passed for 1, 2 and 10 repeats |
| CNN seed 19 | Both pooled layers and all 10 logits exactly matched the direct CPU reference |
| 10,000 dependent steps | 1,459,934 internal clocks, 58.39736 ms at 25 MHz, excluding host and SPI |

The included CNN has the same layer shapes as the handoff. Its parameters are freshly generated because the original test script was absent. Expected logits are [99, -328, -166, -365, 201, -62, -269, -129, -123, 174].

## Communication

The two v4 iterations used the same synthetic CNN, same layer packing, same 167 ns SPI half-period and same simulated polling. Contiguous bursts reduced frames from 604 to 206 (65.9%) and bytes from 22,694 to 21,500 (5.3%). See before_streaming.log and rtl.log. These figures compare two v4 drivers, not v3 and v4. With the final design at 143 ns, the CNN used 220 frames and 21,556 bytes. Poll counts vary with timing. Twenty batch starts execute 285 tile products, including padded tiles and single-row dense products. The convolution stages use 170 and 65 tile products and dense uses 50.

At 143 ns half-period, 16 jobs sharing one preloaded B used 64 frames separately and 11 batched. The 10,000-step repeat used 7 frames and 409 bytes including input, weight and raw output. Configuration and diagnostic cycle reads are outside these counts. No simulator runtime is reported as hardware latency. At exactly 3 MHz, 21,500 bytes alone require about 57.3 ms. Thus the CNN still has substantial transfer cost.

The original v2 repeat log gives 80 + 147*(N-1) cycles. The new full-tile controller takes 80 + 146*(N-1) cycles. This compares controller schedules only. It does not imply bit-identical quantization with the missing repeat implementation.
