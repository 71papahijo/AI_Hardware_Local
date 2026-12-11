# SmallVTA on IceZero v2 (TE0876-02)
# make test          Simulate MAC, GEMM and the SPI top level with Icarus.
# make               Build build/smallvta.bin with Yosys, nextpnr and IceStorm.
# make programmer    Build the Linux GPIO character-device v2 programmer.
# make program GPIO_CHIP=/dev/gpiochipN
#   Run on the Pi with access to the header GPIO chip (BCM line offsets).
#   This erases the flash sectors occupied by the new image, starting at zero.
#   Hardware SPI0 must be enabled for runtime use on /dev/spidev0.0.
#   Install Python spidev on the Pi, then run python3 -m host.benchmark.
#   Use --cpu-only to run the reference without hardware.
#
# SPI mode 0, MSB first, up to 1 MHz. One CS assertion per four bytes.
# Frames are [opcode, address, write byte or dummy, dummy/read response].
# 00 writes; 01 reads status, dimensions and signature.
# Addresses 00..04: start/status, M, N, K and signature A5.
# Start by writing 1 to 00. Status bits 0..2 are busy, done, invalid shape.
# Operand addresses 40..7F (A) and 80..BF (B) use row*8+column offsets.
# Result addresses C0..FF use the same offsets. Opcodes 10..13 read one
# little-endian byte each. Read only output cells inside the completed shape.
# Shapes are A[M,K] and B[K,N], each dimension 1..8. Load both matrices
# before every start. Operand and dimension writes are ignored while busy.
#
# Board pinout: Trenz IceZero TE0876-02, iceZero-pinout-v5.pdf.
# Flash wiring reference: https://github.com/cliffordwolf/icotools/tree/master/examples/icezero

RTL := $(wildcard rtl/*.v)
TESTS := mac gemm top
BUILD := build
GPIO_CHIP ?= /dev/gpiochip0
YOSYS ?= yosys
NEXTPNR ?= nextpnr-ice40
ICEPACK ?= icepack
IVERILOG ?= iverilog
VVP ?= vvp
YOSYS_FLAGS ?=
NEXTPNR_FLAGS ?=
CFLAGS ?= -O2 -Wall -Wextra -Wpedantic

.PHONY: all test programmer program clean
all: $(BUILD)/smallvta.bin

$(BUILD):
	mkdir -p $@

$(BUILD)/smallvta.json: $(RTL) | $(BUILD)
	$(YOSYS) $(YOSYS_FLAGS) -p 'synth_ice40 -top top -json $@' $(RTL)

$(BUILD)/smallvta.asc: $(BUILD)/smallvta.json icezero.pcf
	$(NEXTPNR) $(NEXTPNR_FLAGS) --hx8k --package tq144:4k --freq 25 --json $< --pcf icezero.pcf --asc $@

$(BUILD)/smallvta.bin: $(BUILD)/smallvta.asc
	$(ICEPACK) $< $@

$(BUILD)/tb_%: testbench/tb_%.v $(RTL) | $(BUILD)
	$(IVERILOG) -g2012 -Wall -Wno-timescale -s tb_$* -o $@ $^

test: $(addprefix $(BUILD)/tb_,$(TESTS))
	@set -e; for bench in $^; do $(VVP) "$$bench"; done

$(BUILD)/icezprog: programmer/icezprog.c | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $< $(LDFLAGS) -o $@

programmer: $(BUILD)/icezprog

program: $(BUILD)/smallvta.bin $(BUILD)/icezprog
	$(BUILD)/icezprog "$(GPIO_CHIP)" "$(BUILD)/smallvta.bin"

clean:
	rm -rf $(BUILD)
