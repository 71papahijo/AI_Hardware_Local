RTL := $(wildcard rtl/*.v)
all: build/smallvta.bin
build:
	mkdir -p build
build/smallvta.json: $(RTL) Makefile | build
	yosys -ql build/synth.log -p 'synth_ice40 -top top -json $@' $(RTL)
build/smallvta.asc: build/smallvta.json icezero.pcf
	nextpnr-ice40 --hx8k --package tq144:4k --freq 25 --json $< --pcf icezero.pcf --asc $@ --log build/route.log
build/smallvta.bin: build/smallvta.asc
	icepack $< $@
programmer: | build
	$(CC) -O2 -Wall programmer/icezprog.c -o build/icezprog
test: | build
	python3 tests/check.py
clean:
	rm -rf build
.PHONY: all clean test programmer
.DELETE_ON_ERROR:
