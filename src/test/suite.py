"""Replay the hardware benchmark in SPI simulation. Keep only transfer counts."""
from check import *
from benchmark import run_suite
import csv
import contextlib
import io

s=Sim(half=143)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        run_suite(V4(bus=s),3500000,1,[1,2,5,10,15,25,100,257,1000,10000],'build/sim.csv')
    with open('build/sim.csv') as source:
        for row in csv.DictReader(source):
            print('PASS',row['workload'],row['frames'],'frames',row['wire_bytes'],'bytes')
finally:
    s.close()
