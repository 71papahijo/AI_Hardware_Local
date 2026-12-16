"""Check mode 0 operation with several SPI periods and varied phase against clk."""
from check import *
for half in (500,250,167,143):
    s=Sim(half=half)
    try:
        d=V4(bus=s)
        d.configure(6,True)
        r=np.random.default_rng(half)
        a,b=r.integers(-128,128,(2,8,8),dtype=np.int32)
        for count in (1,2,10):
            y,z=repeat_ref(a,b,count,6,True)
            eq(d.repeat(a,b,count),y)
            eq(d.read(kind='q'),z)
        print(f"PASS half-period {half} ns, repeat 1/2/10 raw and INT8",flush=True)
    finally:
        s.close()
