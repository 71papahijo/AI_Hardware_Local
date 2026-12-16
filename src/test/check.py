import sys, subprocess, glob
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sim import Sim
from v4 import V4, np
from cnn import sample,cpu_cnn,fpga_cnn
eq = np.testing.assert_array_equal


def repeat_ref(a,b,count,shift,relu):
    for _ in range(count):
        raw = a.astype(np.int32) @ b.astype(np.int32)
        a = np.clip(raw >> shift,0 if relu else -128,127)
    return raw,a


def unit(d):
    r = np.random.default_rng(22)
    def rand():
        return r.integers(-128,128,(8,8),dtype=np.int32)
    a,b = rand(),rand()
    for m,n,k in ((8,8,8),(1,1,1),(3,5,7)):
        d.configure(dims=(m,n,k))
        d.load('A',a)
        d.load('B',b)
        d.run()
        eq(d.cycles(),m*(k+2))
        expected = a[:m,:k] @ b[:k,:n]
        eq(d.read()[:m,:n],expected)
        d.write(12,1)
        d.run()
        eq(d.read()[:m,:n],2*expected)
    print("PASS signed GEMM, rectangular tails, INT32 preserve",flush=True)
    d.configure()
    d.write(1,0)
    d.write(0,1)
    eq(d.reg(0),4)
    d.configure()
    d.write(13,0)
    d.write(14,0)
    d.write(0,3)
    eq(d.reg(0),4)
    d.write(15,2)
    d.write(16,1)
    d.write(0,5)
    eq(d.reg(0),4)
    d.write(0,1)
    d.wait()
    eq(d.read(),a@b)
    d.write(6,1)
    d.wait()
    d.run()
    eq(d.read(),np.clip(a@b,-128,127)@b)
    print("PASS bad dimensions, zero repeat, recovery, manual copy",flush=True)
    for steps,shift,relu in [(1,0,False),(2,7,True),(5,8,False),(100,7,False),(257,8,False)]:
        d.configure(shift,relu)
        y,z = repeat_ref(a,b,steps,shift,relu)
        eq(d.repeat(a,b,steps),y)
        eq(d.read(kind='q'),z)
        eq(d.cycles(),80+146*(steps-1))
        print(f"PASS repeat {steps}, cycles {d.cycles()}",flush=True)
    d.configure(9,False,False)
    for kt in (1,2,5,16):
        w = [rand() for _ in range(kt)]
        for i,b in enumerate(w):
            d.load('B',b,i)
        xs = [rand() for _ in range((16//kt)*kt)]
        y = np.vstack([sum(xs[i+j]@w[j] for j in range(kt))
                       for i in range(0,len(xs),kt)])
        eq(d.batch(xs,kt),y)
        eq(d.cycles(),80*len(xs))
        print(f"PASS batch K={kt}, {len(xs)//kt} results",flush=True)
    d.configure(8,False,True)
    b = -np.eye(8,dtype=np.int32)*100
    d.load('B',b)
    a = np.arange(64,dtype=np.int32).reshape(8,8)+1
    eq(d.batch([a],1,'pool'),((a@b)>>8).reshape(2,4,8).max(1))
    print("PASS signed negative pooling",flush=True)


def cnn_test(d):
    data=sample()
    calls,size=d.calls,d.bytes
    y=fpga_cnn(d,data)
    for got,want in zip(y,cpu_cnn(data)):
        eq(got,want)
    print('PASS CNN both pooled layers and logits',y[-1].tolist(),
          'frames',d.calls-calls,'wire bytes',d.bytes-size,flush=True)


if __name__=='__main__':
    subprocess.run(['iverilog','-g2012','-s','spi_tb','-o','build/spi',
                    *sorted(glob.glob('rtl/*.v')),'tests/spi_tb.v'],check=True)
    for test in (unit,cnn_test):
        s=Sim()
        try:
            test(V4(bus=s))
        finally:
            s.close()
