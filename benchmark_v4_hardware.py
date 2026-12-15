"""Run beside branch-4 v4.py. Does not program the FPGA."""
import argparse,csv,time,statistics as st
from pathlib import Path
import numpy as np
from v4 import V4

def main():
 p=argparse.ArgumentParser(); p.add_argument('--runs',type=int,default=100); p.add_argument('--repeat-runs',type=int,default=5); p.add_argument('--clock',type=float,default=25e6); p.add_argument('--hz',type=int,default=3750000); args=p.parse_args()
 rng=np.random.default_rng(42); out=Path('results')/time.strftime('v4_hardware_%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=True)
 def tiles(): return rng.integers(-8,9,(8,8),dtype=np.int8),rng.integers(-8,9,(8,8),dtype=np.int8)
 def ref(a,b,n):
  x=a.astype(np.int32); w=b.astype(np.int32)
  for i in range(n):
   x=x@w
   if i+1<n:x=np.clip(x>>2,0,127)
  return x
 def timed(fn):
  t=time.perf_counter_ns(); x=fn(); return x,(time.perf_counter_ns()-t)/1000
 def save(name,rows):
  with (out/name).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
 def single(d,a,b,reuse=False):
  d.load('A',a)
  if not reuse:d.load('B',b)
  d.run(1);return d.read()
 rows=[]
 for hz in [100000,250000,500000,1000000,2000000,2250000,2500000,2750000,3000000,3100000,3200000,3300000,3400000,3500000,3600000,3700000,3750000,3800000,3900000,4000000,4250000,4500000,5000000,6000000]:
  import spidev
  bus=spidev.SpiDev();bus.open(0,0);bus.mode=0;bus.max_speed_hz=hz
  ok=0; times=[]; errors=0
  try:
   d=V4(hz,bus=bus)
   for _ in range(args.runs):
    a,b=tiles()
    try:
     y,t=timed(lambda:single(d,a,b));times.append(t);ok+=int(np.array_equal(y,ref(a,b,1)))
    except Exception:errors+=1
  except Exception:errors=args.runs
  finally:bus.close()
  row=dict(hz=hz,correct=ok,runs=args.runs,errors=errors,median_us=st.median(times) if times else '');rows.append(row);print('SPI',row,flush=True);save('spi.csv',rows)
 d=V4(args.hz); rows=[]
 try:
  for m in range(1,9):
   for reuse in [False,True]:
    d.configure(dims=(m,m,m)); a,b=tiles();a[m:,:]=0;a[:,m:]=0;b[m:,:]=0;b[:,m:]=0
    if reuse:d.load('B',b)
    ts=[];cs=[];cpu=[];ok=0
    for _ in range(args.runs):
     y,t=timed(lambda:single(d,a,b,reuse));r,c=timed(lambda:ref(a[:m,:m],b[:m,:m],1));ts.append(t);cpu.append(c);cs.append(d.cycles());ok+=int(np.array_equal(y[:m,:m],r))
    med=st.median(ts);cy=st.median(cs);hw=cy/args.clock*1e6
    row=dict(size=m,reuse=reuse,correct=ok,runs=args.runs,fpga_us=med,cpu_us=st.median(cpu),cycles=cy,hardware_us=hw,outside_pct=100*(1-hw/med),mops=2*m**3/med);rows.append(row);print('GEMM',row,flush=True);save('single.csv',rows)
  d.configure(shift=2,relu=True);rows=[]
  for n in [1,2,4,8,16,32,64,100,128,256,512,1000,2000,5000,10000]:
   ts=[];cpu=[];cs=[];ok=0
   for _ in range(args.repeat_runs):
    a,b=tiles();y,t=timed(lambda:d.repeat(a,b,n));r,c=timed(lambda:ref(a,b,n));ts.append(t);cpu.append(c);cs.append(d.cycles());ok+=int(np.array_equal(y,r))
   med=st.median(ts);cy=st.median(cs);hw=cy/args.clock*1e6
   row=dict(repeats=n,correct=ok,runs=args.repeat_runs,fpga_us=med,cpu_us=st.median(cpu),speedup=st.median(cpu)/med,cycles=cy,hardware_us=hw,outside_pct=100*(1-hw/med),mops=1024*n/med);rows.append(row);print('REPEAT',row,flush=True);save('repeat.csv',rows)
 finally:d.bus.close()
 print('Results:',out)
if __name__=='__main__':main()
