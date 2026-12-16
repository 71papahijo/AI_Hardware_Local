"""Pi hardware tests. No programming, GPIO reconfiguration or model downloads."""
import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from v4 import V4, np
from cnn import sample, cpu_cnn, fpga_cnn

eq = np.testing.assert_array_equal


def repeat_cpu(a,b,count,shift):
    for step in range(count):
        raw = a @ b
        if step+1<count:
            a = np.clip(raw >> shift,-128,127)
    return raw


def run_suite(d,hz,runs,counts,path):
    rows=[]
    def compare(label,cpu,hw,cycles=None):
        cpu_times, hw_times, frames, sizes = [],[],[],[]
        for i in range(runs):
            start=perf_counter_ns()
            ref=cpu()
            cpu_times.append((perf_counter_ns()-start)/1000)
            f,s=d.calls,d.bytes
            start=perf_counter_ns()
            got=hw()
            hw_times.append((perf_counter_ns()-start)/1000)
            frames.append(d.calls-f)
            sizes.append(d.bytes-s)
            if isinstance(ref,tuple):
                for x,y in zip(got,ref):
                    eq(x,y)
            else:
                eq(got,ref)
            if cycles is not None:
                eq(d.cycles(),cycles)
        t=median(hw_times)
        c=median(cpu_times)
        row=dict(workload=label,requested_hz=hz,runs=runs,cpu_us=c,fpga_us=t,
                 speedup=c/t,frames=median(frames),wire_bytes=median(sizes),
                 core_cycles=cycles,core_us=cycles/25 if cycles else '',correct=runs)
        rows.append(row)
        with open(path,'w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        print(f'PASS {label:20s} CPU {c:10.1f} us   FPGA {t:10.1f} us   '
              f'{c/t:.3f}x   {median(frames):g} frames  {median(sizes):g} bytes',flush=True)
        return got

    data=sample()
    result=compare('cnn',lambda:cpu_cnn(data),lambda:fpga_cnn(d,data))
    print('CNN logits',result[-1].tolist())
    rng=np.random.default_rng(19)
    a=rng.integers(-64,65,(8,8),dtype=np.int32)
    # A permutation scaled by 64 keeps all intermediate magnitudes stable.
    b=np.roll(np.eye(8,dtype=np.int32),3,axis=1)*64
    d.configure(6)
    def single():
        d.load('A',a)
        d.load('B',b)
        d.run()
        return d.read()
    compare('single',lambda:a@b,single,80)
    xs=rng.integers(-63,64,(16,8,8),dtype=np.int32)
    d.load('B',b)
    def singles():
        outputs=[]
        for x in xs:
            d.load('A',x)
            d.run()
            outputs.append(d.read(kind='q'))
        return np.vstack(outputs)
    def ref16():
        return np.clip((xs.reshape(-1,8)@b)>>6,-128,127)
    compare('16_single_reuse',ref16,singles)
    compare('16_batch_reuse',ref16,lambda:d.batch(xs,1,'q'),1280)
    for count in counts:
        compare(f'repeat_{count}',lambda:repeat_cpu(a,b,count,6),
                lambda:d.repeat(a,b,count),80+146*(count-1))
    print('Saved',path)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--hz',type=int,default=2000000)
    p.add_argument('--runs',type=int,default=3)
    p.add_argument('--counts',type=int,nargs='+',default=[1,2,5,10,15,25,100,257,1000,10000])
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.runs<1 or args.hz<1 or not all(1<=i<=65535 for i in args.counts):
        p.error('positive runs and Hz, counts in 1..65535')
    path=args.output or Path(f'v4_{args.hz}.csv')
    d=V4(args.hz)
    try:
        print('SmallVTA v4 signature verified, 8 lanes')
        run_suite(d,args.hz,args.runs,args.counts,path)
    finally:
        d.bus.close()
