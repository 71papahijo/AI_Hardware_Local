"""Unseen linear graphs: analytical compilation vs legacy and exhaustive placement."""
import argparse,csv,itertools,random
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from smalltvm import Model,plan,execute,options
from smalltvm_cost import Profile
from smalltvm_compiler import compile_model,run_plan,tiled_gemm

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',action='store_true',help='use physical V4')
    ap.add_argument('--trials',type=int,default=5)
    ap.add_argument('--profile',type=Path)
    ap.add_argument('--setup-us',type=float,default=0)
    ap.add_argument('--out',type=Path,default=Path('results/compiler_unseen.csv'))
    args=ap.parse_args()
    if args.trials<1: ap.error('positive trials required')
    p=Profile.load(args.profile) if args.profile else Profile()
    rng=np.random.default_rng(2027); order=random.Random(2027)
    board=None
    if args.run:
        from v4 import V4
        board=V4(p.hz)
    rows=[]
    try:
        for counts,ids in [((19,), (0,)),((27,), (0,)),((3,21,5),(0,1,2)),((11,17,23),(0,0,0)),((5,37,9,25),(0,1,1,2)),((7,13,29,3,41),(0,1,0,0,2))]:
            w=rng.integers(-4,5,(3,8,8),dtype=np.int8)
            model=Model(rng.integers(-32,33,(8,8),dtype=np.int8),w[list(ids)],counts)
            expected=model.reference()
            candidates={}
            for name,fuse in [('analytical',False),('optimized',True)]:
                t=perf_counter_ns(); c=compile_model(model,p,fusion=fuse,setup_us=args.setup_us); elapsed=(perf_counter_ns()-t)/1000
                print(counts,name,c.spans,[s.device for s in c.route],round(c.estimated_us,1),'us predicted',flush=True)
                candidates[name]=(lambda c=c:run_plan(c,board),elapsed,c.estimated_us,c.explored)
            for name,policy in [('legacy','auto'),('cpu','CPU')]:
                t=perf_counter_ns(); route=plan(model,p,policy); elapsed=(perf_counter_ns()-t)/1000
                candidates[name]=(lambda route=route:execute(model,route,board),elapsed,sum(s.estimated_us for s in route),0)
            if board is None:
                c=compile_model(model,p,policy='CPU'); np.testing.assert_array_equal(run_plan(c),expected)
                continue
            # Exhaustive original-stage placements are an evaluation oracle only.
            for devices in itertools.product(('CPU','FPGA'),repeat=len(counts)):
                state=('CPU',None); route=[]
                for i,device in enumerate(devices):
                    state,step=next((s,t) for s,t in options(model,p,i,state,[p.cpu(n) for n in counts]) if t.device==device); route.append(step)
                candidates['oracle:'+ '/'.join(devices)]=(lambda route=route:execute(model,route,board),0,sum(s.estimated_us for s in route),0)
            samples={name:[] for name in candidates}
            for trial in range(args.trials+1):
                names=list(candidates); order.shuffle(names)
                for name in names:
                    f,_,_,_=candidates[name]; frames,bytes_=board.calls,board.bytes
                    t=perf_counter_ns(); got=f(); us=(perf_counter_ns()-t)/1000
                    np.testing.assert_array_equal(got,expected)
                    if trial: samples[name].append((us,board.calls-frames,board.bytes-bytes_))
            best=min(median(v[0] for v in s) for s in samples.values())
            for name,s in samples.items():
                _,compile_us,predicted,explored=candidates[name]; us,frames,bytes_=map(median,zip(*s))
                rows.append(dict(graph=str(counts),schedule=name,median_us=us,compile_us=compile_us,predicted_us=predicted,edges=explored,frames=frames,wire_bytes=bytes_,regret_percent=100*(us/best-1),speedup=median(v[0] for v in samples['cpu'])/us))
        for m,k,n in [(13,19,11),(9,137,17)]:
            a=rng.integers(-128,128,(m,k),dtype=np.int8); b=rng.integers(-128,128,(k,n),dtype=np.int8)
            np.testing.assert_array_equal(tiled_gemm(a,b,board),a.astype(np.int64)@b.astype(np.int64))
            print('PASS tiled GEMM',m,k,n)
        if rows:
            args.out.parent.mkdir(parents=True,exist_ok=True)
            with args.out.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            print('Saved',args.out)
    finally:
        if board is not None: board.bus.close()
if __name__=='__main__': main()
