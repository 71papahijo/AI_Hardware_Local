"""TVM-inspired linear tile IR, legal fusion and exact cost-guided scheduling."""
from dataclasses import dataclass
from time import perf_counter_ns
import numpy as np
from smalltvm import Model, Step, execute
from smalltvm_cost import Profile

@dataclass(frozen=True)
class Plan:
    model: Model
    route: tuple
    spans: tuple
    estimated_us: float
    explored: int


def compile_model(model, profile=None, *, fusion=True, policy='auto', setup_us=0.0):
    """Shortest path over stage index, result device, resident B, configured flag.

    Fusion is optional, not greedy: unfused edges remain available. All stages
    share the Model quantization rule; intermediate values have one consumer.
    """
    p = profile or Profile()
    if policy not in ('auto','CPU','FPGA') or not np.isfinite(setup_us) or setup_us < 0:
        raise ValueError('invalid policy or setup cost')
    n = len(model.repeats)
    weights = [w.tobytes() for w in model.weights]
    layers = [{} for _ in range(n+1)]
    layers[0][('CPU',None,False)] = (0.0, None)
    explored = 0
    for i in range(n):
        for state, (base, _) in layers[i].items():
            prev, bank, configured = state
            for device in ('CPU','FPGA'):
                if policy != 'auto' and device != policy:
                    continue
                count = 0
                for j in range(i,n):
                    if j > i and (not fusion or device != 'FPGA' or weights[j] != weights[i]):
                        break
                    count += model.repeats[j]
                    if count > 65535:
                        break
                    if device == 'CPU':
                        action, extra = ('read_q',p.read_q) if prev == 'FPGA' else (('use_input',0) if i == 0 else ('quantize',p.activation))
                        reload = False
                        cost = extra + p.cpu(count)
                        dest = ('CPU',bank,configured)
                    else:
                        action, extra = ('copy_C_to_A',p.local_copy) if prev == 'FPGA' else (('upload_A',p.load_a) if i == 0 else ('quantize_upload_A',p.activation+p.load_a))
                        reload = bank != weights[i]
                        cost = extra + p.fpga(count) + (p.load_b if reload else 0) + (p.raw_read if j == n-1 else 0) + (0 if configured else setup_us)
                        dest = ('FPGA',weights[i],True)
                    explored += 1
                    total = base + cost
                    old = layers[j+1].get(dest)
                    if old is None or total < old[0]:
                        layers[j+1][dest] = (total,(i,state,Step(device,action,reload,cost),count))
    state = min(layers[n],key=lambda s:layers[n][s][0])
    total = layers[n][state][0]
    j = n
    records = []
    while j:
        i, prev, step, count = layers[j][state][1]
        records.append((i,j,step,count))
        j,state = i,prev
    records.reverse()
    lowered = Model(model.x,[model.weights[i] for i,j,s,c in records],[c for i,j,s,c in records],model.shift,model.relu)
    return Plan(lowered,tuple(s for i,j,s,c in records),tuple((i,j) for i,j,s,c in records),total,explored)


def run_plan(plan, board=None):
    return execute(plan.model,plan.route,board)


def tiled_gemm(a,b,board=None):
    """Signed INT8 GEMM lowering, padded 8x8 tiles, INT32 output.

    FPGA uses batch K-reduction in groups of <=16; host accumulates groups
    without intermediate quantization. CPU fallback uses the same tile IR.
    """
    a,b = np.asarray(a),np.asarray(b)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0] or not a.size or not b.size:
        raise ValueError('incompatible matrix shapes')
    if any(x.dtype.kind not in 'iu' or x.min() < -128 or x.max() > 127 for x in (a,b)):
        raise ValueError('expected signed INT8 values')
    m,k = a.shape; n = b.shape[1]
    if k*16384 > 2147483647:
        raise ValueError('potential INT32 overflow')
    def pad(x):
        return np.pad(x.astype(np.int8),[(0,(-d)%8) for d in x.shape])
    a,b = pad(a),pad(b)
    out = np.zeros((a.shape[0],b.shape[1]),np.int32)
    if board is not None: board.configure()
    for j in range(0,b.shape[1],8):
        for start in range(0,a.shape[1],128):
            ks = range(start,min(start+128,a.shape[1]),8)
            bs = [b[q:q+8,j:j+8] for q in ks]
            if board is not None: board.stream('B',bs)
            for i in range(0,a.shape[0],8):
                aa = [a[i:i+8,q:q+8] for q in ks]
                if board is None:
                    raw = sum(x.astype(np.int32)@y.astype(np.int32) for x,y in zip(aa,bs))
                else:
                    raw = board.batch(aa,len(bs),'raw')
                out[i:i+8,j:j+8] += raw
    return out[:m,:n]
