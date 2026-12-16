"""Deterministic numerical CNN test. No trained parameters or dataset needed."""
import numpy as np


def sample(seed=19):
    r = np.random.default_rng(seed)
    return (r.integers(-8,9,(28,28,1),dtype=np.int32),
            r.integers(-3,4,(9,4),dtype=np.int32),
            r.integers(-3,4,(36,8),dtype=np.int32),
            r.integers(-3,4,(200,10),dtype=np.int32))


def cpu_conv(x,w,shift):
    # Direct convolution oracle independent of the hardware window ordering.
    h = x.shape[0]-2
    y = np.zeros((h,h,w.shape[1]),dtype=np.int32)
    kernels = w.reshape(3,3,x.shape[-1],-1)
    for i in range(3):
        for j in range(3):
            y += x[i:i+h,j:j+h] @ kernels[i,j]
    y = np.clip(y >> shift,0,127)
    s = h//2
    return y[:2*s,:2*s].reshape(s,2,s,2,-1).max(axis=(1,3))


def cpu_cnn(data):
    x,w1,w2,w3 = data
    a = cpu_conv(x,w1,2)
    b = cpu_conv(a,w2,4)
    return a,b,b.reshape(1,-1) @ w3


def conv(d,x,w,shift):
    # Group adjacent 2x2 output locations together; discard unpooled borders.
    s = (x.shape[0]-2)//2
    kt = (len(w)+7)//8
    d.configure(shift,True,True)
    weights = np.zeros((kt*8,8),np.int32)
    weights[:len(w),:w.shape[1]] = w
    d.stream('B',weights.reshape(-1,8,8))
    windows = np.zeros((((s*s+1)//2)*8,kt*8),np.int32)
    for i in range(s*s):
        r,c = divmod(i,s)
        for j in range(4):
            y,z = 2*r+j//2,2*c+j%2
            windows[4*i+j,:len(w)] = x[y:y+3,z:z+3].flatten()
    tiles = windows.reshape(-1,8,kt,8).transpose(0,2,1,3).reshape(-1,8,8)
    capacity = (16//kt)*kt
    pooled = np.vstack([d.batch(tiles[i:i+capacity],kt,'pool')
                        for i in range(0,len(tiles),capacity)])
    return pooled[:s*s,:w.shape[1]].reshape(s,s,-1).astype(np.int32)


def dense(d,x,w):
    # 200 input features span 25 K tiles. Keep both partials in FPGA INT32 RAM.
    d.configure(dims=(1,8,8))
    a = np.zeros((25,8,8),np.int32)
    a[:,0,:] = x.reshape(25,8)
    result = np.zeros((1,16),np.int32)
    padded = np.pad(w,((0,0),(0,6)))
    for col in (0,8):
        weights = padded[:,col:col+8].reshape(25,8,8)
        for offset in (0,16):
            chunk = weights[offset:offset+16]
            d.stream('B',chunk)
            out = d.batch(a[offset:offset+16],len(chunk),
                          'row' if offset else None,preserve=bool(offset))
            if offset:
                result[:,col:col+8] = out
    return result[:,:10]


def fpga_cnn(d,data):
    x,w1,w2,w3 = data
    a = conv(d,x,w1,2)
    b = conv(d,a,w2,4)
    return a,b,dense(d,b,w3)
