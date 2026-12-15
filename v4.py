"""SmallVTA v4 SPI0 mode 0. Matrices are signed INT8, slots are row-major."""
import time
import numpy as np


def tile(x):
    a = np.asarray(x)
    if a.shape != (8, 8) or a.dtype.kind not in 'iu' or a.min() < -128 or a.max() > 127:
        raise ValueError("expected an 8x8 signed byte tile")
    return list(a.astype(np.int8).tobytes())


class V4:
    def __init__(self, hz=2_000_000, bus=None):
        if bus is None:
            import spidev
            bus = spidev.SpiDev()
            bus.open(0, 0)
            bus.mode = 0
            bus.max_speed_hz = hz
        self.bus = bus
        self.calls = self.bytes = 0
        ident = [self.reg(i) for i in (4, 7, 18)]
        if ident != [165, 4, 8]:
            raise RuntimeError(f"expected signature/version/lanes [165,4,8], got {ident}")
        self.configure()

    def xfer(self, *data):
        self.calls += 1
        self.bytes += len(data)
        return self.bus.xfer2(list(data))[3:]

    def reg(self, addr):
        return self.xfer(1, addr, 0, 0)[0]

    def write(self, addr, value):
        self.xfer(0, addr, value, 0)

    def configure(self, shift=0, relu=False, pool=False, dims=(8, 8, 8)):
        if not 0 <= shift <= 15 or len(dims)!=3 or any(not 1<=d<=8 for d in dims):
            raise ValueError("illegal shift or dimensions")
        for addr, d in enumerate(dims, 1):
            self.write(addr, d)
        self.write(5, shift | (int(relu) << 4))
        self.write(12, 0)
        self.write(17, int(pool))
        self.dims, self.pool = tuple(dims), bool(pool)

    def load(self, bank, x, slot=0):
        if not 0 <= slot < 16:
            raise ValueError("slot outside 0..15")
        length = 8*self.dims[0] if bank=='A' else 64
        self.xfer({'A':32,'B':33}[bank], slot, 0, *tile(x)[:length])

    def stream(self, bank, tiles):
        """Burst contiguous tiles, starting at slot zero."""
        if not 1 <= len(tiles) <= 16:
            raise ValueError('stream needs 1..16 tiles')
        compact = bank == 'A' and self.dims[0] == 1
        op = 37 if compact else {'A':32,'B':33}[bank]
        length = 8 if compact else 64
        payload = [v for a in tiles for v in tile(a)[:length]]
        self.xfer(op, 0, 0, *payload)

    def read(self, slot=0, kind='raw'):
        if not 0 <= slot < 16:
            raise ValueError("slot outside 0..15")
        op, size, dtype = {'row':(34,32,'<i4'), 'raw':(34,256,'<i4'), 'q':(35,64,'i1'),
                           'pool':(36,16,'i1')}[kind]
        return np.frombuffer(bytes(self.xfer(op, slot, 0, *([0]*size))),
                             dtype=dtype).reshape(-1,8)

    def cycles(self):
        return sum(self.reg(8+i) << (8*i) for i in range(4))

    def run(self, command=1, expected_cycles=0):
        self.write(0, command)
        if expected_cycles > 2500:
            if hasattr(self.bus, 'advance'):
                self.bus.advance(expected_cycles)
            else:
                time.sleep(max(0, expected_cycles/25e6 - 0.0001))
        self.wait()

    def wait(self):
        limit = time.monotonic()+5
        while True:
            status = self.reg(0)
            if status == 2:
                return
            if status & 4 or time.monotonic() > limit:
                raise RuntimeError(f"command rejected or timed out, status={status}")

    def repeat(self, a, b, steps, kind='raw'):
        if self.dims != (8,8,8) or kind not in ('raw','q'):
            raise ValueError('repeat requires full tiles and raw or q output')
        if not 1 <= steps <= 65535:
            raise ValueError("steps must be 1..65535")
        self.load('A', a)
        if b is not None:
            self.load('B', b)
        self.write(13, steps & 255)
        self.write(14, steps >> 8)
        self.run(3, 80+146*(steps-1))
        return self.read(kind=kind)

    def batch(self, activations, ktiles, kind='raw', preserve=False):
        # B[0:ktiles] already resident. Each consecutive K group produces C[i].
        total = len(activations)
        if not 1 <= ktiles <= total <= 16 or total % ktiles:
            raise ValueError("need complete K groups within 16 slots")
        if self.dims[1:] != (8,8) or (self.pool and self.dims[0]!=8):
            raise ValueError('batch needs n=k=8, pooling needs m=8')
        if self.pool != (kind == 'pool'):
            raise ValueError('select pool output only in pooling mode')
        self.stream('A', activations)
        self.write(15, total-1)
        self.write(16, ktiles-1)
        if preserve:
            self.write(12,1)
        self.run(5)
        if preserve:
            self.write(12,0)
        if kind is None:
            return None
        if kind in ('q','pool'):
            op,size = (35,64) if kind=='q' else (36,16)
            payload = self.xfer(op,0,0,*([0]*(size*(total//ktiles))))
            return np.frombuffer(bytes(payload),dtype='i1').reshape(-1,8)
        return np.vstack([self.read(i,kind) for i in range(total//ktiles)])
