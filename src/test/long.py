from check import *
s=Sim(half=250)
try:
    d=V4(bus=s)
    a=np.arange(64,dtype=np.int32).reshape(8,8)-32
    b=np.roll(np.eye(8,dtype=np.int32),3,axis=1)
    for steps in (1000,10000):
        eq(d.repeat(a,b,steps),a@np.linalg.matrix_power(b,steps))
        eq(d.cycles(),80+146*(steps-1))
        print("PASS signed permutation repeat",steps,"cycles",d.cycles(),flush=True)
finally:
    s.close()
