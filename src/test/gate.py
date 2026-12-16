"""Run after make. Supply the installed Yosys data directory as argv[1]."""
from check import *
lib = Path(sys.argv[1])
subprocess.run(['yosys','-q','-p','read_json build/smallvta.json; write_verilog -noattr build/net.v'],check=True)
subprocess.run(['iverilog','-g2012','-s','spi_tb','-o','build/gate','build/net.v',
                str(lib/'ice40/cells_sim.v'),str(lib/'simcells.v'),'tests/spi_tb.v'],check=True)
s=Sim(half=143,image='build/gate')
try:
    d=V4(bus=s)
    a=np.arange(64).reshape(8,8)-31
    b=np.roll(np.eye(8,dtype=int),1,axis=0)
    eq(d.repeat(a,b,5),repeat_ref(a,b,5,0,False)[0])
    eq(d.cycles(),664)
    print("PASS synthesized netlist 5 repeat",flush=True)
    d.configure(2,True,True)
    d.load('B',b,0)
    d.load('B',b,1)
    eq(d.batch([a,a,-a,-a],2,'pool'),np.clip((np.vstack((a,-a))@b*2)>>2,0,127).reshape(4,4,8).max(1))
    print("PASS synthesized netlist batch pooling",flush=True)
finally:
    s.close()
