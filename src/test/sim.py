import subprocess

class Sim:
    def __init__(self, half=167,image='build/spi'):
        self.half = half
        self.p = subprocess.Popen(['vvp',image], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True)
    def send(self, line):
        print(line, file=self.p.stdin, flush=True)
        reply = self.p.stdout.readline()
        if not reply:
            raise RuntimeError("simulation stopped")
        return reply.strip()

    def xfer2(self, data):
        reply = self.send(f'{len(data)} {self.half} '+bytes(data).hex(' '))
        if data[0] in (0,32,33,37):
            return [0]*len(data)
        return list(bytes.fromhex(reply))

    def advance(self, cycles):
        self.send(f'{-cycles} 0')

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError("vvp failed")
