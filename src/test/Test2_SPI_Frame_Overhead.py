"""Hold the payload at eight tiles (512 B) and vary the number of SPI frames."""
from Test1_SPI_Transfer_Size import cli, sweep


def run(d, hz, runs, out):
    return sweep(d, hz, runs, out, [(8, group) for group in (8, 4, 2, 1)],
                 "02_frame_overhead.csv")


if __name__ == "__main__":
    cli(__doc__, run)
