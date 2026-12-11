"""Raspberry Pi SPI driver for the SmallVTA RTL."""

import time


def matrix_shape(matrix):
    if not 1 <= len(matrix) <= 8 or not 1 <= len(matrix[0]) <= 8:
        raise ValueError("matrix dimensions must be between 1 and 8")
    columns = len(matrix[0])
    for row in matrix:
        if len(row) != columns:
            raise ValueError("matrix must be rectangular")
        if any(type(value) is not int or not -128 <= value <= 127 for value in row):
            raise ValueError("matrix entries must be signed INT8 integers")
    return len(matrix), columns


class SmallVTA:
    """Use one driver at a time for a given SPI device."""

    def __init__(self, bus=0, device=0, speed_hz=1_000_000):
        import spidev

        if not 1 <= speed_hz <= 1_000_000:
            raise ValueError("SPI speed must be between 1 and 1,000,000 Hz")
        self.spi = spidev.SpiDev()
        self.spi.open(bus, device)
        try:
            self.spi.mode = 0
            self.spi.max_speed_hz = speed_hz
            if self._transfer(1, 4) != 0xA5:
                raise OSError("SmallVTA signature missing on the SPI device")
        except BaseException:
            self.spi.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.spi.close()

    def _transfer(self, opcode, address, value=0):
        return self.spi.xfer2([opcode, address, value, 0])[3]

    def matmul(self, a, b, *, timeout=1.0):
        m, k = matrix_shape(a)
        rows_b, n = matrix_shape(b)
        if k != rows_b:
            raise ValueError("inner dimensions must match")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if self._transfer(1, 0) & 1:
            raise OSError("SmallVTA is still busy")

        for address, value in enumerate((m, n, k), 1):
            self._transfer(0, address, value)
        for base, matrix in ((0x40, a), (0x80, b)):
            for row, entries in enumerate(matrix):
                for col, value in enumerate(entries):
                    self._transfer(0, base + 8 * row + col, value & 255)

        self._transfer(0, 0, 1)
        deadline = time.monotonic() + timeout
        while True:
            status = self._transfer(1, 0)
            if status & 4:
                raise OSError("SmallVTA rejected matrix dimensions")
            if status & 3 == 2:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("SmallVTA did not complete matrix multiplication")

        return [[self._read_result(row, col) for col in range(n)] for row in range(m)]

    def _read_result(self, row, col):
        address = 0xC0 + 8 * row + col
        data = bytes(self._transfer(opcode, address) for opcode in range(0x10, 0x14))
        return int.from_bytes(data, "little", signed=True)
