"""SmallVTA V4 cost profile. All latencies are microseconds."""
from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    # Default: user's 30-sample Pi run at requested 3.75 MHz, shift 2 + ReLU.
    hz: int = 3750000
    raw_read: float = 614.34
    load_a: float = 189.11
    load_b: float = 241.16
    read_q: float = 194.55
    local_copy: float = 39.24
    host_two_fpga: float = 1241.24
    host_two_cpu: float = 121.66
    activation: float = 92.45
    margin: float = 0.10

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in vars(self).values()):
            raise ValueError("Profile requires finite, nonnegative values")
        if self.hz <= 0 or self.margin >= 1:
            raise ValueError("Invalid SPI frequency or switching margin")

    @classmethod
    def load(cls, path):
        p = json.loads(Path(path).read_text())
        m = p["measured_median_us"]
        fit = p["direction_fit"]["FPGA_to_CPU"]
        return cls(hz=p["requested_hz"], raw_read=p["raw_read_estimate_us"],
                   load_a=p["int8_reload_estimate_us"],
                   load_b=max(0, p["resident_B_avoided_reload_measured_us"]),
                   read_q=67*fit["us_per_wire_byte"] + fit["us_per_frame"],
                   local_copy=m["fpga_local"], host_two_fpga=m["host_fpga"],
                   host_two_cpu=m["host_cpu"], activation=m["cpu_activation_only"],
                   margin=p["switch_margin"])

    def cpu(self, count):
        # Two GEMMs have one intermediate requantization. Extrapolation only.
        gemm = max(0, self.host_two_cpu - self.activation) / 2
        return count * gemm + (count - 1) * self.activation

    def fpga(self, count):
        # Residual includes repeat-count writes, start/poll and host overhead.
        # The runtime uses the repeat command even for count=1.
        fixed = max(0, self.host_two_fpga - self.raw_read - self.load_a
                    - self.load_b - 3.20 - 5.84)
        return fixed + 3.20 + 5.84 * (count - 1)
