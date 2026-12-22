"""Versioned 1D target signals for formal CAFE experiments.

Physical signals are evaluated using float64 sampling times
and converted to float32 for the shared Trainer.
"""

from math import pi
from types import MappingProxyType

import torch
from torch import Tensor

from datasets import make_1d_coordinates


N_SAMPLES = 1024
SAMPLE_RATE_HZ = 1024.0
T0_S = 0.0

FREQUENCY_BOUNDARIES_HZ = (10.0, 25.0)

# Each component is:
# (frequency_hz, amplitude, phase_rad).
SIGNAL_SPECS = MappingProxyType({
    "signal_low_3hz_v1": (
        (3.0, 1.0, 0.0),
    ),
    "signal_mix_3_15_40hz_v1": (
        (3.0, 1.0, 0.0),
        (15.0, 0.5, 0.0),
        (40.0, 0.3, 0.0),
    ),
})


def make_1d_signal(
    data_id: str,
    n: int,
    sample_rate_hz: float,
    *,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor]:
    """Return ordered float32 coordinates and targets of shape [N,1].

    The versioned data IDs identify fixed sampling parameters
    and signal definitions. Unknown IDs or mismatched sampling
    parameters are rejected rather than silently substituted.
    """

    if not isinstance(data_id, str) or data_id not in SIGNAL_SPECS:
        raise ValueError(f"Unknown 1D signal data_id: {data_id!r}")

    from numbers import Integral, Real

    if (
        isinstance(n, bool)
        or not isinstance(n, Integral)
        or n != N_SAMPLES
        or isinstance(sample_rate_hz, bool)
        or not isinstance(sample_rate_hz, Real)
        or sample_rate_hz != SAMPLE_RATE_HZ
    ):
        raise ValueError(
            f"{data_id} requires n={N_SAMPLES} and "
            f"sample_rate_hz={SAMPLE_RATE_HZ}"
        )

    coords, time_s = make_1d_coordinates(
        n=n,
        sample_rate_hz=sample_rate_hz,
        t0_s=T0_S,
        device=device,
    )

    target = torch.zeros_like(time_s)

    for frequency_hz, amplitude, phase_rad in SIGNAL_SPECS[data_id]:
        target += amplitude * torch.sin(
            2.0 * pi * frequency_hz * time_s + phase_rad
        )

    return coords, target.to(torch.float32)