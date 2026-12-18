"""Shared input descriptors for window preparation and TML validation."""

from typing import NamedTuple


class Source(NamedTuple):
    """Sampling rate in Hz, channel order and samples per window after alignment."""

    fs: int
    columns: tuple[str, ...]
    samples: int


# Rates refer to the aligned inputs of the segmentation jobs, before resampling.
SOURCES = {
    "mimic-iii": Source(125, ("PPG", "ABP"), 3750),
    "vitaldb": Source(100, ("SNUADC/PLETH", "SNUADC/ART"), 3000),
    "bcg": Source(1000, ("PPG", "reBAP"), 30000),
    "queensland": Source(100, ("Pleth", "SBP", "DBP"), 3000),
    "ring-bp-dynamic": Source(100, ("ppg_infrared", "sbp", "dbp"), 3000),
    "ppg-bp": Source(1000, ("PPG", "SBP", "DBP"), 2100),
}
