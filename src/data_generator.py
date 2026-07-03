"""Generate synthetic network traffic time-series data for model development."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_network_traffic(
    n_samples: int = 10_000,
    start_date: str = "2024-01-01",
    freq: str = "5min",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Create realistic-looking network traffic with daily/weekly seasonality and noise.

    Returns a DataFrame with timestamp, protocol mix, packet counts, and byte volumes.
    """
    rng = np.random.default_rng(random_state)
    timestamps = pd.date_range(start=start_date, periods=n_samples, freq=freq)

    hour = timestamps.hour + timestamps.minute / 60
    day_of_week = timestamps.dayofweek

    # Business-hour peaks (weekdays) and lower weekend traffic
    daily_pattern = 0.6 + 0.4 * np.sin(2 * np.pi * (hour - 6) / 24)
    weekly_pattern = np.where(day_of_week >= 5, 0.65, 1.0)
    base_load = 500_000 * daily_pattern * weekly_pattern

    # Occasional traffic spikes (e.g., backups, DDoS-like bursts)
    spike_mask = rng.random(n_samples) < 0.02
    spikes = np.where(spike_mask, rng.uniform(1.5, 3.0, n_samples), 1.0)

    noise = rng.normal(1.0, 0.08, n_samples)
    bytes_total = np.maximum(base_load * spikes * noise, 10_000).astype(int)

    tcp_share = np.clip(rng.normal(0.72, 0.05, n_samples), 0.5, 0.9)
    udp_share = np.clip(rng.normal(0.22, 0.04, n_samples), 0.05, 0.4)
    icmp_share = np.clip(1 - tcp_share - udp_share, 0.01, 0.1)

    total_share = tcp_share + udp_share + icmp_share
    tcp_share /= total_share
    udp_share /= total_share
    icmp_share /= total_share

    packets_total = (bytes_total / rng.integers(800, 1500, n_samples)).astype(int)
    packets_total = np.maximum(packets_total, 100)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "bytes_total": bytes_total,
            "bytes_in": (bytes_total * rng.uniform(0.45, 0.55, n_samples)).astype(int),
            "bytes_out": 0,  # filled below
            "packets_total": packets_total,
            "packets_in": (packets_total * rng.uniform(0.45, 0.55, n_samples)).astype(int),
            "packets_out": 0,
            "tcp_ratio": tcp_share,
            "udp_ratio": udp_share,
            "icmp_ratio": icmp_share,
            "active_connections": rng.integers(50, 500, n_samples)
            + (bytes_total // 50_000),
            "hour": timestamps.hour,
            "day_of_week": day_of_week,
            "is_weekend": (day_of_week >= 5).astype(int),
        }
    )

    df["bytes_out"] = df["bytes_total"] - df["bytes_in"]
    df["packets_out"] = df["packets_total"] - df["packets_in"]

    return df


def save_traffic_data(output_path: str | Path, **kwargs) -> Path:
    """Generate and persist traffic data to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_network_traffic(**kwargs)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    import yaml

    config_path = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    data_cfg = config["data"]
    out = save_traffic_data(
        data_cfg["raw_path"],
        n_samples=data_cfg["n_samples"],
        start_date=data_cfg["start_date"],
        freq=data_cfg["freq"],
    )
    print(f"Saved {data_cfg['n_samples']} rows to {out}")
