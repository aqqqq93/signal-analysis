from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ifnet_stage1.config import choose_device

from .signed_iq import infer_signed_iq


def load_radar_record(
    path: str | Path,
    fs: float = 1000.0,
    downsample: int = 3,
    segment_s: tuple[float, float] = (0.1, 4.41),
) -> tuple[np.ndarray, float]:
    values = np.loadtxt(path)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("Radar text file must contain at least I and Q columns.")
    signal = values[:, 0].astype(np.float64) + 1j * values[:, 1].astype(np.float64)
    signal = signal[::downsample]
    fs_out = float(fs) / float(downsample)
    time = np.arange(signal.size, dtype=np.float64) / fs_out
    keep = (time > float(segment_s[0])) & (time < float(segment_s[1]))
    return signal[keep].astype(np.complex64), fs_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the signed I/Q IF network on the set-2 radar record."
    )
    parser.add_argument(
        "--input",
        default="实测数据2/雷达信号数据/Experiment/7.txt",
    )
    parser.add_argument(
        "--checkpoint",
        default="stage2_iccd/runs/signed_iq_radar_v1/latest.pt",
    )
    parser.add_argument(
        "--output-dir",
        default="stage2_iccd/runs/signed_iq_radar_v1/real_radar",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fs", type=float, default=1000.0)
    parser.add_argument("--downsample", type=int, default=3)
    parser.add_argument("--segment-start", type=float, default=0.1)
    parser.add_argument("--segment-end", type=float, default=4.41)
    args = parser.parse_args()

    signal, fs = load_radar_record(
        args.input,
        fs=args.fs,
        downsample=args.downsample,
        segment_s=(args.segment_start, args.segment_end),
    )
    result = infer_signed_iq(
        signal,
        source_fs=fs,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        device=choose_device(args.device),
        label="实测雷达微多普勒",
    )
    printable = {key: value for key, value in result.items() if key != "if_hz"}
    print(json.dumps(printable, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
