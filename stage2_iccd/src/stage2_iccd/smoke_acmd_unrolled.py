from __future__ import annotations

import json

import torch

from ifnet_stage1.simulation import ChirpSimulator, SimConfig

from .acmd_unrolled import ACMDUnrolledConfig, ACMDUnrolledRefiner
from .differentiable_iccd import ICCDConfig
from .losses import reconstruction_snr_db


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim_cfg = SimConfig(
        n_samples=192,
        num_components=2,
        snr_db_min=16.0,
        snr_db_max=22.0,
        scenario_weights={
            "linear": 1.0,
            "quadratic": 1.0,
            "cubic": 0.0,
            "sinusoidal_fm": 0.0,
            "crossing": 0.0,
            "near_parallel": 1.0,
            "local_jump": 0.0,
            "tangent_or_overlap": 0.0,
        },
    )
    simulator = ChirpSimulator(sim_cfg, seed=17)
    batch = simulator.generate_batch(2, device=device)
    initial_if = (batch["if_hz"] + 8.0 * torch.randn_like(batch["if_hz"])).clamp(sim_cfg.freq_min, sim_cfg.freq_max)
    model = ACMDUnrolledRefiner(
        ICCDConfig(
            fs=sim_cfg.fs,
            n_samples=sim_cfg.n_samples,
            amplitude_order=4,
            alpha_init=0.5,
            freq_min=sim_cfg.freq_min,
            freq_max=sim_cfg.freq_max,
        ),
        ACMDUnrolledConfig(
            num_layers=2,
            beta_init=1.0e-3,
            step_init=0.25,
            max_delta_hz=35.0,
            freq_min=sim_cfg.freq_min,
            freq_max=sim_cfg.freq_max,
        ),
        num_components=sim_cfg.num_components,
    ).to(device)
    out = model(batch["signal"], initial_if)
    loss_rec = (out["reconstruction"] - batch["clean"]).pow(2).mean()
    loss_if = (out["refined_if_hz"] - batch["if_hz"]).abs().mean() / sim_cfg.fs
    loss = loss_rec + 0.05 * loss_if
    loss.backward()

    initial_mae = (initial_if - batch["if_hz"]).abs().mean()
    refined_mae = (out["refined_if_hz"] - batch["if_hz"]).abs().mean()
    result = {
        "loss": float(loss.detach().cpu()),
        "initial_if_mae_hz": float(initial_mae.detach().cpu()),
        "refined_if_mae_hz": float(refined_mae.detach().cpu()),
        "snr_db": float(reconstruction_snr_db(batch["clean"], out["reconstruction"]).mean().detach().cpu()),
        "alpha_grad_ok": model.iccd.raw_alpha.grad is not None,
        "beta_grad_ok": all(block.raw_beta.grad is not None for block in model.blocks),
        "step_grad_ok": all(block.raw_step.grad is not None for block in model.blocks),
        "num_layers": len(out["acmd_history"]),
        "output_shape": list(out["components"].shape),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
