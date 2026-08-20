from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


SCENARIOS = (
    "linear",
    "quadratic",
    "cubic",
    "sinusoidal_fm",
    "crossing",
    "near_parallel",
    "local_jump",
    "tangent_or_overlap",
)


@dataclass
class SimConfig:
    fs: float = 1024.0
    n_samples: int = 1024
    num_components: int = 2
    freq_min: float = 35.0
    freq_max: float = 430.0
    snr_db_min: float = -10.0
    snr_db_max: float = 20.0
    scenario_weights: dict[str, float] | None = None
    noise_types: dict[str, float] | None = None
    scenario_params: dict[str, dict] | None = None
    amplitude_params: dict | None = None
    active_components: object = None
    # Optional distribution enrichments (default off; keep legacy configs bit-identical).
    missing_order_probability: float = 0.0
    intermittent_probability: float = 0.0
    intermittent_on_fraction: tuple[float, float] = (0.45, 0.85)


class ChirpSimulator:
    """On-the-fly simulator for supervised IF estimation.

    Frequencies are represented in Hz. Each generated sample returns a fixed
    number of AM-FM components plus the mixture, ground-truth IF curves, and
    clean components.
    """

    def __init__(self, cfg: SimConfig, seed: int = 0):
        self.cfg = cfg
        self.rng = torch.Generator(device="cpu")
        self.rng.manual_seed(seed)
        self.u = torch.linspace(0.0, 1.0, cfg.n_samples)
        self.t = torch.arange(cfg.n_samples, dtype=torch.float32) / cfg.fs

        weights = cfg.scenario_weights or {name: 1.0 for name in SCENARIOS}
        missing = [name for name in SCENARIOS if name not in weights]
        if missing:
            raise ValueError(f"Missing scenario weights for: {missing}")
        self.scenario_names = list(weights.keys())
        self.scenario_probs = self._normalize_probs([weights[k] for k in self.scenario_names])

        noise_types = cfg.noise_types or {"white": 1.0}
        self.noise_names = list(noise_types.keys())
        self.noise_probs = self._normalize_probs([noise_types[k] for k in self.noise_names])

    def generate_batch(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        scenarios: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor | list[str]]:
        signals = []
        clean = []
        components = []
        if_curves = []
        amp_curves = []
        jump_centers = []
        jump_valid = []
        active_masks = []
        scenario_out: list[str] = []
        noise_out: list[str] = []

        for idx in range(batch_size):
            scenario = scenarios[idx % len(scenarios)] if scenarios else self._choice(
                self.scenario_names, self.scenario_probs
            )
            noise_name = self._choice(self.noise_names, self.noise_probs)
            active_count = self._active_count()
            if_hz = self._make_if_curves(scenario)
            metadata = getattr(self, "_last_metadata", {})
            active_indices = self._active_indices(active_count, scenario)
            amps = self._make_amplitudes(active_count, scenario=scenario, active_indices=active_indices)
            comps = self._render_components(if_hz, amps)
            clean_sig = comps.sum(dim=0)
            noisy = self._add_noise(clean_sig, noise_name)
            scale = noisy.std().clamp_min(1.0e-6)
            active_mask = torch.zeros(self.cfg.num_components, dtype=torch.float32)
            active_mask[active_indices] = 1.0

            signals.append(noisy / scale)
            clean.append(clean_sig / scale)
            components.append(comps / scale)
            if_curves.append(if_hz)
            amp_curves.append(amps / scale)
            jump_centers.append(self._metadata_vector(metadata, "jump_center", float("nan"), torch.float32))
            jump_valid.append(self._metadata_vector(metadata, "jump_valid", False, torch.bool))
            active_masks.append(active_mask)
            scenario_out.append(scenario)
            noise_out.append(noise_name)

        target_device = torch.device(device)
        return {
            "signal": torch.stack(signals).to(target_device),
            "clean": torch.stack(clean).to(target_device),
            "components": torch.stack(components).to(target_device),
            "if_hz": torch.stack(if_curves).to(target_device),
            "amplitude": torch.stack(amp_curves).to(target_device),
            "jump_center": torch.stack(jump_centers).to(target_device),
            "jump_valid": torch.stack(jump_valid).to(target_device),
            "active_mask": torch.stack(active_masks).to(target_device),
            "scenario": scenario_out,
            "noise_type": noise_out,
        }

    def _make_if_curves(self, scenario: str) -> torch.Tensor:
        maker = getattr(self, f"_scenario_{scenario}", None)
        if maker is None:
            raise ValueError(f"Unknown scenario: {scenario}")
        result = maker()
        if isinstance(result, tuple):
            curves, metadata = result
            self._last_metadata = metadata
        else:
            curves = result
            self._last_metadata = {}
        if curves.shape[0] < self.cfg.num_components:
            repeats = self.cfg.num_components - curves.shape[0]
            curves = torch.cat([curves, curves[-1:].repeat(repeats, 1)], dim=0)
        curves = curves[: self.cfg.num_components]
        return curves.clamp(self.cfg.freq_min, self.cfg.freq_max)

    def _scenario_linear(self) -> torch.Tensor:
        q = self.cfg.num_components
        curves = []
        base = self._rand(60.0, 140.0)
        for i in range(q):
            offset = i * self._rand(80.0, 135.0)
            slope = self._rand(-65.0, 90.0)
            curves.append(base + offset + slope * self.u)
        return torch.stack(curves)

    def _scenario_quadratic(self) -> torch.Tensor:
        curves = []
        for i in range(self.cfg.num_components):
            center = self._rand(95.0 + 70.0 * i, 175.0 + 80.0 * i)
            a1 = self._rand(-80.0, 80.0)
            a2 = self._rand(-180.0, 180.0)
            curves.append(center + a1 * (self.u - 0.5) + a2 * (self.u - 0.5).pow(2))
        return torch.stack(curves)

    def _scenario_cubic(self) -> torch.Tensor:
        curves = []
        for i in range(self.cfg.num_components):
            center = self._rand(90.0 + 65.0 * i, 170.0 + 75.0 * i)
            z = self.u - 0.5
            curves.append(
                center
                + self._rand(-95.0, 95.0) * z
                + self._rand(-160.0, 160.0) * z.pow(2)
                + self._rand(-260.0, 260.0) * z.pow(3)
            )
        return torch.stack(curves)

    def _scenario_sinusoidal_fm(self) -> torch.Tensor:
        params = self._scenario_params("sinusoidal_fm")
        curves = []
        for i in range(self.cfg.num_components):
            center = self._rand(95.0 + 80.0 * i, 170.0 + 80.0 * i)
            depth = self._rand_range(params, "depth_hz", 18.0, 65.0)
            rate = self._rand_range(params, "rate_cycles", 0.6, 2.5)
            phase = self._rand(0.0, 2.0 * torch.pi)
            trend = self._rand_range(params, "trend_hz", -35.0, 35.0) * (self.u - 0.5)
            curve = center + trend + depth * torch.sin(2.0 * torch.pi * rate * self.u + phase)
            if self._rand(0.0, 1.0) < float(params.get("second_harmonic_prob", 0.0)):
                harmonic_depth = self._rand_range(params, "second_harmonic_depth_hz", 5.0, 22.0)
                harmonic_rate = rate * self._rand_range(params, "second_harmonic_rate_scale", 1.6, 2.4)
                harmonic_phase = self._rand(0.0, 2.0 * torch.pi)
                curve = curve + harmonic_depth * torch.sin(2.0 * torch.pi * harmonic_rate * self.u + harmonic_phase)
            curves.append(curve)
        return torch.stack(curves)

    def _scenario_crossing(self) -> torch.Tensor:
        low = self._rand(65.0, 130.0)
        high = self._rand(270.0, 390.0)
        wiggle = self._rand(0.0, 16.0) * torch.sin(2.0 * torch.pi * self._rand(0.7, 1.4) * self.u)
        first = low + (high - low) * self.u + wiggle
        second = high - (high - low) * self.u - 0.6 * wiggle
        curves = [first, second]
        for i in range(2, self.cfg.num_components):
            curves.append(self._rand(80.0, 360.0) + self._rand(-35.0, 35.0) * self.u)
        return torch.stack(curves)

    def _scenario_near_parallel(self) -> torch.Tensor:
        base = self._rand(90.0, 230.0)
        gap = self._rand(12.0, 32.0)
        common = (
            base
            + self._rand(-45.0, 60.0) * (self.u - 0.5)
            + self._rand(15.0, 45.0) * torch.sin(2.0 * torch.pi * self._rand(0.4, 1.2) * self.u)
        )
        curves = [common + (i - 0.5) * gap for i in range(self.cfg.num_components)]
        return torch.stack(curves)

    def _scenario_local_jump(self) -> torch.Tensor:
        params = self._scenario_params("local_jump")
        curves = []
        centers = []
        valid = []
        jumps = []
        for i in range(self.cfg.num_components):
            base = self._rand(80.0 + 75.0 * i, 155.0 + 75.0 * i)
            slope = self._rand_range(params, "slope_hz", -60.0, 70.0)
            jump = self._rand_signed_range(params, "jump_hz", -95.0, 95.0, "jump_abs_min_hz")
            if i > 0 and self._rand(0.0, 1.0) > float(params.get("component_jump_prob", 1.0)):
                jump = 0.0
            center = self._rand_range(params, "center", 0.25, 0.75)
            width = self._rand_range(params, "width", 0.006, 0.025)
            step = torch.sigmoid((self.u - center) / width)
            bump_width = self._rand_range(params, "bump_width", 0.025, 0.055)
            local_bump = self._rand_range(params, "bump_hz", -35.0, 35.0) * torch.exp(
                -0.5 * ((self.u - center) / bump_width).pow(2)
            )
            curves.append(base + slope * self.u + jump * step + local_bump)
            centers.append(center)
            jumps.append(jump)
            valid.append(abs(float(jump)) >= float(params.get("jump_abs_min_hz", 1.0)))
        metadata = {
            "jump_center": torch.tensor(centers, dtype=torch.float32),
            "jump_valid": torch.tensor(valid, dtype=torch.bool),
            "jump_hz": torch.tensor(jumps, dtype=torch.float32),
        }
        return torch.stack(curves), metadata

    def _scenario_tangent_or_overlap(self) -> torch.Tensor:
        if self._rand(0.0, 1.0) < 0.5:
            return self._tangent_curves()
        return self._short_overlap_curves()

    def _tangent_curves(self) -> torch.Tensor:
        c = self._rand(0.35, 0.65)
        fc = self._rand(145.0, 260.0)
        tilt = self._rand(-35.0, 35.0)
        z = self.u - c
        curv1 = self._rand(280.0, 520.0)
        curv2 = self._rand(70.0, 210.0)
        first = fc + tilt * z + curv1 * z.pow(2)
        second = fc + tilt * z + curv2 * z.pow(2)
        curves = [first, second]
        for i in range(2, self.cfg.num_components):
            curves.append(fc + 90.0 + self._rand(-50.0, 50.0) * self.u)
        return torch.stack(curves)

    def _scenario_harmonic_order(self) -> torch.Tensor:
        """Run-up/run-down order tracks with an approximately harmonic structure."""

        params = self._scenario_params("harmonic_order")
        base = self._rand_range(params, "base_hz", 52.0, 68.0)
        z = self.u - 0.5
        fundamental = (
            base
            + self._rand_range(params, "slope_hz", -16.0, 16.0) * z
            + self._rand_range(params, "curvature_hz", -8.0, 8.0) * z.pow(2)
            + self._rand_range(params, "modulation_hz", 0.5, 2.5)
            * torch.sin(2.0 * torch.pi * self._rand_range(params, "modulation_cycles", 0.3, 1.1) * self.u)
        )
        jitter = self._rand_range(params, "order_jitter_hz", 0.0, 1.2)
        curves = []
        for order in range(1, self.cfg.num_components + 1):
            local = self._rand(-jitter, jitter) if jitter > 0 else 0.0
            curves.append(order * fundamental + local)
        return torch.stack(curves)

    def _scenario_weak_harmonic(self) -> torch.Tensor:
        """Harmonic IF geometry paired with weak high-order amplitudes."""

        params = dict(self._scenario_params("harmonic_order"))
        params.update(self._scenario_params("weak_harmonic"))
        base = self._rand_range(params, "base_hz", 52.0, 68.0)
        z = self.u - 0.5
        fundamental = (
            base
            + self._rand_range(params, "slope_hz", -14.0, 14.0) * z
            + self._rand_range(params, "curvature_hz", -7.0, 7.0) * z.pow(2)
        )
        return torch.stack([order * fundamental for order in range(1, self.cfg.num_components + 1)])

    def _scenario_close_order(self) -> torch.Tensor:
        """Closely spaced order/sideband tracks used by the gear specialist."""

        params = self._scenario_params("close_order")
        center = self._rand_range(params, "center_hz", 95.0, 300.0)
        gap = self._rand_range(params, "gap_hz", 4.0, 14.0)
        z = self.u - 0.5
        common = (
            center
            + self._rand_range(params, "slope_hz", -22.0, 22.0) * z
            + self._rand_range(params, "modulation_hz", 1.0, 6.0)
            * torch.sin(2.0 * torch.pi * self._rand_range(params, "modulation_cycles", 0.35, 1.3) * self.u)
        )
        center_index = 0.5 * (self.cfg.num_components - 1)
        curves = [
            common + (idx - center_index) * gap + self._rand(-0.6, 0.6)
            for idx in range(self.cfg.num_components)
        ]
        return torch.stack(curves)

    def _scenario_acoustic_multitone(self) -> torch.Tensor:
        """High-cycle acoustic ridges after adaptive-window normalization."""

        params = self._scenario_params("acoustic_multitone")
        q = self.cfg.num_components
        low = self._rand_range(params, "low_hz", 85.0, 150.0)
        high = self._rand_range(params, "high_hz", 330.0, 425.0)
        centers = torch.linspace(low, high, q)
        curves = []
        for idx, center in enumerate(centers):
            depth = self._rand_range(params, "depth_hz", 8.0, 38.0)
            rate = self._rand_range(params, "rate_cycles", 0.6, 3.2)
            phase = self._rand(0.0, 2.0 * torch.pi)
            trend = self._rand_range(params, "trend_hz", -35.0, 35.0) * (self.u - 0.5)
            curves.append(center + trend + depth * torch.sin(2.0 * torch.pi * rate * self.u + phase + idx))
        return torch.stack(curves)

    def _scenario_interleaved_crossing(self) -> torch.Tensor:
        """Several close/crossing tracks for difficult K=4–6 counting."""

        params = self._scenario_params("interleaved_crossing")
        q = self.cfg.num_components
        low = self._rand_range(params, "low_hz", 60.0, 115.0)
        high = self._rand_range(params, "high_hz", 330.0, 420.0)
        curves = []
        for idx in range(q):
            direction = 1.0 if idx % 2 == 0 else -1.0
            start = low + (idx // 2) * self._rand_range(params, "gap_hz", 8.0, 22.0)
            end = high - (idx // 2) * self._rand_range(params, "gap_hz", 8.0, 22.0)
            if direction < 0:
                start, end = end, start
            wiggle = self._rand_range(params, "wiggle_hz", 2.0, 14.0) * torch.sin(
                2.0 * torch.pi * self._rand_range(params, "wiggle_cycles", 0.5, 1.8) * self.u
                + self._rand(0.0, 2.0 * torch.pi)
            )
            curves.append(start + (end - start) * self.u + wiggle)
        return torch.stack(curves)

    def _scenario_intermittent_weak(self) -> torch.Tensor:
        """Weak components with time-localized envelopes and close IF gaps."""

        params = self._scenario_params("intermittent_weak")
        center = self._rand_range(params, "center_hz", 100.0, 310.0)
        gap = self._rand_range(params, "gap_hz", 5.0, 18.0)
        common = center + self._rand_range(params, "slope_hz", -45.0, 45.0) * (self.u - 0.5)
        return torch.stack(
            [
                common
                + (idx - 0.5 * (self.cfg.num_components - 1)) * gap
                + self._rand_range(params, "modulation_hz", 0.0, 5.0)
                * torch.sin(2.0 * torch.pi * self._rand_range(params, "modulation_cycles", 0.5, 2.0) * self.u)
                for idx in range(self.cfg.num_components)
            ]
        )

    def _short_overlap_curves(self) -> torch.Tensor:
        c = self._rand(0.35, 0.65)
        half_width = self._rand(0.045, 0.09)
        edge = self._rand(0.006, 0.018)
        common = (
            self._rand(140.0, 250.0)
            + self._rand(-55.0, 55.0) * (self.u - 0.5)
            + self._rand(12.0, 38.0) * torch.sin(2.0 * torch.pi * self._rand(0.5, 1.1) * self.u)
        )
        left = torch.sigmoid((self.u - (c - half_width)) / edge)
        right = torch.sigmoid(((c + half_width) - self.u) / edge)
        overlap_window = left * right
        gap = self._rand(45.0, 95.0) * (1.0 - overlap_window)
        curves = [common - 0.5 * gap, common + 0.5 * gap]
        for i in range(2, self.cfg.num_components):
            curves.append(common + 100.0 + self._rand(-25.0, 25.0) * self.u)
        return torch.stack(curves)

    def _make_amplitudes(
        self,
        active_count: int | None = None,
        scenario: str | None = None,
        active_indices: Sequence[int] | None = None,
    ) -> torch.Tensor:
        amps = []
        active_count = self.cfg.num_components if active_count is None else int(active_count)
        if active_indices is None:
            active_indices = list(range(active_count))
        active_set = {int(idx) for idx in active_indices}
        reference_index = min(active_set) if active_set else -1
        global_params = dict(self.cfg.amplitude_params or {})
        scenario_params = self._scenario_params(str(scenario)) if scenario else {}
        drop_range = scenario_params.get("amplitude_drop_db", global_params.get("secondary_drop_db", [0.0, 12.0]))
        weak_range = scenario_params.get("weak_drop_db", global_params.get("weak_drop_db", [14.0, 30.0]))
        weak_probability = float(
            scenario_params.get("weak_component_probability", global_params.get("weak_component_probability", 0.0))
        )
        intermittent_probability = float(
            scenario_params.get("intermittent_probability", self.cfg.intermittent_probability)
        )
        on_low, on_high = (float(v) for v in self.cfg.intermittent_on_fraction)
        for i in range(self.cfg.num_components):
            if i not in active_set:
                amps.append(torch.zeros_like(self.u))
                continue
            base = self._rand(0.55, 1.15)
            if i != reference_index:
                use_weak = self._rand(0.0, 1.0) < weak_probability
                selected_range = weak_range if use_weak else drop_range
                if isinstance(selected_range, (list, tuple)) and len(selected_range) == 2:
                    db_drop = self._rand(float(selected_range[0]), float(selected_range[1]))
                else:
                    db_drop = float(selected_range)
                base = base * float(10.0 ** (-db_drop / 20.0))
            mod_depth = self._rand(0.04, 0.28)
            rate = self._rand(0.3, 2.0)
            phase = self._rand(0.0, 2.0 * torch.pi)
            envelope = base * (1.0 + mod_depth * torch.sin(2.0 * torch.pi * rate * self.u + phase))
            if self._rand(0.0, 1.0) < 0.35:
                center = self._rand(0.18, 0.82)
                width = self._rand(0.04, 0.16)
                envelope = envelope * (0.35 + 0.65 * torch.exp(-0.5 * ((self.u - center) / width).pow(2)))
            # True on/off birth-death gating: the component exists only inside a
            # contiguous interval (default 45-85% of the record) with smooth edges.
            if (
                intermittent_probability > 0.0
                and i != reference_index
                and self._rand(0.0, 1.0) < intermittent_probability
            ):
                on_fraction = self._rand(on_low, on_high)
                start = self._rand(0.0, 1.0 - on_fraction)
                edge = self._rand(0.008, 0.03)
                gate = torch.sigmoid((self.u - start) / edge) * torch.sigmoid(
                    (start + on_fraction - self.u) / edge
                )
                envelope = envelope * gate
            amps.append(envelope.clamp_min(0.03))
        return torch.stack(amps)

    # Scenarios whose slots carry an order/harmonic identity, where activating a
    # non-contiguous subset ("missing middle order") is physically meaningful.
    _MISSING_ORDER_SCENARIOS = frozenset(
        {
            "harmonic_order",
            "weak_harmonic",
            "close_order",
            "acoustic_multitone",
            "interleaved_crossing",
            "intermittent_weak",
        }
    )

    def _active_indices(self, active_count: int, scenario: str) -> list[int]:
        """Slot indices of the active components (legacy: the first active_count)."""
        q = self.cfg.num_components
        if active_count >= q:
            return list(range(q))
        probability = float(
            self._scenario_params(scenario).get(
                "missing_order_probability", self.cfg.missing_order_probability
            )
        )
        # Ordered so legacy configs (probability == 0) consume no extra RNG draws.
        if (
            probability > 0.0
            and scenario in self._MISSING_ORDER_SCENARIOS
            and self._rand(0.0, 1.0) < probability
        ):
            chosen = torch.randperm(q, generator=self.rng)[:active_count].tolist()
            return sorted(int(idx) for idx in chosen)
        return list(range(active_count))

    def _active_count(self) -> int:
        if self.cfg.active_components is None:
            return self.cfg.num_components
        value = self.cfg.active_components
        if isinstance(value, dict):
            names = [int(key) for key in value]
            probs = self._normalize_probs([float(value[str(name)] if str(name) in value else value[name]) for name in names])
            return max(1, min(self.cfg.num_components, names[torch.multinomial(probs, 1, generator=self.rng).item()]))
        if isinstance(value, (list, tuple)):
            choices = [int(item) for item in value]
            idx = int(torch.randint(len(choices), (), generator=self.rng).item())
            return max(1, min(self.cfg.num_components, choices[idx]))
        return max(1, min(self.cfg.num_components, int(value)))

    def _render_components(self, if_hz: torch.Tensor, amps: torch.Tensor) -> torch.Tensor:
        phase0 = 2.0 * torch.pi * torch.rand(self.cfg.num_components, generator=self.rng)
        phase = 2.0 * torch.pi * torch.cumsum(if_hz / self.cfg.fs, dim=-1) + phase0[:, None]
        return amps * torch.cos(phase)

    def _add_noise(self, clean: torch.Tensor, noise_name: str) -> torch.Tensor:
        snr = self._rand(self.cfg.snr_db_min, self.cfg.snr_db_max)
        noise = torch.randn(clean.shape, generator=self.rng)
        if noise_name == "colored":
            kernel_size = int(self._rand(7.0, 23.0))
            kernel_size = max(3, kernel_size | 1)
            kernel = torch.hann_window(kernel_size)
            kernel = kernel / kernel.sum().clamp_min(1.0e-6)
            noise = F.conv1d(
                noise.view(1, 1, -1),
                kernel.view(1, 1, -1),
                padding=kernel_size // 2,
            ).view(-1)
        elif noise_name == "impulsive":
            mask = torch.rand(clean.shape, generator=self.rng) < self._rand(0.002, 0.014)
            spikes = torch.randn(clean.shape, generator=self.rng) * self._rand(4.0, 10.0)
            noise = noise + mask.float() * spikes
        elif noise_name == "trend":
            trend = self._rand(-1.0, 1.0) * (self.u - 0.5)
            trend = trend + self._rand(0.1, 0.8) * torch.sin(2.0 * torch.pi * self._rand(0.4, 1.2) * self.u)
            noise = noise + trend
        elif noise_name != "white":
            raise ValueError(f"Unknown noise type: {noise_name}")

        sig_power = clean.pow(2).mean().clamp_min(1.0e-9)
        noise_power = noise.pow(2).mean().clamp_min(1.0e-9)
        target_noise_power = sig_power / (10.0 ** (float(snr) / 10.0))
        noise = noise * torch.sqrt(target_noise_power / noise_power)
        return clean + noise

    def _choice(self, names: Sequence[str], probs: torch.Tensor) -> str:
        idx = torch.multinomial(probs, 1, generator=self.rng).item()
        return names[idx]

    @staticmethod
    def _normalize_probs(values: Sequence[float]) -> torch.Tensor:
        probs = torch.tensor(values, dtype=torch.float32)
        probs = probs.clamp_min(0)
        if probs.sum() <= 0:
            raise ValueError("At least one sampling weight must be positive.")
        return probs / probs.sum()

    def _rand(self, low: float, high: float) -> float:
        return float(torch.empty((), dtype=torch.float32).uniform_(low, high, generator=self.rng))

    def _scenario_params(self, scenario: str) -> dict:
        if not self.cfg.scenario_params:
            return {}
        value = self.cfg.scenario_params.get(scenario, {})
        return dict(value) if isinstance(value, dict) else {}

    def _rand_range(self, params: dict, key: str, low: float, high: float) -> float:
        value = params.get(key)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return self._rand(float(value[0]), float(value[1]))
        if isinstance(value, (int, float)):
            return float(value)
        return self._rand(low, high)

    def _rand_signed_range(
        self,
        params: dict,
        key: str,
        low: float,
        high: float,
        min_abs_key: str,
    ) -> float:
        min_abs = abs(float(params.get(min_abs_key, 0.0)))
        for _ in range(12):
            value = self._rand_range(params, key, low, high)
            if abs(value) >= min_abs:
                return value
        sign = -1.0 if self._rand(0.0, 1.0) < 0.5 else 1.0
        upper = max(abs(float(low)), abs(float(high)), min_abs)
        return sign * self._rand(min_abs, upper)

    def _metadata_vector(self, metadata: dict, key: str, default: float | bool, dtype: torch.dtype) -> torch.Tensor:
        value = metadata.get(key)
        if value is None:
            tensor = torch.full((self.cfg.num_components,), default, dtype=dtype)
        else:
            tensor = torch.as_tensor(value, dtype=dtype)
            if tensor.ndim == 0:
                tensor = tensor.view(1)
            if tensor.numel() < self.cfg.num_components:
                pad = torch.full((self.cfg.num_components - tensor.numel(),), default, dtype=dtype)
                tensor = torch.cat([tensor, pad], dim=0)
            tensor = tensor[: self.cfg.num_components]
        return tensor


def sim_config_from_dict(data: dict) -> SimConfig:
    return SimConfig(
        fs=float(data.get("fs", 1024.0)),
        n_samples=int(data.get("n_samples", 1024)),
        num_components=int(data.get("num_components", 2)),
        freq_min=float(data.get("freq_min", 35.0)),
        freq_max=float(data.get("freq_max", 430.0)),
        snr_db_min=float(data.get("snr_db_min", -10.0)),
        snr_db_max=float(data.get("snr_db_max", 20.0)),
        scenario_weights=dict(data.get("scenario_weights", {name: 1.0 for name in SCENARIOS})),
        noise_types=dict(data.get("noise_types", {"white": 1.0})),
        scenario_params=dict(data.get("scenario_params", {})),
        amplitude_params=dict(data.get("amplitude_params", {})),
        active_components=data.get("active_components"),
        missing_order_probability=float(data.get("missing_order_probability", 0.0)),
        intermittent_probability=float(data.get("intermittent_probability", 0.0)),
        intermittent_on_fraction=tuple(data.get("intermittent_on_fraction", (0.45, 0.85))),
    )
