from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ifnet_stage1.tf import feature_channels, log_spectrogram, stft_config_from_dict

from .active_count import (
    ActiveCountClassifier,
    active_count_config_from_dict,
    active_count_names,
    compute_peak_count_features,
)
from .differentiable_iccd import iccd_config_from_dict
from .model import Stage2ICCDModel, stage2_model_config_from_dict
from .train_stage2 import (
    build_refinement_extra,
    get_candidates,
    load_stage2_model_state,
    make_candidate_provider,
)
from .train_takeover_selector import TakeoverSelectorMLP, selector_features
from .train_multiway_selector import predict_model_choice
from ifnet_stage1.simulation import sim_config_from_dict


DIFFICULT_SCENARIOS = {"crossing", "sinusoidal_fm", "tangent_or_overlap"}


@dataclass
class P15PipelineConfig:
    active_checkpoint: str = "stage2_iccd/runs/active_count_simple_near_parallel/latest.pt"
    middle_active_checkpoint: str | None = None
    middle_b_active_checkpoint: str | None = None
    middle_c_active_checkpoint: str | None = None
    middle_d_active_checkpoint: str | None = None
    middle_endpoint_confidence_threshold: float = 0.0
    middle_min_primary_confidence: float = 0.25
    takeover_selector_checkpoint: str | None = None
    takeover_threshold: float = 0.5
    takeover_endpoint_threshold: float | None = None
    single_checkpoint: str = "stage2_iccd/runs/simple_single_component/latest.pt"
    multi_checkpoint: str = "stage2_iccd/runs/simple_multicomponent_long/latest.pt"
    local_jump_checkpoint: str = "stage2_iccd/runs/local_jump_segmented_p1/latest.pt"
    all_expert_checkpoint: str = "stage2_iccd/runs/all_multiexpert_ohem_p1/latest.pt"
    crossing_checkpoint: str | None = None
    three_checkpoint: str | None = None
    variable_checkpoint: str | None = None
    low_confidence_all_expert_threshold: float = 0.58
    near_parallel_second_peak_rate: float = 0.18
    near_parallel_second_peak_ratio: float = 0.32
    variable_min_confidence: float = 0.18
    use_scenario_hints: bool = True


class Stage2Branch:
    def __init__(self, name: str, checkpoint: str | Path, device: torch.device):
        self.name = str(name)
        self.checkpoint = str(checkpoint)
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        self.cfg = ckpt["config"]
        self.sim_cfg = sim_config_from_dict(self.cfg["data"])
        iccd_cfg = iccd_config_from_dict({**self.cfg["iccd"], "fs": self.sim_cfg.fs, "n_samples": self.sim_cfg.n_samples})
        model_cfg = stage2_model_config_from_dict(
            {
                **self.cfg["model"],
                "num_candidates": int(
                    self.cfg.get("init", {}).get("num_candidates", self.cfg["model"].get("num_candidates", 2))
                ),
                "freq_min": self.sim_cfg.freq_min,
                "freq_max": self.sim_cfg.freq_max,
            }
        )
        self.model = Stage2ICCDModel(iccd_cfg, model_cfg, num_components=self.sim_cfg.num_components).to(device)
        load_stage2_model_state(self.model, ckpt["model"])
        self.model.eval()
        self.init_cfg = self.cfg.get("init", {})
        self.provider = make_candidate_provider(self.init_cfg, device=device, seed=int(self.cfg.get("seed", 0)) + 5051)
        if "provider" in ckpt and hasattr(self.provider, "load_state_dict"):
            self.provider.load_state_dict(ckpt["provider"])
        self.weights = self.cfg["train"].get("loss", {})
        self.refinement_extra_cfg = self.cfg.get("train", {}).get("refinement_extra", {})

    @torch.no_grad()
    def run(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        candidate_if = get_candidates(self.provider, self.init_cfg, batch["signal"], batch["if_hz"], batch["if_hz"].shape[-1])
        candidate_if = candidate_if.clamp(self.sim_cfg.freq_min, self.sim_cfg.freq_max).detach()
        refinement_extra = build_refinement_extra(
            batch,
            self.model.model_cfg,
            batch["if_hz"].shape[-1],
            self.refinement_extra_cfg,
        )
        out = self.model(batch["signal"], candidate_if, refinement_extra=refinement_extra)
        requested = batch.get("requested_active_count")
        if isinstance(requested, torch.Tensor) and self.sim_cfg.num_components > 3:
            out = select_active_component_slots(out, requested)
        return out


class P15Stage2Pipeline:
    """Stable P1.5 inference wrapper around the best current Stage2 branches."""

    def __init__(self, cfg: P15PipelineConfig | None = None, device: torch.device | str = "cpu"):
        self.cfg = cfg or P15PipelineConfig()
        self.device = torch.device(device)
        active_ckpt = torch.load(self.cfg.active_checkpoint, map_location=self.device, weights_only=False)
        self.active_cfg = active_ckpt["config"]
        self.stft_cfg = stft_config_from_dict(self.active_cfg["stft"])
        active_model_cfg = active_count_config_from_dict(active_ckpt.get("model_cfg", self.active_cfg.get("active_count")))
        self.active_include_reject = active_model_cfg.include_reject_class
        self.active_names = tuple(
            active_ckpt.get(
                "active_count_names",
                active_count_names(
                    active_model_cfg.num_classes,
                    include_reject_class=active_model_cfg.include_reject_class,
                ),
            )
        )
        self.active_model = ActiveCountClassifier(
            feature_channels(self.stft_cfg),
            active_model_cfg,
            num_classes=len(self.active_names),
        ).to(self.device)
        self.active_model.load_state_dict(active_ckpt["model"])
        self.active_model.eval()
        self.middle_active_model = None
        self.middle_stft_cfg = None
        if self.cfg.middle_active_checkpoint:
            self.middle_active_model, self.middle_stft_cfg = self._load_middle_active_model(
                self.cfg.middle_active_checkpoint, "Middle"
            )
        self.middle_b_active_model = None
        self.middle_b_stft_cfg = None
        if self.cfg.middle_b_active_checkpoint:
            self.middle_b_active_model, self.middle_b_stft_cfg = self._load_middle_active_model(
                self.cfg.middle_b_active_checkpoint, "Middle-B"
            )
        self.middle_c_active_model = None
        self.middle_c_stft_cfg = None
        if self.cfg.middle_c_active_checkpoint:
            self.middle_c_active_model, self.middle_c_stft_cfg = self._load_middle_active_model(
                self.cfg.middle_c_active_checkpoint, "Middle-C"
            )
        self.middle_d_active_model = None
        self.middle_d_stft_cfg = None
        if self.cfg.middle_d_active_checkpoint:
            self.middle_d_active_model, self.middle_d_stft_cfg = self._load_middle_active_model(
                self.cfg.middle_d_active_checkpoint, "Middle-D"
            )
        self.takeover_selector = None
        self.takeover_feature_mean = None
        self.takeover_feature_std = None
        self.takeover_multiway_bundle = None
        if self.cfg.takeover_selector_checkpoint:
            if self.middle_active_model is None:
                raise ValueError("A takeover selector requires middle_active_checkpoint to be set.")
            bundle = torch.load(
                self.cfg.takeover_selector_checkpoint,
                map_location=self.device,
                weights_only=False,
            )
            if "kind" in bundle:
                # Multiway selector bundle (train_multiway_selector).
                if bundle["kind"] != "mlp":
                    raise ValueError("P15Stage2Pipeline supports only MLP multiway selectors.")
                n_models = int(bundle["n_models"])
                n_slots = sum(
                    slot is not None
                    for slot in (
                        self.middle_active_model,
                        self.middle_b_active_model,
                        self.middle_c_active_model,
                        self.middle_d_active_model,
                    )
                )
                if n_models != 1 + n_slots:
                    raise ValueError(
                        f"Multiway selector expects {n_models} members but {1 + n_slots} models are "
                        "configured (primary + middle/middle_b/middle_c in member order)."
                    )
                self.takeover_multiway_bundle = bundle
            else:
                self.takeover_selector = TakeoverSelectorMLP(int(bundle["in_dim"])).to(self.device)
                self.takeover_selector.load_state_dict(bundle["model"])
                self.takeover_selector.eval()
                self.takeover_feature_mean = np.asarray(bundle["feature_mean"], dtype=np.float32)
                self.takeover_feature_std = np.asarray(bundle["feature_std"], dtype=np.float32)
        self.branches = {
            "single": Stage2Branch("single", self.cfg.single_checkpoint, self.device),
            "multi": Stage2Branch("multi", self.cfg.multi_checkpoint, self.device),
            "local_jump": Stage2Branch("local_jump", self.cfg.local_jump_checkpoint, self.device),
            "all_expert": Stage2Branch("all_expert", self.cfg.all_expert_checkpoint, self.device),
        }
        if self.cfg.crossing_checkpoint:
            self.branches["crossing"] = Stage2Branch("crossing", self.cfg.crossing_checkpoint, self.device)
        if self.cfg.three_checkpoint:
            self.branches["three"] = Stage2Branch("three", self.cfg.three_checkpoint, self.device)
        if self.cfg.variable_checkpoint:
            self.branches["variable"] = Stage2Branch("variable", self.cfg.variable_checkpoint, self.device)

    def _load_middle_active_model(
        self, checkpoint: str, tag: str
    ) -> tuple[ActiveCountClassifier, Any | None]:
        """Load a middle active-count specialist; returns (model, stft_cfg or None).

        Heterogeneous-scale pairs (e.g. 3-scale primary + 4-scale middle) need
        per-model features; identical STFT configs return None to share them.
        """
        middle_ckpt = torch.load(checkpoint, map_location=self.device, weights_only=False)
        middle_model_cfg = active_count_config_from_dict(
            middle_ckpt.get("model_cfg", middle_ckpt["config"].get("active_count"))
        )
        middle_stft_cfg = None
        if dict(middle_ckpt["config"].get("stft", {})) != dict(self.active_cfg.get("stft", {})):
            middle_stft_cfg = stft_config_from_dict(middle_ckpt["config"]["stft"])
        middle_names = tuple(
            middle_ckpt.get(
                "active_count_names",
                active_count_names(
                    middle_model_cfg.num_classes,
                    include_reject_class=middle_model_cfg.include_reject_class,
                ),
            )
        )
        if middle_names != self.active_names:
            raise ValueError(f"{tag} and primary active-count class names do not match.")
        model = ActiveCountClassifier(
            feature_channels(middle_stft_cfg or self.stft_cfg),
            middle_model_cfg,
            num_classes=len(self.active_names),
        ).to(self.device)
        model.load_state_dict(middle_ckpt["model"])
        model.eval()
        return model, middle_stft_cfg

    @torch.no_grad()
    def run(
        self,
        batch: dict[str, Any],
        fs: float,
        scenario_hints: Sequence[str] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        route = self.route(batch["signal"], fs, scenario_hints=scenario_hints)
        outputs: dict[int, dict[str, torch.Tensor]] = {}
        routed_batch = dict(batch)
        routed_batch["requested_active_count"] = route["active_pred"]
        for branch_name in sorted(set(route["branch"])):
            mask = torch.tensor([name == branch_name for name in route["branch"]], device=self.device, dtype=torch.bool)
            sub_batch = slice_batch(routed_batch, mask)
            sub_out = self.branches[branch_name].run(sub_batch)
            keep = torch.where(mask)[0].detach().cpu().tolist()
            for local_idx, original_idx in enumerate(keep):
                outputs[int(original_idx)] = {key: _select_sample(value, local_idx) for key, value in sub_out.items()}
        merged = merge_sample_outputs(outputs, batch_size=batch["signal"].shape[0], device=self.device)
        route["candidate_top2_weights"], route["candidate_top2_indices"] = topk_candidate_weights(
            merged.get("candidate_weights"),
            k=2,
        )
        if "refined_if_hz" in merged:
            merged["identity_stable_if_hz"] = identity_stable_if(merged["refined_if_hz"])
        rejected = route["active_pred"] == 0
        if bool(rejected.any()):
            for key in ("components", "reconstruction"):
                value = merged.get(key)
                if isinstance(value, torch.Tensor) and value.shape[:1] == rejected.shape:
                    value = value.clone()
                    value[rejected] = 0.0
                    merged[key] = value
        return merged, route

    @torch.no_grad()
    def route(
        self,
        signal: torch.Tensor,
        fs: float,
        scenario_hints: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        feats, _ = log_spectrogram(signal, self.stft_cfg, fs)
        primary_logits = self.active_model(feats)
        logits = primary_logits
        middle_used = torch.zeros(signal.shape[0], device=signal.device, dtype=torch.bool)
        takeover_prob = None
        multiway_choice = None
        if self.middle_active_model is not None:
            if self.middle_stft_cfg is not None:
                middle_feats, _ = log_spectrogram(signal, self.middle_stft_cfg, fs)
            else:
                middle_feats = feats
            middle_logits = self.middle_active_model(middle_feats)
            if self.takeover_multiway_bundle is not None:
                # Multiway learned selector: primary + configured middles in A/B/C member order.
                member_logits = [primary_logits, middle_logits]
                member_feats = [feats, middle_feats]
                for slot_model, slot_stft in (
                    (self.middle_b_active_model, self.middle_b_stft_cfg),
                    (self.middle_c_active_model, self.middle_c_stft_cfg),
                    (self.middle_d_active_model, self.middle_d_stft_cfg),
                ):
                    if slot_model is None:
                        continue
                    if slot_stft is not None:
                        slot_feats, _ = log_spectrogram(signal, slot_stft, fs)
                    else:
                        slot_feats = feats
                    member_feats.append(slot_feats)
                    member_logits.append(slot_model(slot_feats))
                probs_list = [torch.softmax(member, dim=1).cpu().numpy() for member in member_logits]
                tf_list = None
                if self.takeover_multiway_bundle.get("use_tf_features"):
                    tf_list = [
                        compute_peak_count_features(member_feat, 8).cpu().numpy()
                        for member_feat in member_feats
                    ]
                choice, scores = predict_model_choice(
                    self.takeover_multiway_bundle,
                    probs_list,
                    float(self.cfg.takeover_threshold),
                    self.cfg.takeover_endpoint_threshold,
                    tf_list=tf_list,
                )
                choice_t = torch.from_numpy(choice).to(signal.device)
                stacked = torch.stack(member_logits, dim=1)
                gather_index = choice_t.view(-1, 1, 1).expand(-1, 1, stacked.shape[2])
                logits = stacked.gather(1, gather_index).squeeze(1)
                middle_used = choice_t != 0
                multiway_choice = choice_t
                takeover_prob = torch.from_numpy(
                    scores[np.arange(scores.shape[0]), choice].astype(np.float32)
                ).to(signal.device)
            else:
                if self.takeover_selector is not None:
                    # Learned takeover: the selector fully replaces the rule gate.
                    probs_primary = torch.softmax(primary_logits, dim=1).cpu().numpy()
                    probs_middle = torch.softmax(middle_logits, dim=1).cpu().numpy()
                    features = selector_features(probs_primary, probs_middle)
                    features = (features - self.takeover_feature_mean) / self.takeover_feature_std
                    takeover_prob = torch.sigmoid(
                        self.takeover_selector(torch.from_numpy(features).to(self.device))
                    ).to(signal.device)
                    middle_used = takeover_prob > float(self.cfg.takeover_threshold)
                else:
                    primary_probs = torch.softmax(primary_logits, dim=1)
                    primary_confidence, primary_class = primary_probs.max(dim=1)
                    primary_count = torch.tensor(
                        [
                            _active_name_to_count(self.active_names[int(index)])
                            for index in primary_class.detach().cpu().tolist()
                        ],
                        device=signal.device,
                        dtype=torch.long,
                    )
                    middle_used = (
                        (primary_count >= 2)
                        & (primary_count <= 5)
                        & (
                            primary_confidence
                            >= float(self.cfg.middle_min_primary_confidence)
                        )
                    )
                    middle_used = middle_used | (
                        ((primary_count == 1) | (primary_count == 6))
                        & (
                            primary_confidence
                            < float(self.cfg.middle_endpoint_confidence_threshold)
                        )
                    )
                logits = torch.where(middle_used[:, None], middle_logits, primary_logits)
        probs = torch.softmax(logits, dim=1)
        pred_class = probs.argmax(dim=1)
        active_pred = torch.tensor(
            [_active_name_to_count(self.active_names[int(index)]) for index in pred_class.detach().cpu().tolist()],
            device=signal.device,
            dtype=torch.long,
        )
        confidence = probs.max(dim=1).values
        peak_features = compute_peak_count_features(feats, 8)
        second_peak_rate = peak_features[:, 0]
        second_peak_ratio = peak_features[:, 5]
        hints = list(scenario_hints) if scenario_hints is not None else [None] * signal.shape[0]
        if len(hints) != signal.shape[0]:
            raise ValueError("scenario_hints must have one item per sample.")
        branches: list[str] = []
        for idx, hint in enumerate(hints):
            active_count = int(active_pred[idx])
            if active_count <= 0:
                branches.append("single")
                continue
            if active_count <= 1:
                branch = "single"
            elif active_count == 2:
                branch = "multi"
            elif active_count == 3 and "three" in self.branches:
                branch = "three"
            elif active_count >= 4 and "variable" in self.branches:
                branch = "variable"
            else:
                branch = "all_expert"
            near_parallel_has_two_ridges = (
                hint == "near_parallel"
                and active_count > 1
                and float(second_peak_rate[idx]) >= self.cfg.near_parallel_second_peak_rate
                and float(second_peak_ratio[idx]) >= self.cfg.near_parallel_second_peak_ratio
            )
            if self.cfg.use_scenario_hints and hint == "local_jump":
                branch = "local_jump"
            elif self.cfg.use_scenario_hints and hint == "crossing" and "crossing" in self.branches:
                branch = "crossing"
            elif self.cfg.use_scenario_hints and hint in DIFFICULT_SCENARIOS:
                branch = "all_expert"
            elif self.cfg.use_scenario_hints and near_parallel_has_two_ridges:
                branch = "multi"
            elif (
                active_count > 0
                and float(confidence[idx]) < self.cfg.low_confidence_all_expert_threshold
                and not (
                    branch == "variable"
                    and float(confidence[idx]) >= self.cfg.variable_min_confidence
                )
            ):
                branch = "all_expert"
            branches.append(branch)
        return {
            "branch": branches,
            "active_pred": active_pred,
            "active_class_index": pred_class,
            "active_rejected": active_pred == 0,
            "active_confidence": confidence,
            "active_probs": probs,
            "middle_active_used": middle_used,
            "middle_takeover_prob": takeover_prob,
            "multiway_choice": multiway_choice,
            "second_peak_rate": second_peak_rate,
            "second_peak_ratio": second_peak_ratio,
        }


def _active_name_to_count(name: str) -> int:
    if str(name) == "reject":
        return 0
    if str(name).startswith("active_"):
        return int(str(name).split("_", 1)[1])
    raise ValueError(f"Unsupported active-count class name: {name}")


def slice_batch(batch: dict[str, Any], mask: torch.Tensor) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.shape[:1] == mask.shape[:1]:
            out[key] = value[mask]
        elif isinstance(value, list) and len(value) == mask.numel():
            keep = mask.detach().cpu().tolist()
            out[key] = [item for item, use in zip(value, keep, strict=False) if use]
        else:
            out[key] = value
    return out


def merge_sample_outputs(
    outputs: dict[int, dict[str, torch.Tensor]],
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if len(outputs) != batch_size:
        raise ValueError(f"Expected {batch_size} sample outputs, got {len(outputs)}.")
    keys = sorted(set().union(*(item.keys() for item in outputs.values())))
    merged: dict[str, torch.Tensor] = {}
    for key in keys:
        values = [outputs[idx][key] for idx in range(batch_size) if key in outputs[idx]]
        if not values:
            continue
        if values[0].ndim == 0:
            merged[key] = torch.stack([value.to(device) for value in values], dim=0)
            continue
        target_shape = list(values[0].shape)
        if key == "candidate_weights":
            target_shape[0] = max(value.shape[0] for value in values)
            padded = []
            for value in values:
                if value.shape[0] < target_shape[0]:
                    pad = value.new_zeros((target_shape[0] - value.shape[0],))
                    value = torch.cat([value, pad], dim=0)
                padded.append(value.to(device))
            merged[key] = torch.stack(padded, dim=0)
            continue
        if not all(tuple(value.shape) == tuple(values[0].shape) for value in values):
            continue
        merged[key] = torch.stack([value.to(device) for value in values], dim=0)
    return merged


def topk_candidate_weights(weights: torch.Tensor | None, k: int = 2) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if weights is None:
        return None, None
    masked = torch.nan_to_num(weights, nan=-1.0)
    count = min(int(k), masked.shape[1])
    values, indices = masked.topk(k=count, dim=1)
    values = values.clamp_min(0.0)
    if count < k:
        pad_v = values.new_zeros((values.shape[0], k - count))
        pad_i = indices.new_full((indices.shape[0], k - count), -1)
        values = torch.cat([values, pad_v], dim=1)
        indices = torch.cat([indices, pad_i], dim=1)
    return values, indices


def identity_stable_if(if_hz: torch.Tensor) -> torch.Tensor:
    if if_hz.ndim != 3 or if_hz.shape[1] < 2:
        return if_hz
    # Hungarian matching handles 3+ slots; keep/flip is only a complete
    # permutation search for exactly 2 slots (3 slots would miss 4 of 6 orders).
    if if_hz.shape[1] >= 3:
        from scipy.optimize import linear_sum_assignment

        stable = if_hz.clone()
        for bidx in range(if_hz.shape[0]):
            previous = stable[bidx, :, 0]
            velocity = torch.zeros_like(previous)
            for tidx in range(1, if_hz.shape[-1]):
                current = if_hz[bidx, :, tidx]
                predicted = previous + velocity
                cost = (predicted[:, None] - current[None, :]).abs()
                row_idx, column_idx = linear_sum_assignment(cost.detach().cpu().numpy())
                reordered = current[torch.as_tensor(column_idx, device=current.device)]
                stable[bidx, torch.as_tensor(row_idx, device=current.device), tidx] = reordered
                new_velocity = reordered - previous
                velocity = 0.7 * velocity + 0.3 * new_velocity
                previous = reordered
        return stable
    stable = if_hz.clone()
    for bidx in range(if_hz.shape[0]):
        prev = stable[bidx, :, 0]
        for tidx in range(1, if_hz.shape[-1]):
            current = stable[bidx, :, tidx].clone()
            keep_cost = (current - prev).abs().sum()
            swap = torch.flip(current, dims=(0,))
            swap_cost = (swap - prev).abs().sum()
            if swap_cost < keep_cost:
                stable[bidx, :, tidx] = swap
                current = swap
            prev = current
    return stable


def select_active_component_slots(
    out: dict[str, torch.Tensor],
    requested_active_count: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Move the strongest requested components to the leading slots.

    A six-slot ICCD solve is kept internally, but inference reconstruction only
    sums the requested number of energetic components. This gives variable-K
    behavior without changing tensor shapes or destabilizing legacy branches.
    """

    components = out.get("components")
    if components is None or components.ndim != 3:
        return out
    bsz, num_components, _ = components.shape
    requested = requested_active_count.to(device=components.device).round().long().clamp(1, num_components)
    energy = components.pow(2).mean(dim=-1)
    order = energy.argsort(dim=1, descending=True)
    result = dict(out)
    component_keys = ("components", "if_hz", "initial_if_hz", "delta_if_hz", "refined_if_hz")
    for key in component_keys:
        value = out.get(key)
        if not isinstance(value, torch.Tensor) or value.ndim < 2 or value.shape[:2] != (bsz, num_components):
            continue
        gather_shape = [bsz, num_components] + [1] * (value.ndim - 2)
        gather_index = order.view(*gather_shape).expand_as(value)
        result[key] = value.gather(1, gather_index)
    selected_components = result["components"].clone()
    slot_index = torch.arange(num_components, device=components.device).view(1, -1)
    active_slot_mask = slot_index < requested.view(-1, 1)
    selected_components = selected_components * active_slot_mask.unsqueeze(-1).to(selected_components.dtype)
    result["components"] = selected_components
    result["reconstruction"] = selected_components.sum(dim=1)
    result["active_slot_mask"] = active_slot_mask.to(selected_components.dtype)
    result["component_energy"] = energy.gather(1, order)
    return result


def _select_sample(value: torch.Tensor, index: int) -> torch.Tensor:
    if value.ndim == 0:
        return value
    return value[index]
