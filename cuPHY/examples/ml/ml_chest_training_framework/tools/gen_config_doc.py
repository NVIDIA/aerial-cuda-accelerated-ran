# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regenerate the field tables of docs/CONFIG.md from the config dataclasses.

    python tools/gen_config_doc.py           # rewrite the tables in docs/CONFIG.md
    python tools/gen_config_doc.py --check   # exit 1 if docs/CONFIG.md is out of date

Field names, types and defaults come from configs/{train,model}.py; the "meaning" column
comes from MEANINGS below. The script fails if a dataclass field has no meaning or a
meaning names a field that no longer exists, so the reference cannot drift silently.
Tables are written between ``<!-- BEGIN <section> -->`` / ``<!-- END <section> -->`` markers.
"""
import dataclasses
import os
import re
import sys
import typing
from typing import Any, Tuple

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from configs import ModelConfig, OptimizerConfig, QuantConfig, SchedulerConfig, TrainConfig  # noqa: E402

DOC = os.path.join(ROOT, "docs", "CONFIG.md")

# section -> [(group title, [(field, meaning), ...]), ...]
MEANINGS = {
    "train": [
        ("Run", [
            ("log_name", "run name; outputs go to `<output_dir>/<log_name>/`"),
            ("output_dir", "parent directory of all runs"),
            ("seed", "global seed (`pytorch_lightning.seed_everything`): model init, PRB sampling (data noise / order use the per-entry seeds of `configs/data.py`)"),
            ("device_index", "CUDA device index (single-GPU training)"),
        ]),
        ("Data", [
            ("data_version", "**required**; key of `DATA_VERSIONS` in `configs/data.py` (see [DATA.md](DATA.md))"),
            ("data_root", "dataset root; if null: `$ML_CHEST_DATA_ROOT`, else `./data`"),
            ("data_registry", "JSON file with extra data versions (same structure as `DATA_VERSIONS`, see [DATA.md](DATA.md)); if null: `$ML_CHEST_DATA_REGISTRY`, else built-in versions only"),
            ("num_workers", "DataLoader worker processes (validation uses at most 8)"),
            ("model_input_freq_len", "DMRS sub-carriers of the full band (273 PRB x 6 = 1638); inputs are centre-cropped / zero-padded to it"),
            ("normalize_input", "scale each sample's input to unit average power (over the allocated band); the target uses the same factor"),
        ]),
        ("Optimisation loop", [
            ("batch_size", "samples (rows) per micro-batch; multi-source data versions split it evenly across sources"),
            ("accumulate_grad_batches", "micro-batches per optimizer step (use 4 with `strat4*`: one batch per bucket)"),
            ("epochs", "maximum epochs; also sets the length of the LR schedule"),
            ("patience_epochs", "early stopping patience (epochs) on `val_nmse_db_persample`"),
            ("early_stop_min_delta", "minimum improvement (dB) that resets the patience"),
            ("clip_grad", "gradient-norm clipping value"),
            ("log_interval", "Lightning logging interval (steps); the CSV train log records every step"),
            ("reload_dataloaders_every_n_epochs", "rebuild the loaders every n epochs; 0 = never"),
            ("use_ema", "keep an exponential moving average of the weights; validation and `state_dict_ema` use it"),
            ("ema_decay", "EMA decay (warm-up `1 - (1 + step)^(-2/3)` capped at this value). The EMA is updated after every micro-batch, not once per optimizer step, so with `accumulate_grad_batches` = k the effective decay per optimizer step is about `ema_decay^k` (0.996 for 0.999 and k = 4). This is deliberate for the bucket-sampling recipes (`strat4*`) and is kept so that they stay reproducible"),
        ]),
        ("Loss", [
            ("loss_name", "`lognmse`: `loss_log_weight * mean_i log(NMSE_i + loss_nmse_add) + loss_omega * MSE` (NMSE per sample); `mse`: plain MSE"),
            ("loss_eps", "`lognmse`: floor of the per-sample target energy"),
            ("loss_omega", "`lognmse`: weight of the plain MSE term"),
            ("loss_nmse_add", "`lognmse`: constant added inside the log (limits the weight of very small, high-SNR NMSE)"),
            ("loss_log_weight", "`lognmse`: weight of the log-NMSE term"),
        ]),
        ("Warm start", [
            ("fresh_param_lr_mult", "`muon` only: LR multiplier for parameters NOT loaded from `model.pretrain_path` (1 = one LR for all)"),
            ("fresh_param_warmup_epochs", "warm-up epochs of those fresh parameters (0 = `sched.warmup_epochs`)"),
        ]),
        ("Variable-PRB sampling (see table below)", [
            ("random_freq_crop_min_prb", "smallest allocation width (PRB); null together with `max_prb` = train on the full band"),
            ("random_freq_crop_max_prb", "largest allocation width (PRB)"),
            ("random_freq_crop_align", "DMRS sub-carriers per PRB (6)"),
            ("random_freq_crop_dist", "width distribution for the full-band grid and `batchmax`: `uniform` or `log_uniform`"),
            ("random_freq_crop_full_prob", "probability of a full-band sample (full-band grid) or of the largest frame (`deployh_re`)"),
            ("random_freq_crop_pad_mode", "padding of the input outside the band: `replicate` (default), `reflect` (batch padding only), `edge_pair` (repeat the edge PAIR of DMRS sub-carriers, so the +1/-1 pattern of a CDM layer continues) or `type_aware` (`edge_pair` for CDM samples, `replicate` for SIMO / FDM; the per-sample flag comes from the entry mode, the network never sees it). The edge-pair modes need an even `random_freq_crop_align` (band start on an even DMRS row). `edge_pair_cdm` is the old name of `type_aware` and is accepted ([TRAINING.md](TRAINING.md#refinement-with-type-aware-padding))"),
            ("random_freq_crop_batch_pad", "pad each batch to a per-batch grid instead of the full band"),
            ("random_freq_crop_batch_pad_mode", "per-batch grid: `batchmax`, `deployh_re`, `strat4`, `strat4_exact`"),
            ("random_freq_crop_strat4_exact_k", "`strat4_exact`: fraction of the samples of each bucket (4 values) that use the bucket's maximum width"),
            ("random_freq_crop_strat4_cycle", "`strat4_exact`: bucket visiting order within a cycle of micro-batches, e.g. `[0, 3, 0, 1, 3, 0, 3, 2]` (bucket indices 0..3); null = `0, 1, 2, 3`. Use an `accumulate_grad_batches` that divides its length"),
            ("random_freq_crop_strat4_b0_dist", "`strat4_exact`: width law of bucket 0 (PRB 1..32) for the samples that do not use the maximum width: `uniform` or `log_uniform`"),
            ("edge_ramp_tau", "width (sub-carriers) of the edge ramp of the reliability mask"),
            ("val_masked_crop", "validate on variable-PRB crops of the validation samples (same sampler, fixed seed per batch) instead of the full band"),
        ]),
    ],
    "model": [
        ("Input", [
            ("num_signals", "Rx antennas R; the network input has 2R channels (R real, then R imaginary)"),
            ("embed_in_channels", "channels per antenna (2 = real, imaginary)"),
            ("embed_freq_factor", "frequency down-sampling of the embedding; must be 2 (even/odd sub-carrier split)"),
            ("single_symbol", "the network processes one DMRS symbol; validation runs every symbol separately"),
        ]),
        ("U-Net", [
            ("enc_channel_pattern", "channels per level (shallow -> deep)"),
            ("dec_channel_pattern", "decoder channels per level (shallow -> deep); must equal `enc_channel_pattern`"),
            ("stage_downsample_factors", "frequency down-sampling of each encoder level (shallow -> deep); inputs are padded to a multiple of max(32, 2 x their product) sub-carriers"),
            ("enc_block_type_pattern", "encoder block per level (shallow -> deep): `swin` or `conv_geglu`"),
            ("dec_block_type_pattern", "decoder block per stage (deep -> shallow): `swin` or `conv_geglu`"),
            ("conv_geglu_kernel", "frequency taps of the block-dense conv in conv-GeGLU stages (+ parallel 9- and 1-tap branches)"),
            ("bottleneck_conv_geglu_kernel", "frequency taps of the conv-GeGLU bottleneck"),
            ("dec_feat_skip_mode", "decoder skip fusion per level (shallow -> deep); one of the keys of `SKIP_FUSIONS` in `models/blocks.py`"),
        ]),
        ("Swin stages", [
            ("enc_num_heads_pattern", "attention heads per encoder level (shallow -> deep)"),
            ("dec_num_heads_pattern", "attention heads per decoder level (shallow -> deep)"),
            ("enc_head_dim_pattern", "head size per encoder level (shallow -> deep)"),
            ("dec_head_dim_pattern", "head size per decoder stage (deep -> shallow)"),
            ("enc_window_h_pattern", "attention window (tokens along frequency) per encoder level (shallow -> deep)"),
            ("dec_window_h_pattern", "attention window per decoder stage (deep -> shallow); decoder windows are shifted by half a window"),
            ("enc_ffn_pattern", "feed-forward per encoder level (shallow -> deep): `mlp` or `geglu`"),
            ("dec_ffn_pattern", "feed-forward per decoder stage (deep -> shallow): `mlp` or `geglu`"),
            ("mlp_expansion", "feed-forward hidden width / channels"),
            ("pad_mode", "padding of partial attention windows (`replicate`, `reflect`, `constant`)"),
            ("use_allocation_attention_mask", "attention ignores keys outside the allocated band (from `allocation_mask` / `reliability_mask`)"),
        ]),
        ("Initialisation", [
            ("legacy_rng_compat", "reproduce the random-number draws of the original implementation (bit-identical random init); no effect on parameters or forward"),
            ("pretrain_path", "checkpoint to warm-start from (Lightning `.ckpt` or state_dict); null = random init"),
            ("pretrain_use_ema", "use the checkpoint's EMA weights (`state_dict_ema`)"),
            ("pretrain_reinit", "comma-separated parameter-name substrings that are NOT loaded (kept at init, trained as fresh parameters)"),
        ]),
    ],
    "opt": [
        ("Optimizer", [
            ("opt", "`muon`: Muon for the matrices (2-D) and convolution filters (4-D) of encoder/decoder/bottleneck, AdamW (lr x 0.45, eps 1e-10) for the rest, including the 3-D relative-position bias tables of the attention; `adamw`: AdamW for all (no decay on biases/norms/embedding)"),
            ("weight_decay", "decoupled weight decay"),
            ("betas", "AdamW betas"),
            ("opt_eps", "AdamW epsilon (`adamw` only)"),
        ]),
    ],
    "sched": [
        ("Learning rate", [
            ("sched", "`cosine`: linear warm-up, then cosine decay to `min_lr`, stepped per optimizer step"),
            ("lr", "peak learning rate (Muon group / AdamW)"),
            ("min_lr", "final learning rate"),
            ("warmup_epochs", "linear warm-up length (epochs)"),
            ("warmup_lr", "learning rate at the start of the warm-up"),
        ]),
    ],
}
MEANINGS["quant"] = [
    ("Quantisation", [
        ("fp16_ops", "comma-separated quantised-operator names that stay in fp16 (the mixed split; default: the released split)"),
        ("boundary_modes", "formats of the FP8 stage boundaries: `<boundary>:<mode>` list, mode `pt` (per-tensor scale) or `qop` (consumer-native codes)"),
        ("p2_fold", "recorded in the bundle: the producer of the last boundary folds its epilogue into one fused multiply-add"),
    ]),
    ("Calibration", [
        ("calibration_batches", "validation batches used for the calibration (cropped like validation batches)"),
        ("calibration_seed", "seed of the random subsampling of the calibration"),
        ("calibration_pad_mode", "band-edge padding of the calibration crops (`replicate`, `type_aware`, ...); null = `train.random_freq_crop_pad_mode`. The `type_aware` recipe calibrates with `replicate` and trains / evaluates with `type_aware` ([QAT.md](QAT.md#pad-mode))"),
        ("clamp_fit_steps", "Adam steps of the per-site fit of the hard clamp bounds"),
    ]),
    ("Fine-tuning and output", [
        ("learn_bounds", "train the calibrated clamp bounds in their own parameter group without weight decay"),
        ("bounds_lr_mult", "learning-rate multiplier of the clamp-bound group"),
        ("bundle_dir", "output directory of the deploy bundle; if null: `<output_dir>/<log_name>/bundle`"),
        ("export", "after the fine-tuning also write the runtime weight set to `<output_dir>/<log_name>/weights`"),
        ("limit_smooth_bounds", "pull the smooth clamp bounds of the two last decoder skip normalisations that exceed the consumer's +-64 guard inside it (untrained bounds start at +-64; function kept, see TRAINING.md)"),
        ("hc_hi_clip", "upper clip of the calibrated `hc_hi` bound in that export (the runtime's GELU domain, see EXPORT.md); none = no clip"),
    ]),
]
CLASSES = {"train": TrainConfig, "model": ModelConfig, "opt": OptimizerConfig, "sched": SchedulerConfig,
           "quant": QuantConfig}


def _type_name(t: Any) -> str:
    """Readable type name of a dataclass field."""
    s = str(t).replace("typing.", "")
    s = re.sub(r"<class '(\w+)'>", r"\1", s)
    return s.replace("NoneType", "None")


def _default(f: dataclasses.Field) -> str:
    """Default value of a dataclass field as JSON text."""
    if f.default is not dataclasses.MISSING:
        v = f.default
    else:
        v = f.default_factory()
    return "null" if v is None else repr(v).replace("'", '"').replace("True", "true").replace("False", "false")


def table(section: str) -> Tuple[str, int]:
    """Markdown table of one config section."""
    cls = CLASSES[section]
    hints = typing.get_type_hints(cls)
    flds = {f.name: f for f in dataclasses.fields(cls)}
    documented = [name for _, items in MEANINGS[section] for name, _ in items]
    missing = [n for n in flds if n not in documented]
    stale = [n for n in documented if n not in flds]
    dupes = sorted({n for n in documented if documented.count(n) > 1})
    if missing or stale or dupes:
        sys.exit(f"[{section}] undocumented: {missing}  stale: {stale}  duplicated: {dupes}")
    lines = []
    for title, items in MEANINGS[section]:
        lines += [f"**{title}**", "", "| field | type | default | meaning |", "|---|---|---|---|"]
        for name, meaning in items:
            lines.append(f"| `{name}` | `{_type_name(hints[name])}` | `{_default(flds[name])}` | {meaning} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n", len(flds)


def example_json() -> str:
    """Annotated example config (from example_quickstart.json)."""
    import json
    cfg = json.load(open(os.path.join(ROOT, "configs", "examples", "example_quickstart.json")))
    lines = ["{"]
    for i, (sec, vals) in enumerate(cfg.items()):
        lines.append(f'  "{sec}": {{')
        items = list(vals.items())
        for j, (k, v) in enumerate(items):
            lines.append(f'    "{k}": {json.dumps(v)}' + ("," if j < len(items) - 1 else ""))
        lines.append("  }" + ("," if i < len(cfg) - 1 else ""))
    lines.append("}")
    return "```json\n" + "\n".join(lines) + "\n```\n"


def main() -> None:
    """Write or check docs/CONFIG.md."""
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        return
    text = open(DOC).read()
    new = re.sub(r"(<!-- BEGIN example -->\n).*?(<!-- END example -->)",
                 lambda m: m.group(1) + example_json() + m.group(2), text, flags=re.S)
    for section in CLASSES:
        body, n = table(section)
        pat = re.compile(rf"(<!-- BEGIN {section} -->\n).*?(<!-- END {section} -->)", re.S)
        if not pat.search(new):
            sys.exit(f"markers for section {section!r} not found in {DOC}")
        new = pat.sub(lambda m: m.group(1) + body + m.group(2), new)
        print(f"{section}: {n}/{n} fields documented")
    if "--check" in sys.argv:
        if new != text:
            sys.exit("docs/CONFIG.md is out of date: run python tools/gen_config_doc.py")
        print("docs/CONFIG.md is up to date")
    else:
        open(DOC, "w").write(new)


if __name__ == "__main__":
    main()
