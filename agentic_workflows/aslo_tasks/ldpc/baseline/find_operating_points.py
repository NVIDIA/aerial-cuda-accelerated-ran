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

"""Generate eval/configs/sweep.json by calibrating LDPC operating points.

Deterministic calibration tool: it reads a sweep SPEC (globals + a config list
with NO snr_grid) and, for each config and each target BLER (default
0.5, 0.1, 0.01, 0.001, 0.0001), locates the SNR whose pristine baseline BLER
hits that target by bracketing then regula-falsi interpolation in
(SNR, log10 BLER) space -- the LDPC waterfall is ~log-linear over the cliff, so
this converges in a handful of measurements instead of an even SNR scan.

The search bracket is seeded from a single uniform SNR (`--snr-hint`, default
3.0 dB; a per-config `snr_hint` in the spec overrides it) and auto-extends to
the actual cliff, so no per-config SNR grid needs to be maintained by hand --
this is what makes the spec the canonical source and sweep.json a generated
artifact.

It writes TWO files:
  * sweep.json (`--out-sweep`): harness-ready, with a provenance `_comment`, all
    spec globals passed through verbatim, and per config `snr_grid` (the gated
    cliff points with BLER >= gate_bler_threshold) plus `_calibrated_snr_by_bler`
    (every target, for reference). Targets below the gate are recorded only.
  * operating_points.json (`--out`): the raw per-target debug artifact
    (snr, measured bler, blocks, errors, converged).

The per-measurement error target, block cap and `-w` come from the spec's
`quality_min_block_errors`, `quality_max_block_cnt` and `quality_w` (a
per-config `quality_w` overrides the global) -- the same values the harness
gates with -- so the spec is their single source. The CLI flags override them
for experiments only.

It refuses to write sweep.json and exits non-zero if any GATED target (one
destined for snr_grid) fails to converge, or if any gated point's MEASURED BLER
is too low for the gate's block cap to collect its error target
(measured_bler * quality_max_block_cnt < quality_min_block_errors). That keeps
every gated baseline point error-limited, so the harness's purely relative
BLER tolerance is statistically sound at every swept SNR.

This is NOT an MCP tool and uses no LLM. It runs the cuphy_ex_ldpc benchmark
directly, so it must execute inside the task container (where the prebuilt
binary lives). Use find_operating_points.sh to launch it in that container, then
copy/freeze the generated sweep.json into eval/configs/ and re-freeze the
baseline (worker.py baseline --freeze).

Stdlib only (subprocess, re, json, math, argparse) so it runs in the image
without extra deps.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import subprocess
import sys

SOURCE_ROOT = "/opt/nvidia/cuBB"
RUN_TIMEOUT = 1800

RE_BLER = re.compile(r"block error rate \(BLER\) = \((\d+) / (\d+)\) = ([-\d.eE+]+)")
RE_BER = re.compile(r"bit error rate \(BER\) = \((\d+) / (\d+)\) = ([-\d.eE+]+)")

_EPS = 1e-9  # BLER floor for log-space math when a point sees zero errors


def _discover_benchmark() -> str:
    for entry in sorted(os.listdir(SOURCE_ROOT)):
        if entry.startswith("build.perf.") and os.path.isdir(os.path.join(SOURCE_ROOT, entry)):
            exe = os.path.join(SOURCE_ROOT, entry,
                               "cuPHY/examples/error_correction/cuphy_ex_ldpc")
            if os.path.isfile(exe):
                return exe
    raise RuntimeError(f"cuphy_ex_ldpc not found under {SOURCE_ROOT}/build.perf.*")


def _base_args(exe: str, cfg: dict, snr: float) -> list[str]:
    # Kernel selection is config-driven and mirrors the eval harness
    # (mcp_server._base_args): when `algo` is set it forces `-a` (dispatcher
    # bypassed); otherwise library auto-select + throughput hint (`-t`).
    # `modulation` adds `-M` (default QPSK); a config that sets `tb` is
    # rejected, as in the harness (this tree's benchmark has only the
    # transport-block interface). Calibrating on the same kernel/modulation
    # that the harness scores keeps the generated snr_grid consistent with eval.
    args = [exe, "-g", str(cfg["bg"]), "-Z", str(cfg["Z"]), "-p", str(cfg["mb"]),
            "-n", str(cfg.get("num_iter", 10)), "-S", f"{snr:g}"]
    algo = cfg.get("algo")
    if algo is not None:
        args += ["-a", str(algo)]
    else:
        args.append("-t")
    if cfg.get("tb"):
        raise RuntimeError(
            f"config {cfg.get('id', '?')} sets 'tb', but cuphy_ex_ldpc in this "
            f"tree has only the transport-block interface ('-b' is deprecated). "
            f"Remove 'tb' from the spec.")
    if cfg.get("fp16", True):
        # -f,--fptype takes a value; a bare -f would swallow the next
        # token and fail CLI11's CheckedTransformer.
        args += ["-f", "fp16"]
    if cfg.get("puncture", True):
        args.append("-P")
    mod = cfg.get("modulation")
    if mod:
        args += ["-M", str(mod)]
    if cfg.get("bicm"):
        raise RuntimeError(
            f"config {cfg.get('id', '?')} sets 'bicm', but cuphy_ex_ldpc in this "
            f"tree has no --bicm option. Remove it from the spec.")
    return args


class Measurement:
    """One BLER measurement at a fixed SNR."""

    def __init__(self, snr: float, bler: float, ber: float | None,
                 errors: int, blocks: int) -> None:
        self.snr = snr
        self.bler = bler
        self.ber = ber
        self.errors = errors
        self.blocks = blocks

    @property
    def log_bler(self) -> float:
        return math.log10(max(self.bler, _EPS))


def measure(exe: str, cfg: dict, snr: float, w: int, min_err: int,
            max_blocks: int) -> Measurement:
    """Run cuphy_ex_ldpc once at `snr`; return a Measurement (or raise)."""
    subprocess.run("sudo rm -f /tmp/ldpc_decoder.log* 2>/dev/null", shell=True, check=False)
    args = _base_args(exe, cfg, snr) + [
        "-w", str(w), "-r", "1", "-e", str(min_err), "-c", str(max_blocks),
    ]
    try:
        res = subprocess.run(args, cwd=SOURCE_ROOT, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, timeout=RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"benchmark timed out at SNR {snr} for {cfg['id']}")
    if res.returncode != 0:
        raise RuntimeError(f"benchmark rc={res.returncode} at SNR {snr} for {cfg['id']}:\n"
                           f"{res.stdout[-1500:]}")
    mb = RE_BLER.search(res.stdout)
    bb = RE_BER.search(res.stdout)
    if not mb:
        raise RuntimeError(f"could not parse BLER at SNR {snr} for {cfg['id']}:\n"
                           f"{res.stdout[-1500:]}")
    errors, blocks, bler = int(mb.group(1)), int(mb.group(2)), float(mb.group(3))
    ber = float(bb.group(3)) if bb else None
    return Measurement(snr, bler, ber, errors, blocks)


def budget_for_target(target, min_err, hard_cap):
    """Codeword cap sized to collect ~min_err errors at the target BLER."""
    want = int(min_err / max(target, _EPS) * 3)
    return max(1000, min(hard_cap, want))


def find_snr_for_target(exe, cfg, target, args, w, cache, seed_snr=None):
    """Locate the SNR achieving `target` BLER via bracket + bisection.

    Bisection (not regula-falsi) because it only needs the *sign* of
    (bler - target), which is reliable everywhere -- including high-SNR probes
    that see 0 errors (BLER floored in log space), which poison a secant slope.
    It also has a bounded step count: ceil(log2(bracket_width / snr_resolution)).

    `seed_snr` warm-starts the bracket near a known nearby cliff (e.g. the
    previous, higher-BLER target's solved SNR); falls back to the per-config
    `snr_hint` then the global `--snr-hint`. `w` is the config's resolved `-w`.
    `cache` memoizes Measurements by rounded SNR so repeated configs/targets
    reuse the same benchmark runs.
    """
    log_t = math.log10(target)
    max_blocks = budget_for_target(target, args.min_errors, args.max_blocks_cap)

    def m(snr):
        key = round(snr, 3)
        if key not in cache:
            cache[key] = measure(exe, cfg, key, w, args.min_errors, max_blocks)
            mm = cache[key]
            print(f"    [{cfg['id']} t={target:g}] SNR {key:>7.3f} -> "
                  f"BLER {mm.bler:.3e} ({mm.errors} err / {mm.blocks} blk)",
                  flush=True)
        return cache[key]

    seed = float(seed_snr if seed_snr is not None
                 else cfg.get("snr_hint", args.snr_hint))
    hw = args.snr_hint_halfwidth
    lo, hi = seed - hw, seed + hw
    m_lo, m_hi = m(lo), m(hi)

    # Extend the bracket until bler(lo) >= target >= bler(hi). lo = low SNR /
    # high BLER, hi = high SNR / low BLER (BLER decreases with SNR). As we step,
    # pull the opposite endpoint in to the last-crossed probe, so the seed->cliff
    # span the seed was far from isn't re-scanned by the bisection below.
    steps = 0
    while m_lo.bler < target and steps < args.bracket_max_steps:
        hi, m_hi = lo, m_lo          # seed above the cliff: lo is a valid upper bound
        lo -= args.bracket_step
        m_lo = m(lo)
        steps += 1
    steps = 0
    while m_hi.bler > target and steps < args.bracket_max_steps:
        lo, m_lo = hi, m_hi          # seed below the cliff: hi is a valid lower bound
        hi += args.bracket_step
        m_hi = m(hi)
        steps += 1

    # Bisection: halve the bracket, keeping the side that still straddles the
    # target by sign. Robust regardless of how far the seed was from the cliff.
    best = min((m_lo, m_hi), key=lambda mm: abs(mm.log_bler - log_t))
    for _ in range(args.max_iters):
        if (hi - lo) <= args.snr_resolution:
            break
        mid = 0.5 * (lo + hi)
        m_mid = m(mid)
        if abs(m_mid.log_bler - log_t) < abs(best.log_bler - log_t):
            best = m_mid
        if abs(m_mid.log_bler - log_t) <= args.conv_tol_dex:
            best = m_mid
            break
        if m_mid.bler > target:
            lo, m_lo = mid, m_mid
        else:
            hi, m_hi = mid, m_mid

    converged = abs(best.log_bler - log_t) <= args.conv_tol_dex
    return best, converged


def parse_args():
    p = argparse.ArgumentParser(description="Calibrate LDPC operating-point SNRs and generate sweep.json.")
    p.add_argument("--spec", default="/work/spec/sweep_spec.json",
                   help="sweep_spec.json providing globals + configs (bg, Z, mb, "
                        "...). NO snr_grid required; brackets seed from --snr-hint.")
    p.add_argument("--spec-name", dest="spec_name", default="",
                   help="Source spec filename to record in generated provenance. "
                        "The wrapper always mounts the host spec to a fixed in-container "
                        "path, so this carries the real basename (e.g. "
                        "sweep_spec.json); falls back to basename(--spec) if unset.")
    p.add_argument("--out", default="/work/out/operating_points.json",
                   help="Output path for the raw operating-points debug JSON.")
    p.add_argument("--out-sweep", dest="out_sweep", default="/work/out/sweep.json",
                   help="Output path for the generated, harness-ready sweep.json.")
    p.add_argument("--targets", default="",
                   help="Comma-separated target BLER levels (overrides spec 'targets').")
    p.add_argument("--gate-bler", dest="gate_bler", type=float, default=None,
                   help="Targets with BLER >= this go into snr_grid (gated); the "
                        "rest are recorded only. Overrides spec 'gate_bler_threshold' "
                        "(default 0.01).")
    p.add_argument("--snr-hint", dest="snr_hint", type=float, default=3.0,
                   help="Uniform SNR (dB) used to seed the search bracket for every "
                        "config without its own 'snr_hint'. The bracket auto-extends "
                        "to the actual cliff.")
    p.add_argument("--snr-hint-halfwidth", dest="snr_hint_halfwidth", type=float, default=0.75,
                   help="Initial bracket half-width (dB) around the seed SNR.")
    p.add_argument("--quality-w", dest="quality_w", type=int, default=None,
                   help="Codewords per launch (-w). Default: the config's "
                        "quality_w, else the spec's quality_w.")
    p.add_argument("--min-errors", dest="min_errors", type=int, default=None,
                   help="Target block-error count per measurement (-e). Default: "
                        "the spec's quality_min_block_errors, so calibration "
                        "SNRs are as well-resolved as the quality gate.")
    p.add_argument("--max-blocks-cap", dest="max_blocks_cap", type=int, default=None,
                   help="Hard cap on codewords per measurement (-c). Default: the "
                        "spec's quality_max_block_cnt, so deep-floor targets "
                        "(e.g. 1e-4) can actually reach their error budget.")
    p.add_argument("--snr-resolution", dest="snr_resolution", type=float, default=0.02,
                   help="Stop refining once the bracket is narrower than this (dB).")
    p.add_argument("--conv-tol-dex", dest="conv_tol_dex", type=float, default=0.10,
                   help="Converged when |log10(BLER/target)| <= this (0.10 ~= 1.26x).")
    p.add_argument("--max-iters", dest="max_iters", type=int, default=12,
                   help="Max interpolation steps per (config, target).")
    p.add_argument("--bracket-step", dest="bracket_step", type=float, default=0.5,
                   help="dB step when extending the initial bracket.")
    p.add_argument("--bracket-max-steps", dest="bracket_max_steps", type=int, default=16,
                   help="Max bracket-extension steps per side (raised so a uniform "
                        "seed reaches both the high- and low-rate cliffs).")
    p.add_argument("--config-id", dest="config_id", default="",
                   help="Restrict to a single spec config id (default: all).")
    return p.parse_args()


def _code_rate(bg, mb):
    """5G NR LDPC code rate with 2 punctured systematic columns."""
    kb = 22 if int(bg) == 1 else 10
    return kb / (kb + int(mb) - 2)


_SPEC_ONLY_KEYS = {"_comment", "targets", "gate_bler_threshold", "configs"}


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    args = parse_args()

    with open(args.spec) as f:
        spec = json.load(f)

    spec_name = args.spec_name or os.path.basename(args.spec)

    # Targets and gate threshold: CLI overrides spec, spec overrides built-in.
    if args.targets.strip():
        targets = [float(t) for t in args.targets.split(",") if t.strip()]
    else:
        targets = [float(t) for t in spec.get("targets", [0.5, 0.1, 0.01, 0.001, 0.0001])]
    gate = args.gate_bler if args.gate_bler is not None else float(spec.get("gate_bler_threshold", 0.01))

    # Error target, block cap and -w: the spec is the single source (the harness
    # reads the same keys from the generated sweep.json); CLI flags override.
    def _spec_quality(key, override):
        if override is not None:
            return override
        if key not in spec:
            print(f"ERROR: {args.spec} is missing '{key}'", file=sys.stderr)
            sys.exit(1)
        return int(spec[key])
    args.min_errors = _spec_quality("quality_min_block_errors", args.min_errors)
    args.max_blocks_cap = _spec_quality("quality_max_block_cnt", args.max_blocks_cap)
    # Gate cap/target as the harness will run them (CLI overrides do not apply).
    gate_min_errors = int(spec["quality_min_block_errors"])
    gate_max_blocks = int(spec["quality_max_block_cnt"])

    all_configs = spec["configs"]
    configs = all_configs
    if args.config_id:
        configs = [c for c in all_configs if c["id"] == args.config_id]
        if not configs:
            print(f"ERROR: config '{args.config_id}' not in {args.spec}", file=sys.stderr)
            sys.exit(1)

    exe = _discover_benchmark()
    print(f"Benchmark: {exe}")
    # Report the kernel and seed actually in effect. Both are per-config (forced
    # -a when 'algo' is set, per-config snr_hint over the global default), so
    # printing the globals alone misreports what the run did.
    kernels = sorted({f"algo {c['algo']}" if c.get("algo") is not None
                      else "auto-select" for c in configs})
    seeds = sorted({float(c.get("snr_hint", args.snr_hint)) for c in configs})
    seed_str = ",".join(f"{s:g}" for s in seeds)
    print(f"{'/'.join(kernels)}  targets={targets}  gate_bler={gate:g}  "
          f"seed_snr={seed_str}+-{args.snr_hint_halfwidth:g}dB  "
          f"min_errors={args.min_errors}  max_blocks_cap={args.max_blocks_cap}\n")

    # Raw debug artifact mirroring the old output.
    debug = {"spec": spec_name, "targets": targets, "gate_bler_threshold": gate,
             "min_errors": args.min_errors, "max_blocks_cap": args.max_blocks_cap,
             "configs": {}}
    # Generated sweep configs (preserving spec order).
    sweep_configs = []
    # Gated (snr_grid-bound) targets that failed to converge -> hard error.
    gated_failures = []
    # Gated points whose measured BLER cannot collect the gate's error target
    # within its block cap -> hard error.
    unresolved_failures = []

    for cfg in configs:
        cfg_id = cfg["id"]
        cache = {}
        pts = {}
        calibrated = {}  # bler-string -> snr
        rate = _code_rate(cfg["bg"], cfg["mb"])
        w = args.quality_w if args.quality_w is not None else \
            _spec_quality("quality_w", cfg.get("quality_w"))
        print(f"=== {cfg_id} (BG{cfg['bg']} Z{cfg['Z']} mb{cfg['mb']}, R~{rate:.2f}, w={w}) ===")
        print(f"{'target':>8s} {'SNR_dB':>8s} {'meas_BLER':>11s} {'errors':>8s} "
              f"{'blocks':>9s} {'gated':>6s} {'conv':>5s}")
        # Targets are processed in the given order (descending BLER = ascending
        # SNR); warm-start each from the previous solved SNR for a tight bracket.
        prev_snr = None
        for t in sorted(targets, reverse=True):
            best, converged = find_snr_for_target(exe, cfg, t, args, w, cache,
                                                  seed_snr=prev_snr)
            prev_snr = best.snr
            pts[f"{t:g}"] = {
                "snr_db": round(best.snr, 3),
                "measured_bler": best.bler,
                "ber": best.ber,
                "errors": best.errors,
                "blocks": best.blocks,
                "converged": bool(converged),
            }
            calibrated[f"{t:g}"] = round(best.snr, 3)
            is_gated = t >= gate - _EPS
            if is_gated and not converged:
                gated_failures.append((cfg_id, t, best.bler))
            if is_gated and best.bler * gate_max_blocks < gate_min_errors:
                unresolved_failures.append((cfg_id, t, best.bler))
            flag = "ok" if converged else "LOW"
            print(f"{t:>8g} {best.snr:>8.3f} {best.bler:>11.3e} {best.errors:>8d} "
                  f"{best.blocks:>9d} {('yes' if is_gated else 'no'):>6s} {flag:>5s}")

        debug["configs"][cfg_id] = {
            "bg": cfg["bg"], "Z": cfg["Z"], "mb": cfg["mb"], "quality_w": w,
            "operating_points": pts,
        }

        # snr_grid = ascending SNRs of the gated cliff points (BLER >= gate).
        snr_grid = sorted(snr for t, snr in
                          ((float(k), v) for k, v in calibrated.items())
                          if t >= gate - _EPS)
        rate_str = f"R~{rate:.2f}"
        if cfg.get("note"):
            rate_str += f" {cfg['note']}"
        out_cfg = {
            "id": cfg_id,
            "bg": cfg["bg"], "Z": cfg["Z"], "mb": cfg["mb"],
            "fp16": cfg.get("fp16", True),
            "puncture": cfg.get("puncture", True),
            "num_iter": cfg.get("num_iter", 10),
        }
        # Carry the kernel/modulation knobs so the generated sweep.json drives
        # the same benchmark flags the harness will score (mcp_server._base_args
        # reads these). Only emit when set, to keep auto-select/QPSK specs clean.
        for key in ("algo", "modulation"):
            if key in cfg:
                out_cfg[key] = cfg[key]
        out_cfg["_rate"] = rate_str
        out_cfg["_calibrated_snr_by_bler"] = calibrated
        out_cfg["snr_grid"] = snr_grid
        if "quality_w" in cfg:
            out_cfg["quality_w"] = cfg["quality_w"]
        sweep_configs.append(out_cfg)
        print()

    # Always write the raw debug artifact (useful even on failure).
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(debug, f, indent=2)
    print(f"Wrote {args.out}")

    # Fail loudly if any gated (snr_grid-bound) target did not converge.
    if gated_failures:
        print("\nERROR: gated target(s) failed to converge; refusing to write "
              "sweep.json:", file=sys.stderr)
        for cfg_id, t, bler in gated_failures:
            print(f"  - {cfg_id} @ target BLER {t:g} (best measured {bler:.3e})",
                  file=sys.stderr)
        print("Adjust --snr-hint / --bracket-max-steps / budgets and re-run.",
              file=sys.stderr)
        sys.exit(1)

    # Fail loudly if a gated point would not be error-limited at gate time: its
    # measured BLER cannot collect quality_min_block_errors within
    # quality_max_block_cnt, so the relative BLER gate there would rest on too
    # few errors.
    if unresolved_failures:
        print(f"\nERROR: gated point(s) cannot reach quality_min_block_errors "
              f"({gate_min_errors}) within quality_max_block_cnt "
              f"({gate_max_blocks}); refusing to write sweep.json:", file=sys.stderr)
        for cfg_id, t, bler in unresolved_failures:
            need = math.ceil(gate_min_errors / max(bler, _EPS))
            print(f"  - {cfg_id} @ target BLER {t:g}: measured {bler:.3e} x "
                  f"{gate_max_blocks} = {bler * gate_max_blocks:.0f} errors; "
                  f"needs quality_max_block_cnt >= {need}", file=sys.stderr)
        print("Raise quality_max_block_cnt (or gate_bler_threshold) in the spec "
              "and re-run.", file=sys.stderr)
        sys.exit(1)

    # A single-config run cannot produce a complete sweep.json; emit debug only.
    if args.config_id:
        print(f"\n--config-id {args.config_id} set: skipping sweep.json (partial). "
              f"Calibrated snr_grid for this config: "
              f"{sweep_configs[0]['snr_grid']}")
        return

    # Assemble the generated sweep.json: provenance + passthrough globals + configs.
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    provenance = (
        f"GENERATED by baseline/find_operating_points.py from "
        f"{spec_name} at {now} (per-config kernel: forced -a when 'algo' is "
        f"set, else library auto-select; kernel {'/'.join(kernels)}, "
        f"seed {seed_str}dB, "
        f"gate_bler {gate:g}). DO NOT hand-edit -- edit the spec and "
        f"regenerate. snr_grid = gated cliff points (BLER >= gate_bler); "
        f"deeper points are recorded in _calibrated_snr_by_bler for reference "
        f"only."
    )
    sweep_out = {"_comment": provenance}
    for k, v in spec.items():
        if k not in _SPEC_ONLY_KEYS:
            sweep_out[k] = v
    sweep_out["configs"] = sweep_configs

    os.makedirs(os.path.dirname(args.out_sweep) or ".", exist_ok=True)
    with open(args.out_sweep, "w") as f:
        json.dump(sweep_out, f, indent=2)
    print(f"Wrote {args.out_sweep} ({len(sweep_configs)} configs)")


if __name__ == "__main__":
    main()
