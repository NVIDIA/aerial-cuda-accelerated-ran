# weights/qat_bucket: v3.3.3 (bucket, CDM fix) model F10, mx2c FP8 QAT

The weights of the in-tree model (plan table `32;64;128;273`, native rows 192 / 384 / 768 / 1664, each plan routed up to its
physical ceiling), the plan grids model F10 was trained and evaluated on.

F10 is model T fine-tuned with type-aware band-edge padding: CDM samples repeat the edge pair of pilot rows (the FD-OCC +1/-1
pattern continues into the padding), FDM / SIMO samples replicate the edge row; the RMS normaliser runs over that padded window.
The weights therefore need the wrapper's type-aware padding (`ch_est::MlBasedPilotPadding`, CDM/FDM from each sample descriptor);
with plain edge replication CDM allocations lose accuracy.

Source: ai-ran (`gitlab-master:ddang/ai-ran`, branch `ddang/main`, commit `e04b368`)
`experiments/arch_mlchest_bucketF10_epcdm_mx2cqat_ep25/deploy`, the FP8 mx2c QAT of F10 (FP16 model `polJ_B1_epcdm_lr3e5_e10`,
branch `ddang/mlchest-3p3p3-cdmfix` commit `af8a192`; QAT = T's recipe: 25 epochs, lr 1e-4 -> 1e-6, the bucket sampler,
`--pad_mode type_aware`): `hc_params_qat.pt` (sha256 `3f89d572...`), `fp8_state_qat.pt` (`148fd207...`),
`abi8_scales_init.pt` (`ff816e61...`).

Export: the deploy exporter `research/cuda_export/mlchest/mlchest_export.py --model bucketF10
--abi8 S2:qop,PS0:qop,U0:pt,PS1:qop,PS2:qop --abi8_scales deploy/abi8_scales_init.pt --p2_fold 1 --P_file <clipped P file>
--state deploy/fp8_state_qat.pt --fp16_ops <mx2c FP16 ops> --capture <cap.pt> --out <dir>` (the bundle's `deploy_meta.json`
command; `AIRAN_PLAN=plan1`, `AIRAN_EXP_PATH` = the FP16 F10 experiments). `params.idx` (body) and `hc_numerics.json` are
identical to those of model T (same parameter layout, ABI and clamp recipe, and the same recorded file names); only `params.bin`
differs.

**One change to the bundle (as for model T):** the QAT-learned `embed_skip_feat.direct_norm._pw.hc_hi` is 4.367 in all channels,
above the chain's GELU polynomial domain (`|x| <= 4.25`, `k11_hc_pack` rejects the unmodified bundle). `hc_hi` was clipped to 4.25
before the export (`hc_params_qat_clip425.pt`). The clip does not change the result: the MXKN (bit-exact CUDA arithmetic) NMSE of the
`reproduce_mxkn.sh` subset (128 samples each of v2 SIMO, v5 CDM, v6 FDM, all band slices, plan 1, type-aware padding) is the same
with and without it at every PRB (4 .. 273, delta 0.000 dB).

`params.bin` sha256 `b85069f08eb2bc74a3fc1664bc1c78b9ddd7c62026b3820a2386727e6080c062`; the export is deterministic (the MXKN converter
`mlchest_mxkn.load_bundle(deploy, hc_hi_clip=4.25)` + `save_params` writes the byte-identical file; the same converter reproduces
model T's former `params.bin`, sha256 `56e43934...`, byte for byte).

Verification (plan 1, RTX PRO 4500 Blackwell):

- chain goldens (MXKN golden of the exported params, X0 -> Y bit-exact through the C ABI) at F 192 / 384 / 768 / 1664, X0 from
  mixed CDM / FDM / SIMO data with type-aware padding, uniform and ragged key masks, capacities 1 / 13 / 32 / 200, 82 and 48 SMs,
  embedded weights and `ML_CHEST_PARAMS`: all pass;
- end to end through the Aerial wrapper with type-aware padding (`MlBasedChestAdapter`: wrapper-in -> chain -> wrapper-out, stream
  and graph mode, slots mixing 2-layer CDM ports {0,1}, 2-layer FDM ports {0,2} and 1-layer groups across all four plans) on the
  `reproduce_mxkn.sh` subset: H bit-identical to MXKN `infer(..., pad_mode='type_aware', cdm=flag, align='prb')` at PRB 4, 10, 16,
  32, 33, 48, 49, 64, 65, 116, 117, 128, 129, 273, NMSE therefore equal to MXKN.
