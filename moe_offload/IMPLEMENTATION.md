# Count-based MoE expert offload for GH200 in vLLM (vllm3): implementation, rationale, comparison

Branch `feature/gh200-moe-expert-placement-python` of https://github.com/SuperHotDogCat/vllm, on vLLM `f07ca063`
(iteration 2; iteration 1 is `moe-offload-gh200-vllm3`). The round-by-round log (environment, decisions, every GH200
result) is [`MOE_OFFLOAD_PLAN.md`](../MOE_OFFLOAD_PLAN.md). Scripts are in [`moe_offload/`](.) and raw results in
[`gh200/results/`](gh200/results/). §9 compares this branch with the two earlier implementations in this workspace,
vllm1 (`moe-offload-gh200-1015`) and vllm2 (`moe-offload-gh200-uva`).

**Iteration 2 in short.** The options move into vllm4's `MoEPlacementOffloadConfig`. The allocator reuses
`vllm/utils` (DLPack from `extensible_tensor.py`, libnuma from `numa_utils.py`, `pin_tensor`). Following the review
of vllm-project/vllm#73994, `replace_parameter` re-offloads only results in new storage, and UVA sets its hook only
under UVA. Because that hook alone misses new Parameters, direct `.data =` rebinds and renamed tensors (Humming), a
per-module sweep after each quantization method re-places every expert-major kernel tensor and fails on any GPU copy
a kernel kept. It was verified with BF16, FP8, MXFP4 and GPTQ-Int4 on the Triton, Marlin and Humming MoE backends
(§7.1).

## 1. What it does

On a GH200, the GPU reads Grace LPDDR5X memory in place over NVLink-C2C through ATS, at about 360 GB/s against
about 2.8 TB/s for HBM. This branch keeps the most-routed experts of each MoE layer in HBM and serves the rest from
Grace memory, inside the same expert tensor:

- **Static placement, chosen at load time** from a routing-count file `{layer_id: {expert_id: count}}`. Nothing is
  copied, prefetched or migrated at runtime.
- **One tensor, mixed backing.** Each expert weight `(E, …)` stays one dense CUDA tensor with its original shape,
  strides and dtype. Each expert's slab is backed by HBM pages or Grace pages. MoE kernels, CUDA graphs and
  torch.compile are unchanged.
- **Freed HBM becomes KV cache.** HBM-node pages count in `cudaMemGetInfo`, from which vLLM sizes the KV cache.
- **Without the option nothing changes.** Every hook is a no-op unless `--cpu-offload-moe-counts` is given.

## 2. Usage

```bash
# 1. routing counts from vLLM's routed-experts capture (offload off, or count-free placement if the model is too big)
python moe_offload/collect_counts.py --model MODEL --prompts moe_offload/data/sharegpt_calib.jsonl --out counts.json
# 2. serve with the 27 GiB of least-routed experts in Grace memory
vllm serve MODEL --cpu-offload-gb 27 --cpu-offload-moe-counts counts.json [--cpu-offload-moe-policy per-layer]
```

| Option | Default | Meaning |
|---|---|---|
| `--cpu-offload-moe-counts PATH` | none | Turns the mode on. Layer ids are absolute decoder block indices and expert ids are global logical ids: the numbering `--enable-return-routed-experts` reports. Missing experts count as 0. |
| `--cpu-offload-gb X` | existing | In this mode: GiB of routed-expert weights, least-routed first, served from Grace memory, per GPU. Exactly one of this and `--cpu-offload-moe-gpu-experts`. |
| `--cpu-offload-moe-policy global\|per-layer` | `global` | `global` keeps the most-routed (layer, expert) pairs of the whole model in HBM; `per-layer` keeps the same number in every layer. |
| `--cpu-offload-moe-gpu-experts N` | none | Alternative budget: keep N (layer, expert) pairs (or N per layer with `per-layer`) in HBM instead of giving `--cpu-offload-gb`. |

The options fill `OffloadConfig.moe_placement` (`MoEPlacementOffloadConfig`, as in vllm4), and the `auto` backend
becomes `moe_placement` when counts are given. `OffloadConfig` rejects the counts together with another offload
backend or `--cpu-offload-params`, and requires exactly one budget. The offloader rejects EPLB and substituted
experts.

## 3. Why this direction

**Extend vLLM's existing UVA offload instead of adding a new feature.** `--cpu-offload-gb` already means "this many
GiB of weights are read by the GPU from CPU memory in place", which is exactly what this feature does. It only
chooses *which* bytes differently: the least-routed expert slabs instead of whole parameters, layer by layer. So:

- **Options.** The budget is the existing `--cpu-offload-gb`. Three `--cpu-offload-moe-*` options are added beside
  it, stored in their own `MoEPlacementOffloadConfig` like vllm4, so the UVA and prefetch configs keep their
  meaning. `OffloadConfig.offloads_weights` replaces the scattered `uva.cpu_offload_gb > 0 or prefetch…` checks.
- **Lifecycle.** The offloader interface already has most of the right hooks. `wrap_modules` runs on each decoder
  layer right after it is built and before the checkpoint is read. `post_init` runs after loading. One no-op hook is
  added, `process_weights_done(module)`, which the loader calls after each module's quantization method has
  processed its weights. `create_offloader` returns an `ExpertPlacementOffloader` (a `BaseOffloader`) for the
  `moe_placement` backend. No model, MoE-layer or quantization code is touched.
- **Baseline.** The honest comparison is the offload a user would otherwise run, whole-tensor UVA at the same
  `--cpu-offload-gb`. Every benchmark here includes it.

**NUMA `mbind`, not CUDA VMM (EGM) or managed memory.** Round 1 on gh1 found the driver in NUMA mode with HBM as
NUMA node 1, ATS on and 64 KiB pages. `mmap` plus `mbind` per expert range gives:

- per-page placement, so almost any expert size can be placed exactly;
- Grace reads at the full ATS bandwidth (vllm1 and vllm2 both measured CUDA VMM `HOST_NUMA` at about 90 GB/s, 4×
  slower);
- pure host APIs, called from Python through `ctypes`, so no `csrc/` change and no vLLM rebuild.

**DLPack, not `from_blob`.** `torch.from_dlpack` of a `kDLCUDA` capsule takes the device from the descriptor.
`from_blob` queries the pointer with `cudaPointerGetAttributes`, which rejects pageable memory. The DLPack deleter
is the single release path.

## 4. Implementation

| File | Lines | Role |
|---|---|---|
| `vllm/model_executor/offloader/moe_placement.py` (new) | 171 | Pure functions: load and validate counts, budget → number of GPU experts, `select_gpu_experts` (both policies, deterministic ties), `gpu_hit_rate`, page ranges with boundary rounding |
| `vllm/model_executor/offloader/numa_memory.py` (new) | 323 | Placed memory: NUMA node detection, `place_experts` (GPU or CPU source), release, residency report |
| `vllm/model_executor/offloader/expert_placement.py` (new) | 351 | `ExpertPlacementOffloader`: plan, per-layer placement, post-processing sweep, hidden-copy check, startup report |
| `vllm/config/offload.py`, `config/__init__.py`, `engine/arg_utils.py`, `offloader/base.py` | +125/−16 | `MoEPlacementOffloadConfig` (from vllm4), options, conflicts, construction, `process_weights_done` hook |
| `vllm/utils/extensible_tensor.py`, `vllm/utils/numa_utils.py` | +36/−5 | Optional release callback for `uint8_tensor_from_ptr`; libnuma loaded with `use_errno=True` |
| `vllm/model_executor/utils.py` | +11/−7 | `replace_parameter` calls a parameter's `_vllm_reoffload` hook when the result is in new storage |
| `vllm/model_executor/model_loader/utils.py` | +10/−15 | Calls `process_weights_done`; `device_loading_context` re-offloads with the recorded hook |
| `vllm/model_executor/offloader/uva.py` | +12/−8 | Whole-tensor UVA sets the same hook, under UVA only (fixes an upstream bug, §6) |
| `vllm/.../quantization/utils/mxfp4_utils.py` | +6 | triton_kernels 3.8 layout API (fixes an upstream bug, §6) |
| 7 model files, `model_loader/reload/direct.py` | +7/−30 | `OffloadConfig.offloads_weights` instead of per-backend checks (from vllm4) |
| tests (`offloader/test_moe_placement.py`, `offloader/test_numa_memory.py` (new), `test_utils.py`, `test_cpu_offload.py`, vllm4's `test_arg_utils.py`, `test_direct_reload.py` and AMD runtime mocks) | +303 | Unit tests |

No core file (engine, scheduler, model runner) and no `csrc/` file is changed.

### 4.1 Load-time flow

```
create_offloader ─► ExpertPlacementOffloader(offload_config.moe_placement)
make_layers ─► wrap_modules(layer) ─► every RoutedExperts submodule:
                 plan once (first MoE layer) ─► place_experts(param, on_gpu) per expert-major weight
checkpoint load ─► weight_loader writes into the placed memory
process_weights_after_loading, per module:
    quant_method ─► replace_parameter ─► new storage? ─► _vllm_reoffload(new) ─► place_experts(new, same on_gpu)
    process_weights_done(module) ─► sweep: place every unplaced expert-major kernel tensor; no GPU copy left alive
post_init ─► sweep again ─► residency() ─► report
```

1. **Plan, at the first MoE layer.** `RoutedExperts` is shared by every vLLM MoE model, so one hook covers all of
   them. Its placeable weights are the expert-major parameters (leading dim = local experts, dense) with a slab of at
   least one page; smaller scales and biases stay in HBM. `expert_bytes` is the sum of their slabs. The number of
   CPU experts is `ceil(cpu_offload_gb / expert_bytes)`, and `select_gpu_experts` picks the rest. Local slots map to
   global ids through `expert_map` (EP); fused shared-expert slots always stay on the GPU. Every later MoE layer
   must have the same experts and expert size.
2. **Allocate at construction.** Each placeable parameter is staged to a CPU tensor with the same strides (as UVA
   offloading does), its GPU block is freed and returned to the driver, and then `p.data = place_experts(cpu_src,
   on_gpu, nodes)`. The load-time HBM peak grows by at most one tensor. The checkpoint then loads straight into the
   placed memory.
3. **Repacks keep the placement, in two places.**
   - *Early, `replace_parameter`.* Each placed parameter carries a `_vllm_reoffload` hook. `replace_parameter` calls
     it only when the result is in new storage (vllm-project/vllm#73994). A view of the same storage, such as FP8
     Marlin's `.t()`, or a smaller result copied into the old storage, is left alone. The MXFP4 Hopper swizzle grows
     the tensor and is re-placed here with the same expert mask, before triton_kernels wraps it.
   - *Late, the sweep in `process_weights_done(module)`.* After each quantization method, every live kernel
     parameter of the layer (`kernel_parameters`, so new names count too) that holds at least a page per expert must
     be `E` dense slabs along dim 0, or load fails naming its dtype, shape and strides. If it is not placed with the
     layer's mask, it is staged to the CPU and placed. This covers Humming's new Parameters and renames
     (`set_kernel_parameter`), direct `.data =` rebinds and same-storage relayouts. Large buffers and non-parameter
     tensors on the layer and its quantization method, including triton_kernels storage, must already be placed.
   - *Hidden-copy check.* Every replaced GPU storage is tracked with a `StorageWeakRef`. If one is still alive after
     the sweep, a kernel kept a GPU copy, and load fails naming the layer, tensor and quantization method.
   - `device_loading_context` (CPU-offload loading) re-offloads a flagged parameter that came back as a new object
     through its recorded hook, not as a whole UVA tensor.
4. **Fail loudly at `post_init`** if the sweep finds an unplaced or hidden expert tensor, if the count file lists
   layers that are not MoE layers, or if any page is not where it was bound (§4.3).
5. **Report.** One startup line: GiB on GPU and CPU, weighted GPU hit rate of the counts, page size, unaligned
   boundaries, effective vs requested GPU bytes, and per-layer GPU experts and hit rate.

### 4.2 `place_experts` (numa_memory.py)

1. `page_ranges(on_gpu, slab)` merges consecutive experts with the same placement and snaps each GPU/CPU boundary to
   the 64 KiB page. A page shared by a GPU expert and a CPU expert goes to the GPU, so every hot expert is served
   entirely from HBM. The cost is at most one page of extra HBM per boundary, which is reported.
2. `mmap` an anonymous range, then `madvise(MADV_NOHUGEPAGE)`. THP is `always` on gh1, and a huge page faulted in
   before binding would keep its node.
3. `mbind(MPOL_BIND, MPOL_MF_STRICT)` each range to the HBM node or the Grace node.
4. `madvise(MADV_POPULATE_WRITE)`: every page is faulted in under its policy, and `ENOMEM` surfaces at load.
5. `cudaHostRegister`. On ATS it pins nothing, but Triton's launcher validates pointers with
   `cuPointerGetAttribute`, which rejects unregistered pageable memory.
6. **`mbind` again** (§5).
7. Wrap as a DLPack `kDLCUDA` capsule through `vllm/utils/extensible_tensor.uint8_tensor_from_ptr` (extended with a
   release callback) and view it with the parameter's dtype, shape and strides. Fill it from the source: a GPU copy,
   or a CPU copy through the host view when the source was staged.

`mbind` and `move_pages` come from `vllm/utils/numa_utils.get_libnuma()`, `mmap`/`madvise` from Python's `mmap`,
registration from `pin_tensor`/`unpin_tensor`, and the CPU node from `current_platform.get_device_numa_node`.

Release runs from the DLPack deleter: it synchronizes the device (queued kernels may still read the range), then
`cudaHostUnregister` and `munmap`. During CUDA graph capture it defers instead. `live_bytes()` counts mapped bytes so
tests can check teardown.

### 4.3 Residency check

`residency()` checks every live placed range two ways:
- `move_pages` in query mode on every page: misplaced or not-present pages;
- `/proc/self/numa_maps`: any VMA of a placed range whose policy is not `bind:` (`unbound_vmas`).

Load fails if any of the three counters is non-zero. The second check targets the failure that §5 describes.

## 5. The key finding: `cudaHostRegister` resets the NUMA policy

BF16 and FP8 were exact from the first end-to-end round. MXFP4 (gpt-oss-20b) was not: after serving, 538 to 744 HBM
pages of hot experts had moved to Grace memory. `pgmigrate` counters did not see it, and outputs were still
correct, so it would only have shown up as lost speed. Four probe rounds isolated it:

1. **Which access moves pages.** Idle memory, Triton pointer loads, copy-engine reads and cuBLAS never moved a page.
   Triton TMA loads of `uint8` data did (the triton_kernels MXFP4 Hopper path), and only near GPU/CPU boundaries.
2. **Why `mbind` didn't stop it.** `/proc/self/numa_maps` showed that after `cudaHostRegister` the range's policy was
   no longer `bind:1` / `bind:0` but `prefer (many):0`, and the VMAs were merged. Registration replaces the
   mempolicy with one that prefers the CPU node. The driver may then migrate GPU-node pages to node 0 when the GPU
   faults on them.
3. **Fix.** Registration variants: baseline register, register then re-bind, no register, and the read-only, mapped
   and portable flags. Only "register, then `mbind` again" keeps `bind` and moves 0 pages under the uint8 TMA load.
   Unregistered memory is rejected by Triton, and read-only registration is unsupported (error 801).

After the fix, every model had 0 misplaced, 0 not-present and 0 unbound VMAs after load and after serving. That
covers 64 KiB placement with thousands of unaligned boundaries (gpt-oss-120b: 6,996), over 2 load cycles.

## 6. Upstream bugs fixed on the way

- **triton_kernels 3.8 MXFP4 layouts** (`mxfp4_utils.py`). The 3.8 API returns layout instances and takes
  `mx_axis=-2`. vLLM's 3.8 branch used the old call and MXFP4 failed to load even with offload off.
- **Whole-tensor UVA silently undid itself for MXFP4** (`uva.py`). The MXFP4 swizzle replaces each expert weight
  with a new GPU tensor through `replace_parameter`. The UVA offloader never saw it, so it logged "4.82 GiB
  offloaded" while speed and HBM use matched no offload. It now sets the same `_vllm_reoffload` hook as placement,
  only when UVA is on (without UVA the hook would move a kernel's input to the CPU mid-processing, as the review of
  vllm-project/vllm#73994 found for Marlin).
  It is tested by `test_uva_offloader_keeps_repacked_weights_offloaded`, which fails on the old code: 512 B left in
  HBM with UVA, and the weight back on `cuda:0` without UVA.

## 7. Verification (gh1: 1 × GH200 480 GB, driver 620.70.10 in NUMA mode, 64 KiB pages)

§7.1 is the iteration 2 code on every format and MoE backend. The rest of §7 is iteration 1 (rounds 1–11), kept
for the larger models.

### 7.1 Iteration 2: formats × MoE backends (rounds 12–13)

Each run checks: placement equal to the oracle, residency after load and after serving, greedy text with logprobs
and wikitext perplexity off vs on, sha1 of every expert kernel tensor off vs on, and live bytes after teardown.
Every one of the 9 configs passed placement, residency (0 misplaced / not present / unbound VMAs) and teardown,
and **every expert kernel tensor was byte-identical with offload on and off**.

| Format, model | MoE backend | CPU GiB | Output off vs on | Placement / UVA decode bs1/bs8/bs64, prefill |
|---|---|---|---|---|
| BF16, Qwen3-30B-A3B-Thinking | Triton | 27 | exact: 8/8, ppl 6.560324 | 1.85/2.24/1.66×, 1.56× |
| FP8 block, Qwen3-30B-A3B-Thinking-FP8 | Triton | 13.5 | exact: 8/8, ppl 6.596175 | 1.45/1.91/1.64×, 1.58× |
| | Marlin | 13.5 | backend nondeterministic (*) | 1.46/1.93/1.90×, 1.60× |
| | Humming | 13.5 | ppl exact 6.578570; greedy varies off vs off2 too | 1.45/1.90/1.92×, 1.76× |
| MXFP4, gpt-oss-20b | triton_kernels | 4.7 | exact: 8/8, ppl 198.296822 | 1.21/1.38/1.26×, 1.24× |
| | Marlin | 4.7 | backend nondeterministic (*) | 1.25/1.42/1.27×, 1.41× |
| | Humming | 4.7 | ppl exact 195.724479; greedy varies off vs off2 too | 1.21/1.40/1.29×, 1.59× |
| GPTQ-Int4, Qwen3-30B-A3B-GPTQ-Int4 | Marlin | 7 | backend nondeterministic (*) | 1.23/1.63/1.59×, 1.33× |
| | Humming | 7 | ppl exact 8.396980; greedy varies off vs off2 too | 1.22/1.69/1.68×, 1.77× |

(*) Marlin MoE gives different results run to run with offload off: off vs off2 greedy 1/8 identical, ppl
|Δ| 0.0029 (FP8), 0.37 (MXFP4), 0.0001 (Int4). On vs off differs by 0.013, 0.92 and 0.0005. The weights are
byte-identical. Four off and four on runs per format (round 14) put FP8 and Int4 inside the spread (p 0.86,
0.29); MXFP4 gave p 0.029. A one-process probe (round 15) settled it: MXFP4 Marlin's perplexity varies by up to 1.9
between repeats in one process, and moving the same expert bytes between Grace and HBM inside that process, or
filling them by CPU staging instead of a GPU copy, leaves the distribution unchanged (p 0.34, 0.97, 0.26). No
placement effect on Marlin is detectable.

The tensors the sweep placed, per backend: FP8 Marlin and Humming int32 `(128, 128, 6144)`; MXFP4 Marlin int32
`(32, 192, 11776)` plus e8m0 scales `(32, 96, 5888)`; MXFP4 Humming int32 `(32, 184, 11776)`; triton_kernels Hopper
layout `(32, 5888, 1472)` with strides `(8667136, 1, 5888)`; GPTQ Marlin `w13_qweight (128, 128, 3072)`; GPTQ
Humming renamed to `w13_weight`. All are expert-major dense slabs. Small scales, zero points and biases stay in HBM.

**HBM peak during load** (round 14, `load_peak.py`: HBM-node use while building, loading and repacking, before
profiling and KV cache). Offload lowers the peak by about the offloaded GiB in every config, e.g. BF16 57.95 →
31.49 GiB and FP8 30.2 → 16.5 GiB. CPU staging keeps it within one expert tensor of the final size. Repack
transients shrink too: MXFP4 on triton_kernels +12.3 → +3.7 GiB, on Humming +9.4 → +0.8 GiB. Qwen3.5-122B-A10B-FP8
runs out of memory at 94.8 GiB without offload and peaks at 64.2 GiB with 54 GiB on Grace.

### 7.2 Iteration 1 (rounds 1–11)

**Unit tests.** `test_moe_placement.py` covers counts parsing and rejection, budget conversion, both policies with
ties, hit rate, and page ranges for 4 KiB and 64 KiB pages with sub-page slabs. The `replace_parameter` re-offload
tests cover equal, smaller and larger results. On gh1, `gh200/helper_test.py` checks the allocator: exact data,
residency under Triton reads, idempotent `place_experts`, the exact live-byte accounting of `replace_parameter`, and
leak loops. Placement equals the standalone oracle in every e2e run.

**End to end** (`e2e_check.py`; greedy text with logprobs, wikitext perplexity, residency after load and after
serving, oracle placement, live bytes after teardown):

| Model (format, MoE kernel) | CPU GiB | Reference | Result |
|---|---|---|---|
| Qwen3-30B-A3B-Thinking (BF16, Triton) | 27 | offload off | 8/8 greedy, max \|Δlogprob\| 0, ppl 6.554177 = off |
| Qwen3-30B-A3B-Thinking-FP8 (FP8 block, Triton) | 13.5 | offload off | 8/8, Δ 0, ppl 6.596175 = off |
| gpt-oss-20b (MXFP4, triton_kernels) | 4.7, 3 load cycles | offload off | 8/8, Δ 0, ppl 198.296822 = off |
| gpt-oss-120b (MXFP4, triton_kernels) | 28.4, 2 load cycles | offload off | 8/8, Δ 0, ppl 194.981695 = off; UVA also exact |
| Qwen3.5-122B-A10B-FP8 (hybrid GDN, does not fit in HBM) | 54 | whole-tensor UVA | 8/8, Δ 0, ppl 4.383924 = UVA |

Every row had residency `[0, 0, 0]`, placement equal to the oracle, and 0 live bytes after teardown. A
compute-sanitizer run found no access errors. Negative tests (shifted layer ids, bad expert id, no budget) fail at
load with their messages.

**Held-out hit rate.** Placement from calibration counts, scored on held-out ShareGPT counts, is within 0.006 of the
held-out oracle everywhere. For example, at 50 % of experts on GPU: BF16 0.851, gpt-oss-120b 0.868, 122B 0.804.

**Benchmarks** (`bench.py`: decode tok/s at batch 1/8/64 with 256 tokens and EOS ignored, median of 3; prefill of
32 × 2048-token prompts with the prefix cache reset; same CPU bytes for placement and UVA):

| Model | CPU GiB | No offload bs1/bs8/bs64 | Placement bs1/bs8/bs64 | Count-free | Whole-tensor UVA | Placement / UVA |
|---|---|---|---|---|---|---|
| BF16 30B | 27 | 249/927/4102 | 223/512/1603 | 119/254/1019 | 116/247/975 | 1.92×/2.08×/1.64× |
| FP8 30B | 13.5 | 267/1209/6080 | 242/859/2828 | 169/460/1807 | 165/443/1724 | 1.47×/1.94×/1.64× |
| gpt-oss-20b | 4.7 | 298/1446/7181 | 253/864/3801 | 224/681/3090 | 208/628/3003 | 1.21×/1.38×/1.27× |
| gpt-oss-120b | 28.4 | 205/813/2909 | 185/600/1594 | 153/340/964 | 142/326/942 | 1.31×/1.84×/1.69× |
| Qwen3.5-122B FP8 | 54 | does not fit | 135/317/686 | 100/193/496 | 97/182/456 | 1.40×/1.74×/1.51× |

Prefill: placement over UVA is 1.64× (BF16), 1.59× (FP8), 1.25× (20b), 1.30× (120b) and 1.18× (122B). Count-free
placement performs like UVA, so the gain comes from the counts, not from the mechanism. With a quarter of the expert
bytes on Grace, BF16 keeps 97/85/85 % of no-offload decode and 84 % of prefill, and gains 43 % KV capacity.

## 8. Limitations

1. **NUMA-mode GH200 only.** The GPU must be a NUMA node with ATS. CDMM systems fail at startup with the reason;
   there is no VMM fallback (vllm1 has one, at about 90 GB/s).
2. **MXFP4 budget overshoot of about 6 %.** The plan counts expert bytes in the checkpoint layout at construction.
   The Hopper swizzle later pads 2880 → 3072, so 28.4 GiB requested becomes 30.11 GiB on Grace. This errs on the
   safe side, and the startup log reports the real bytes.
3. **Formats tested:** BF16, FP8 block, MXFP4 and GPTQ-Int4, on Triton, Marlin and Humming (§7.1). Other
   quantization methods go through the same hooks and sweep. A method that keeps an unplaceable or hidden GPU
   expert copy fails at load. Marlin's off/on agreement is limited by its own run-to-run nondeterminism.
4. **One GPU.** TP/EP/DP are designed per rank (local slots through `expert_map`, per-rank budget) but untested.
   EPLB is rejected.
5. **Residency is verified at load.** The e2e scripts re-check after serving; vLLM itself does not re-check at
   runtime.
6. **Static placement.** Counts from a different workload lower the hit rate towards count-free, which is about UVA
   speed and never below it in these runs.

## 9. Comparison with vllm1 and vllm2

### 9.1 Design

| | vllm1 (`moe-offload-gh200-1015`) | vllm2 (`moe-offload-gh200-uva`) | vllm3 (this branch) |
|---|---|---|---|
| Integration | New `MoEOffloadConfig`; hook in `RoutedExperts.__init__`; context manager around `process_weights_after_loading` in the model loader | Mode inside `UVAOffloader` (`_maybe_offload_to_cpu`, `post_init`); `replace_parameter` → `place_like` | Separate `ExpertPlacementOffloader` chosen by `create_offloader`; `replace_parameter` calls a per-parameter hook that UVA also uses |
| Options | `--moe-offload-counts`, three alternative GPU-side budgets, policy, backend, rounding (7 options) | `--cpu-offload-moe-counts`, `--cpu-offload-moe-policy`; budget `--cpu-offload-gb`; `--cpu-offload-params` filter | Same two options plus `--cpu-offload-moe-gpu-experts`, in `MoEPlacementOffloadConfig`; budget `--cpu-offload-gb` |
| Allocator | C++ op in `csrc/` (461 lines), needs a vLLM build | Python ctypes, no build | Python ctypes, no build |
| Backends | numa (64 KiB) and egm (VMM, 2 MiB) | numa only, 2 MiB placement unit | numa only, 64 KiB |
| Register vs bind | bind → populate → `cudaHostRegisterPortable`; no re-bind | bind → populate → rebind → `cudaHostRegister` last | bind → populate → `cudaHostRegister` → **bind again** |
| Policy after setup | `prefer (many):0` (per our probe, any register flag) | `prefer (many):0` | `bind:1` / `bind:0`, checked at load |
| MXFP4 | triton_kernels storage hook | through `replace_parameter` (needs triton tag v3.6.0) | through `replace_parameter` (triton_kernels 3.8, with the upstream layout fix) |
| Footprint | 14 files, +1615 lines incl. C++ | about +1030 lines Python | 3 new files (845 lines) + about 210 lines in 21 existing files (config from vllm4, `offloads_weights` call sites, 2 upstream fixes), +303 test lines; no build |

### 9.2 Evidence

| | vllm1 | vllm2 | vllm3 |
|---|---|---|---|
| Formats e2e exact vs off | BF16, FP8, GPTQ, MXFP4 20b | BF16, FP8, GPTQ, MXFP4 20b | BF16, FP8, MXFP4 20b and 120b |
| Model larger than HBM | no | Qwen3.5-122B (vs UVA) | Qwen3.5-122B (vs UVA) |
| Baseline | random placement | whole-tensor UVA (none for MXFP4: UVA was a no-op) | whole-tensor UVA for every model, MXFP4 included after the UVA fix; plus count-free placement |
| Residency after serving | 0 misplaced (short runs) | 0 misplaced, needs 2 MiB granularity | 0 misplaced / not-present / unbound VMAs at 64 KiB |
| Budget precision | 64 KiB | lower bound only: GPTQ 2.03 of 6 GiB, FP8 9.16 of 13 GiB | 64 KiB (plus the MXFP4 padding overshoot) |
| BF16 30B, half the experts on Grace, bs1 | about 202 tok/s | 204.5 | 222.5 |
| 122B, bs1 vs UVA | — | 121.4 vs 83.1 at 60 GiB | 135.4 vs 97.0 at 54 GiB |

The benchmarks differ in prompts, batch sizes and budgets, so cross-branch speed numbers are indicative only.

### 9.3 The difference that matters

All three branches hit the same driver behaviour, and only vllm3 identifies its cause:

- **vllm2** saw HBM pages move to Grace in 2 MiB blocks that mix GPU and CPU pages. It attributed this to "UVM
  block consolidation" and moved every boundary to 2 MiB. That stops the symptom but makes the budget inexact for
  any expert under 2 MiB. Its `register` runs after its last `rebind`, so its ranges end with the
  `prefer (many):0` policy our probes identified as the cause. In our probes, re-binding after registration kept
  pages put at 64 KiB granularity, including under the uint8 TMA load that moved them before. This was not run on
  vllm2's code, but it is consistent with everything vllm2 observed.
- **vllm1** registers last as well, so its ranges carry the same policy. Its after-generation checks passed, but its
  runs were short. Its 15 % slowdown at batch 64 with every expert in HBM is unexplained. Whether that comes from
  driver migration activity on these ranges is untested.
- **vllm3** has the cause (`cudaHostRegister` replaces the mempolicy), a two-line fix (`bind` after register), and a
  check that targets it (`unbound_vmas` from `numa_maps`). It keeps 64 KiB precision with no 2 MiB rule.

### 9.4 Which is best

This is written by the agent that built vllm3, so read it with that bias in mind.

**vllm3 is the best base to continue from.**

1. **Correct placement without giving up precision.** The whole feature rests on hot experts staying in HBM. vllm3
   explains why the driver moved them, fixes the cause, and keeps 64 KiB placement. vllm2 traded budget precision
   for stability. vllm1 keeps precision but carries the policy reset, which is exposed to the drift.
2. **Smallest fit into vLLM.** It reuses `--cpu-offload-gb`, the offloader lifecycle and `replace_parameter`.
   There is no new config class, no loader or MoE-layer edit, no `csrc/` and no build. The same hook fixed an
   existing UVA bug, so the change improves the mechanism it extends instead of working around it.
3. **The broadest like-for-like evidence.** Five models, including two larger MoE models (one larger than HBM), are
   exact against no offload or against UVA. Each is benchmarked against the offload a user would otherwise run, and
   against count-free placement to isolate the value of the counts.

What vllm3 should take from the others:
- **From vllm1:** a fallback backend for CDMM systems; it is slow, but it works.
- **From vllm1 and vllm2:** a GPTQ/Humming e2e run. Done in iteration 2 (§7.1).
- **From vllm2:** nothing structural. vllm2 could adopt the re-bind fix and return to 64 KiB.
