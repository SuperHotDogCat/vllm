# MoE expert offload on GH200 — vLLM

Running log for the `implement-moe-offload` workflow. Newest results are appended per phase.

## Arguments

| Argument | Value |
|---|---|
| target | `vllm` (cloned from https://github.com/vllm-project/vllm, `--depth 1`) |
| `--interactive` | **on**: the agent cannot reach the GH200; the user runs `moe_offload/gh200/*.sh` and pastes `moe_offload/gh200/results/*.txt` |

## Phase 0 — Target

- Path: `/home/c64088/moeoffloadexperimenttest/vllm3/vllm`
- Base commit: `f07ca06331e194be6b7ef56504f38a0f258535ee` (2026-12-08, "[Perf][Inkling2] Use head-tail block distribution ...")
- Working branch: `moe-offload-gh200` (nothing committed yet)
- Agent machine: x86_64, no CUDA, no torch, Python 3.9. Only CPU-only pure-Python tests can run here.
- Sync to the GH200: **open question Q0**.
- The repo rules (`AGENTS.md`) apply: minimal core changes, no CPU/GPU sync on the steady-state path, sparse comments,
  `uv`/`.venv`, `pre-commit run`.

## Phase 1 — Environment [GH200]: done (Round 1, 2026-12-08, host gh1)

Results: `moe_offload/gh200/results/step1.txt`.

| Fact | Value | Consequence |
|---|---|---|
| GPUs | 1 × GH200 480GB (97871 MiB), cc 9.0, driver 620.70.10, CUDA UMD 13.5, nvcc 13.4 | single GPU: TP/EP/PP can only be checked for startup behavior here |
| Coherent memory mode | `numa`; node 0 = Grace (72 CPUs, 478 GiB), node 1 = HBM (95 GiB, CPU-less); nodes 2–8 empty | **`numa` backend viable**; GPU node from NVML = 1, CPU node from `CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID` = 0 |
| ATS | Addressing Mode ATS, pageableMemoryAccess=1, usesHostPageTables=1 | GPU reads mmap memory in place |
| Page size / THP | 65536 B; THP `always` (defrag `madvise`) | `mbind` granularity 64 KiB; `MADV_NOHUGEPAGE` mandatory |
| UVM params | `uvm_ats_mode=1`, `uvm_disable_sam_migration=N`, access-counter migration `-1` (driver default); `numa_balancing=0` | migration possible in principle → residency check after serving |
| Python env | Python 3.12.3 (`/usr/bin/python3`, NGC torch 2.14.0a0 nv26.08), triton 3.8.0, `triton_kernels` in site-packages (vLLM detects API "3.8"), flashinfer 0.7.6.post1, humming 0.1.20, no deep_gemm, nvidia-ml-py 13.610 | |
| vLLM | pip has an editable install of `vllm1/vllm` (another experiment, different base and modified `csrc`); our checkout has **no compiled libs** | build our checkout in place (`build_ext --inplace`), run with `PYTHONPATH`, never touch the pip install |
| Shared filesystem | `/home/c64088/moeoffloadexperimenttest` here = `/workspace/moeoffloadexperimenttest` on gh1 | scripts and results sync with no extra step (Q0 answered) |

Probe (`probe_numa.py`, 2 GiB, 8 alternating 256 MiB runs):

| Check | Result |
|---|---|
| alloc (mmap + NOHUGEPAGE + mbind + POPULATE_WRITE) | PASS |
| cudaMemGetInfo drop vs bytes bound to node 1 | 1023 MiB vs 1024 MiB → KV-cache sizing sees HBM-node pages |
| residency after CPU write | 4 pages returned `-2` (ENOENT, not present) at offsets 1541734400… (inside a CPU run); 0 on the wrong node. All present and correct after the GPU work. **Open: treat not-present separately and re-query; watch in e2e.** |
| DLPack kDLCUDA wrap | PASS (`cuda:0`) |
| Triton on unregistered mmap | rejected ("cpu tensor?"), as expected → `cudaHostRegister` required |
| Triton read after register, 10× + per-page residency | PASS, 0 misplaced |
| H2D / D2D `copy_` into placed memory (loader path) | PASS, 0 misplaced |
| cuBLAS bf16 matmul on GPU-run and CPU-run slices | PASS |
| Kernel-read bandwidth (Triton) | HBM node 3438 GB/s, Grace node 392 GB/s, cudaMalloc 3586 GB/s (torch.sum 653/325; copy 423/403) |
| `VmPin` after register | 0 kB |
| alloc/free loop ending with queued kernels | PASS, counters 4831838208 mapped = released |

Decision D1: backend = `numa` only (pure-Python ctypes allocator, no native build of the helper). No backend option
(Ground rule 6, one value). Rounding fixed to `GPU_UP` as a named constant.

Script: `moe_offload/gh200/step1_env_check.sh` → `moe_offload/gh200/results/step1.txt`.
It runs the bundled `gh200_env_check.sh`, prints the Python env (torch, triton, triton_kernels, vllm and its native libs,
flashinfer, deep_gemm), and runs `probe_numa.py`: mmap + `MADV_NOHUGEPAGE` + per-run `mbind` (alternating 256 MiB
GPU/CPU runs over 2 GiB) + `MADV_POPULATE_WRITE`, DLPack `kDLCUDA` wrap, Triton read with and without
`cudaHostRegister` (10×, per-page `move_pages` after each read), H2D/D2D `copy_` (the vLLM weight-loader path), cuBLAS
matmul on both kinds of run, kernel-read bandwidth per node, the `cudaMemGetInfo` delta, and an alloc/free loop that ends
with queued kernels.

## Phase 2 — Recon (commit f07ca06)

1. **MoE layer and tensors.** Models call `FusedMoEFactory` (`vllm/model_executor/layers/fused_moe/layer.py:95`), which
   builds `RoutedExperts` (`fused_moe/routed_experts.py:81`, created at `layer.py:438`). `RoutedExperts.__init__` calls
   `quant_method.create_weights(layer=self, num_experts=num_local_experts, ...)` (`routed_experts.py:240`).
   - Unquantized (`fused_moe/unquantized_fused_moe_method.py:94-160`): `w13_weight (E, 2I, H)`, `w2_weight (E, H, I)`,
     optional `w13_bias (E, 2I)`, `w2_bias (E, H)`. E leads in every tensor.
   - FP8 (`quantization/fp8.py:548-688`): `w13_weight/w2_weight` fp8 with the same shapes; `w13_weight_scale`
     `(E, 2I/bn, H/bk)` fp32 (block) or `(E, 2)` (tensor); `w2_weight_scale`; optional static `w13/w2_input_scale (E,)`.
   - MXFP4 (`quantization/mxfp4.py:160 GptOssMxfp4MoEMethod`): packed uint8 weights plus uint8 block scales and biases,
     E leading.
2. **Ids.** Layer id = `MoERunner.layer_id` = `extract_layer_index(layer_name)` (`runner/moe_runner.py:1040`,
   `models/utils.py:1254`): the **absolute transformer block index** (dense first layers keep their index). Expert ids
   in routing (`topk_ids`) are **global logical ids**; under EP `ExpertMapManager.map_global_to_local` maps them to local
   slots (`routed_experts.py:371`). The routed-experts capturer (`--enable-return-routed-experts`,
   `fused_moe/routed_experts_capturer.py`) uses the same block index and global ids, so it is the count-file convention.
   Fused shared experts occupy ids ≥ `num_logical_experts`.
3. **Allocation point.** `torch.empty(...)` inside `create_weights` under the model-construction default device (CUDA).
   Model construction runs `make_layers` (`models/utils.py:975`), which wraps each decoder layer with
   `get_offloader().wrap_modules(...)` right after constructing it, **before weights load**. The loader then copies
   checkpoint shards into `param.data[...]` (`RoutedExperts.weight_loader`, `routed_experts.py:690+`).
   `process_weights_after_loading` (`model_loader/utils.py:142`) post-processes each module inside
   `device_loading_context` (`model_loader/utils.py:211`).
4. **Kernels on SM90.**
   - BF16: FlashInfer CuTe-DSL first on SM90 (`oracle/unquantized.py:80-85`), then Triton. CuTe-DSL interleaves w13 per
     expert (`oracle/unquantized.py:490`), at the same size.
   - FP8 block: Triton on SM90 for TP, FlashInfer CUTLASS for EP (`oracle/fp8.py:128-138`).
   - MXFP4 (gpt-oss): FlashInfer TRTLLM and AITER are unavailable on SM90, so `TRITON` (triton_kernels `matmul_ogs`,
     `oracle/mxfp4.py:460-498`). The swizzled tensors are installed via `store_params_in_triton` (`oracle/mxfp4.py:85`),
     which calls `replace_parameter` and makes the triton_kernels tensor share the parameter storage.
   - Triton kernels validate pointers, so numa memory needs `cudaHostRegister`.
5. **Moves after load.** Everything goes through `replace_parameter` (`model_executor/utils.py:179`):
   same shape/stride/dtype/device → `copy_` in place; smaller or equal byte size → copied into the old storage
   (`_in_own_storage`, `utils.py:140`; the per-expert slab may change → needs re-bind); larger → `.data` rebound to the new
   (HBM) tensor → **placement lost**. `device_loading_context` re-offloads only if the `_vllm_is_uva_offloaded` marker is
   gone, but `replace_parameter` keeps the Parameter object, so that never fires (known caveat).
   `process_weights_after_loading` runs with full new tensors on the GPU per layer (transient).
6. **Quant methods that reallocate.** Any method whose result grows (Humming pad, Marlin repack with larger layout,
   some MXFP4 scale swizzles) rebinds through `replace_parameter`; methods that assign `layer.w13_weight = Parameter(...)`
   or keep private kernel buffers bypass it (`quantization/quark/quark_moe.py`, `modelopt.py`, compressed-tensors MoE
   schemes, `inc_*`). Online quantization (`--quantization fp8` on a BF16 checkpoint etc.) creates meta weights
   (`replace_parameter` `uses_meta_device` branch).
7. **Existing offload → archetype A.** `OffloadConfig` (`vllm/config/offload.py`): `--offload-backend auto|uva|prefetch`;
   UVA: `--cpu-offload-gb` (GiB per GPU, default 0) and `--cpu-offload-params` (name-segment filter, default empty);
   prefetch: `--offload-group-size`, `--offload-num-in-group`, `--offload-prefetch-step`, `--offload-params`.
   `UVAOffloader` (`model_executor/offloader/uva.py`) copies whole parameters to pinned CPU memory and replaces `p.data`
   with a CUDA view (GPU computes on host memory in place) → archetype A. `create_offloader` (`offloader/base.py:142`)
   selects the offloader once per worker (`v1/worker/gpu/model_runner.py:391`); `post_init` runs after weights are
   loaded and processed (`model_runner.py:600`). Plumbing: `engine/arg_utils.py:586-592, 1475-1490, 2944`.
   Reusable: `_vllm_is_uva_offloaded` marker read by `fused_moe.py:1755 _weights_host_resident` (switches Triton to
   per-expert token grouping for host-resident weights), `direct_reload_refusal` (`reload/direct.py:72`) and several model
   checks that key off `cpu_offload_gb > 0`.
8. **Features touching memory/placement (default).** CUDA graphs (on): pointers stable after load → OK.
   torch.compile (on): `OffloadConfig.compile_factors` hashes all fields → new fields included automatically.
   KV-cache sizing (on): `memory_profiling` uses `cudaMemGetInfo` deltas (`non_torch_increase`), so HBM-node pages are
   counted; "Model loading took X GiB" uses torch counters and under-reports placed bytes. Prefix caching (on): no
   interaction. Sleep mode (off): CuMemAllocator pool does not own placed memory → stays resident during sleep.
   Direct weight reload / RL refit (off): already refused when `cpu_offload_gb > 0`. EPLB (off): moves expert weights
   between slots at runtime. Expert substitution (checkpoint-driven): `SubstitutedRoutedExperts` allocates only retained
   experts. Speculative decoding (off): draft/MTP MoE layers that are not built through `make_layers` are not wrapped.
   LoRA on MoE (off).
9. **Parallelism.** TP (experts sharded along I: per-rank slab is a slice), EP (`--enable-expert-parallel`: local expert
   subset, global→local map), PP (`make_layers` gives each rank a contiguous layer range), DP (separate engine
   processes). Ranks are processes. GPU count on the GH200: pending Phase 1.
10. **Conventions.** Logger `vllm.logger.init_logger`, `logger.info_once/warning_once`; errors are plain
    `ValueError`/`RuntimeError` with descriptive messages; tests are pytest under `tests/` (`tests/AGENTS.md`); config
    fields are pydantic dataclasses with docstrings that become `--help` text.
11. **Routing instrumentation.** `--enable-return-routed-experts` returns `RequestOutput.outputs[i].routed_experts`
    / prompt routed experts as `[seq_len, num_layers, top_k]` arrays (`outputs.py:95`) → a converter to the count file
    is enough (Ground rule 8).

## Phase 3 — Design (draft, awaiting confirmation)

See the "Design" message in the session; copied here once confirmed.

## Phase 3 — Design (confirmed by the user, 2026-12-08)

User answers: design approved as proposed; build this checkout in place on gh1 (`setup.py build_ext --inplace`,
`PYTHONPATH`, the pip install untouched); checkpoints from `~/master-research/moe_measurement` (gh1:
`/workspace/master-research/moe_measurement`, overridable with `MODEL_ROOT`); counts collected from ShareGPT
(calibration / held-out halves). Quantization beyond BF16/FP8/MXFP4: covered generically, untested (Q1 default);
online quantization rejected at load; budget only via `--cpu-offload-gb` (Q5 default).

**Integration (archetype A).** Count mode of the UVA backend: `create_offloader` returns `ExpertPlacementOffloader`
when `cpu_offload_moe_counts` is set. It hooks the existing `wrap_modules` (right after each decoder layer is
constructed, before weights load) and `post_init` (after load and post-processing). No core file (AGENTS.md list) is
touched.

**Options (reuse table, Ground rule 6).**

| Option | Outcome with `--cpu-offload-moe-counts` |
|---|---|
| `--cpu-offload-gb` | reused: GiB of routed expert weights per GPU read from CPU memory, rounded up to whole experts (`n_gpu = pairs − ceil(bytes/expert_bytes)`); must be > 0 |
| `--offload-backend` | `auto`/`uva` select count mode; `prefetch` → config error |
| `--cpu-offload-params` | config error if non-empty |
| `--offload-group-size/-num-in-group/-prefetch-step/--offload-params` | config error if prefetch is active |
| `--enable-return-routed-experts` | composes (source of the count file) |
| **new** `--cpu-offload-moe-counts PATH` | count file; its presence enables the mode |
| **new** `--cpu-offload-moe-policy global\|per-layer` | default `global` |

New options: **2**. No backend option (only `numa` built), no rounding option (`GPU_ROUNDS_UP` constant), no
N/K budget options (expressed through the byte budget).

**Ids.** Layer = absolute decoder block index (`extract_layer_index(layer_name)`), expert = global logical id; fused
shared experts (id ≥ logical experts) always stay on the GPU and are outside the budget.

**Selection** (`moe_placement.select_gpu_experts`): identical to `plan_placement.py` (global top-N by
(−count, layer, expert); per-layer top-⌊N/L⌋); computed once at the first MoE layer over the count-file layers inside
this rank's PP range and this rank's experts (EP).

**Validation (fail at load).** Malformed JSON / ids / negative, non-finite or boolean counts (parse);
expert id ≥ number of logical experts; an MoE layer missing from the file ("has no counts"); a count-file layer that
is not an MoE layer (post_init); `cpu_offload_gb ≤ 0` etc. (config).

**Placed tensors.** Every `RoutedExperts` parameter with E leading and a per-expert slab ≥ one page: BF16 w13/w2;
FP8 w13/w2 (block scales, 768 B/expert, stay in HBM); MXFP4 w13/w2 weights and block scales (biases, 11.5 KB/expert,
stay in HBM). One mapping per tensor: `mmap` → `MADV_NOHUGEPAGE` → `mbind` every page-snapped range → 
`MADV_POPULATE_WRITE` → `cudaHostRegister` → DLPack `kDLCUDA` tensor with the source's shape and strides → copy.

**Post-processing.** `replace_parameter`: same layout → in-place copy; smaller/equal → into the old storage (then
`post_init` re-binds if the per-expert slab changed, with `MPOL_MF_MOVE`, unregister/register around it); larger →
`param._vllm_reoffload(new)` places it with the same mask (4 lines in `model_executor/utils.py`). MXFP4
`store_params_in_triton` goes through `replace_parameter`, so the triton_kernels tensors share placed storage.
`post_init` fails if a placed parameter object was replaced, left placed memory, or a quant method keeps another
expert-major tensor ≥ a page in HBM (params, buffers, triton `.storage.data` attributes).

**Feature compatibility.**

| Feature (default) | With count mode |
|---|---|
| CUDA graphs (on) | compatible: pointers fixed after load; release deferred while capturing |
| torch.compile (on) | compatible: new fields are in `OffloadConfig.compile_factors` |
| KV-cache sizing (on) | compatible: HBM-node pages reduce `cudaMemGetInfo` (probe: 1023 of 1024 MiB) |
| "Model loading took X GiB" log (on) | under-reports placed HBM bytes; the placement log reports them |
| Prefix caching, chunked prefill (on) | no interaction |
| Triton expert assignment | placed params carry `_vllm_is_uva_offloaded` → grouped per-expert path |
| Direct weight reload (off) | already refused because `cpu_offload_gb > 0` |
| Sleep mode (off) | placed memory is outside the CuMem pool: stays resident during sleep (not tested) |
| EPLB (off) | startup error |
| Expert substitution (checkpoint) | startup error |
| Online quantization | startup error (meta weights) |
| Draft / MTP MoE layers | layers with an id ≥ num layers or duplicate stay in HBM with a warning |
| TP / EP / PP / DP | per rank: TP same plan, EP local experts, PP local layers, own GPU's nodes; budget per GPU. Only 1 GPU on gh1: multi-GPU untestable here |

**Load-time peak.** Placed GPU bytes + one decoder layer's expert tensors (allocated by `create_weights` before
placement; `empty_cache` after construction) + `process_weights_after_loading` transients.

**Errors and leaks.** Every `mmap`/`madvise`/`mbind`/`move_pages`/`munmap` call raises `OSError` naming the call, its
arguments and the errno name; CUDA calls name the call, pointer, size and error. One owner per mapping (the DLPack
capsule deleter: sync device → `cudaHostUnregister` → `munmap`); `numa_memory.COUNTERS` mapped/released;
`live_bytes()` must be 0 after teardown. Residency: `numa_memory.residency()` (per page `move_pages`) at load
(raises on misplaced or not-present pages) and from the e2e scripts after serving.

Non-goals v1: runtime re-placement, prefetching, online profiling, egm/uvm backends.

## Phase 4 — Implementation

| File | Change |
|---|---|
| `vllm/model_executor/offloader/moe_placement.py` (new) | pure core: count parsing/validation, selection, budget, page snapping |
| `vllm/model_executor/offloader/numa_memory.py` (new) | ctypes NUMA mappings, DLPack, register, release, residency, counters |
| `vllm/model_executor/offloader/expert_placement.py` (new) | `ExpertPlacementOffloader` |
| `vllm/config/offload.py` | 2 fields + validation |
| `vllm/engine/arg_utils.py` | 2 CLI options + plumbing |
| `vllm/model_executor/offloader/base.py` | select the offloader |
| `vllm/model_executor/utils.py` | `_vllm_reoffload` hook in `replace_parameter` |
| `vllm/model_executor/layers/quantization/utils/mxfp4_utils.py` | D3: triton_kernels 3.8 layout API on SM90 (pre-existing bug) |
| `tests/model_executor/offloader/test_moe_placement.py` (new), `tests/model_executor/test_utils.py` | unit tests |
| `moe_offload/` | experiment scripts: oracle, oracle comparison, count collection, e2e check, comparison, GH200 scripts, data |

Local verification (x86, no GPU): ruff 0.17.2 format + check clean; `test_moe_placement.py` 22 passed (run without the
vllm package import); oracle comparison 160 randomized cases (global, per-layer, per-layer K, byte budget) PASS.

## Round 2 [GH200]

Attempt 1 (2026-12-08 15:08, 1391 s): **build failed** in the optional `_deep_gemm_C` extension only (vendored DeepGEMM
`e9ba734` uses `torch::stable::{bitwise_*, permute, index_select, floor_divide}` and `TORCH_VERSION_2_14_0`, which the
NGC `torch 2.14.0a0+4fdf77b nv26.08` headers lack). `setup.py` builds all targets in one `cmake --build`, so ninja stopped
before `_C_stable_libtorch` and FA3. Nothing after the build ran. Decision D2: build every other target of the
configured tree and install it per component like `setup.py` (fallback in `step2.sh`); DeepGEMM stays unavailable,
as it already was in this environment (FP8 MoE on SM90 TP uses Triton anyway, `oracle/fp8.py:128-138`).

Attempt 2 (2026-12-08 15:3x): build (fallback) OK; vLLM `0.1.dev400+gf07ca0633` imports from the checkout; CLI help
lists both options; unit tests and oracle comparison PASS. Helper: placement exact for MXFP4-like (slab 8294400 B,
+606208 effective GPU B) and BF16-like slabs incl. 10 Triton reads; `replace_parameter[equal|larger]` PASS; release 0
live bytes; kernel-read bandwidth 3792 GB/s (GPU node) / 356 GB/s (CPU node). Failures:

1. `replace_parameter[smaller]` FAIL in the plain run (17 misplaced + 3 not-present of 500 pages after
   `mbind(MPOL_MF_STRICT|MPOL_MF_MOVE)`), PASS under compute-sanitizer: in-place re-binding does not migrate pages
   reliably. Root cause of the need: `_in_own_storage` copied a result with another slab size into placed storage.
   Fix: `replace_parameter` hands every result to `_vllm_reoffload`; `place_experts` returns `src` if it already spans
   a mapping with that placement and slab, else a fresh placed copy (the old mapping is released with its storage).
   `rebind_experts` and `MPOL_MF_MOVE` are removed; `is_placed` now also requires the placed slab layout.
2. compute-sanitizer exit 9: its only error is a 1-byte leak from torch's pinned host cache (`.item()` in
   `torch.equal`), no access errors. `step2.sh` now prints leak origins and the access-error count separately.
3. Count collection: `AuxOutput Connector requires prefix caching` (`vllm/config/vllm.py:1339`). The collector now
   keeps prefix caching on and reports requests with fewer routed tokens than prompt+output−1.
4. `e2e_mxfp4_off`: `triton_kernels` 3.8 `HopperMXValueLayout` asserts `mx_axis in [-1, -2]`; vLLM passes 1. This
   breaks gpt-oss on SM90 with triton_kernels 3.8 independent of offload. D3: pass -2 (same axis of the 3-D weight)
   for 3.8.
5. e2e `on` and negative tests: no count files (consequence of 3).

Attempt 3 (2026-12-08 15:52–16:07, `SKIP_BUILD=1 STEPS="unit helper counts e2e negative"`):

- Unit tests, oracle comparison PASS. Helper: placement, Triton reads, bandwidth (3796 / 356 GB/s), release PASS;
  `replace_parameter[*]` reported `idempotent=False` only because the test compared against a second `p.data`
  access (a new tensor object each time); storage kept for `equal`, fresh for `smaller`/`larger`, live bytes exactly
  old→new mapping size. Test fixed. Sanitizer: 0 access errors; the 1-byte leak is torch's pinned host cache.
- Counts BF16/FP8 calib+held-out: 512 prompts, ~125.8k tokens, 48/48 layers, 128 experts, 0 requests with missing
  routed tokens under prefix caching.
- **BF16 and FP8 e2e: all PASS** (placement == oracle, residency 0 misplaced/0 absent after load and serving,
  8/8 greedy identical with max |Δlogprob| 0, wikitext ppl identical, 0 live bytes after teardown).

  | | weights in HBM (off) | KV cache off → on | Δ | hit rate (calib) | serve 64×256 tok/s off → on |
  |---|---|---|---|---|---|
  | BF16, 27 GiB to CPU | 56.93 GiB | 35.22 → 62.26 GiB | +27.04 | 0.846 | 4097 → 1595 |
  | FP8, 13.5 GiB to CPU | 29.1 GiB | 62.01 → 75.51 GiB | +13.50 | 0.845 | 6019 → 2793 |

  Load time +6.5 s (BF16) / +3.2 s (FP8). The NVML load peak (~91.9 GiB both modes) only reflects KV-cache sizing to
  `gpu_memory_utilization`; vLLM's "Model loading took" line under-reports in `on` mode (2.93 / 2.1 GiB) because
  GPU-node pages bypass the torch allocator, while KV sizing (non-torch memory) accounts for them correctly.
- MXFP4: `make_default_matmul_mxfp4_w_layout` in triton_kernels 3.8 returns a layout instance, not
  `(layout, opts)` (checked against upstream `release/3.8.x`; both Hopper layouts take `mx_axis=-2`). D3 now uses a
  3.8 branch building the instances. MXFP4 counts/e2e/negatives not yet run.

Attempt 4 (2026-12-08 16:26–16:36, `FORMATS=mxfp4`): the D3 3.8 layout branch works.

- Counts MXFP4 calib/held-out: 512 prompts, ~152k tokens, 24/24 layers, 32 experts, 0 short requests.
- **MXFP4 e2e:** placement == oracle, 8/8 greedy identical (|Δlogprob| 0), ppl identical (198.30; gpt-oss on raw
  wikitext; greedy text is coherent, so the 3.8 layout is right), 0 live bytes after each of 3 load cycles;
  hit rate 0.782 with 4.99 GiB on CPU; serve 5193 → 3069 tok/s. **Residency FAIL:** after load 538 pages bound to the
  GPU node are on node 0 (580, 610 in cycles 2, 3), 573 after serving, so pages keep moving. `post_init`'s check
  passed, so they moved during profiling / KV allocation / warm-up. Misplaced pages come in contiguous 64 KiB runs,
  not only boundary pages. BF16/FP8 under the same HBM fill (≈90 of 95 GiB on node 1) had none.
  HBM-node use after teardown grows 2.0 → 2.5 → 2.7 GB over cycles (live bytes 0) — to watch.
- Negative tests PASS: shifted layer ids ("has no counts; layer ids must be absolute decoder block indices"),
  expert id 32 ≥ 32, zero budget.
- Helper: `replace_parameter` FAILs were the test's own `w` reference keeping the previous mapping alive; fixed.

Round 3 (`step3.sh`): `probe_migration.py` snapshots residency after `load_model`, `determine_available_memory`,
`initialize_from_config`, `compile_or_warm_up_model`, engine ready and 3 serving rounds, attributing each moved page
to tensor/expert/boundary, with `/proc/vmstat` migration deltas, node-1 free memory and zone watermarks, and
`numa_maps`. Variants: MXFP4 at gpu_memory_utilization 0.9, 0.9 eager, 0.5; BF16 0.9 as control.

`bash moe_offload/gh200/step2.sh` → `results/step2.txt`: in-place build; unit tests (`test_moe_placement.py`,
`test_utils.py -k replace_parameter`, oracle comparison); GPU helper test + compute-sanitizer memcheck; counts
(calibration + held-out, 512 ShareGPT prompts × 128 tokens each) for the 3 models; e2e off/on for BF16
(`Qwen3-30B-A3B-Thinking`, 27 GiB on CPU), FP8 (`Qwen3-30B-A3B-Thinking-FP8`, 13.5 GiB), MXFP4 (`gpt-oss-20b`, 4.7 GiB,
3 load cycles); negative tests (shifted layers, expert id ≥ E, zero budget).

Round 3 results (2026-12-08 16:41–16:50, `step3.sh`):

- Helper: all PASS (incl. `replace_parameter` equal/smaller/larger, idempotence, exact live bytes, release).
- System: kernel 5.14.0-741 64k, `numa_balancing=0`, `demotion_enabled=false`, `zone_reclaim_mode=0`,
  4 GiB swap, `uvm_disable_sam_migration=N`, access-counter migration -1 (default), threshold 256.
- Probe (moved = bound to GPU node, found on node 0; all want GPU):

  | variant | after load | after profiling | after warm-up | serving ×3 |
  |---|---|---|---|---|
  | MXFP4 util 0.9 | 0 | 177 | 680 | 680 |
  | MXFP4 util 0.9 eager | 0 | 189 | 744 | 744 |
  | MXFP4 util 0.5 | 0 | 194 | 707 | 744 |
  | BF16 util 0.9 | 0 | 0 | 0 | 0 |

  Not memory pressure (0.5 leaves ~50 GiB free on node 1), not CUDA graphs, no `pgmigrate`/`pgdemote` in
  `/proc/vmstat`. Moved pages are in `*_weight_scale` tensors of most layers plus `L0.w13_weight`, in runs inside
  GPU ranges (not only boundary pages). `numa_maps` of the affected mappings shows policy **`prefer (many):0`**
  instead of our `bind:1`/`bind:0` VMAs: something replaced the mempolicy, and pages then move via a path that the
  kernel migration counters don't count (e.g. the driver's `migrate_vma`). Nothing in vLLM or triton_kernels 3.8
  calls `cudaMemAdvise`/prefetch/`mbind`/`set_mempolicy`.

Round 4 (`step4.sh`): standalone access-type probe (`probe_policy.py`: idle, Triton pointer loads, Triton TMA
descriptor loads (bf16, uint8), copy-engine clone / `.cpu()`, cuBLAS) reporting moved pages and policies; strace of
policy syscalls with stacks and of `nvidia-uvm` ioctls during the MXFP4 eager probe; BF16 policy tally as control.

Round 4 results (2026-12-08 17:01–17:04): `strace` is not installed on gh1 (syscall traces skipped).

- `probe_policy.py`: right after `place_experts` (bind → populate → `cudaHostRegister`) every mapping's VMAs already
  have policy `prefer (many):0` (one merged VMA instead of the bind:1/bind:0 VMAs) while pages are still correct.
  20 reads each with Triton pointer loads, Triton TMA (bf16), copy-engine clone / `.cpu()`, cuBLAS, or idle: 0 pages
  moved. **Triton TMA reads of uint8 data moved 49 of 1013 pages** to node 0. BF16 e2e mappings are also
  `prefer (many)` from load on but nothing reads them via uint8 TMA, hence no drift.
- Root cause: `cudaHostRegister` on this ATS/NUMA-mode driver (620.70.10) replaces the range's mempolicy with
  "prefer the CPU node"; uint8 TMA accesses (Hopper MXFP4 weights/scales in triton_kernels) then let the driver
  migrate GPU-node pages toward that preference (via a path not counted in `pgmigrate_*`). This contradicts the
  skill note "register after any re-bind; a registered range should not be re-bound", which assumed registration
  leaves the policy alone.
- Fix (in `numa_memory.place_experts`): `m.bind()` again right after `m.register(True)` (MPOL_MF_STRICT, no MOVE;
  pages already conform, so it also verifies them). `ResidencyReport` gains `unbound_vmas` (VMAs of live mappings
  whose numa_maps policy is not `bind:`), part of `ok`; `post_init` fails on `not report.ok`.

Round 5 (`step5.sh`): `probe_register.py` (baseline = fix, policy shown across unregister/re-bind/register,
mbind on a registered range, no registration, register flags read-only/mapped/portable; each with 20× uint8 TMA and
pointer reads, data check), `probe_policy.py` with the fix (all cases should PASS with bind policies), then
`step2.sh` helper + e2e for all three formats (`SKIP_OFF=1` reuses the off results).

Round 5 results (2026-12-08 17:10–17:16): **Phase 5 correctness complete for BF16, FP8 and MXFP4.**

- `probe_register.py`: `cudaHostRegister` (flags 0, mapped, portable) turns bind:1/bind:0 VMAs into one
  `prefer (many):0` VMA; 20× uint8 TMA then moves 59 of 1013 pages. `mbind` on a registered range works and keeps
  bind policies and pages through 20× uint8 TMA + pointer reads, data intact. Without registration TMA works but
  Triton pointer args are rejected ("cannot be accessed from Triton"); read-only registration is unsupported (801).
- `probe_policy.py` with the fix: every access type PASS with bind policies, 0 moved pages (uint8 TMA included).
- Helper all PASS; sanitizer 0 access errors (1-byte torch pinned-cache leak only).
- e2e (off reused): all PASS for all three formats, residency incl. 0 unbound VMAs after load and serving, MXFP4
  over 3 load cycles; greedy 8/8 identical, ppl identical, 0 live bytes after teardown. Load (on) 49 s / 36 s / 38 s.

Held-out hit rate (placement from calibration counts, scored on held-out counts; "held-out oracle" places by the
held-out counts themselves; count-free = uniform counts, per-layer):

```
bf16 cpu=13.5 GiB, GPU share 0.750: global 0.967, per-layer 0.966, count-free 0.750, held-out oracle 0.969
bf16 cpu=27 GiB, GPU share 0.500: global 0.851, per-layer 0.850, count-free 0.495, held-out oracle 0.856
bf16 cpu=40.5 GiB, GPU share 0.250: global 0.599, per-layer 0.598, count-free 0.244, held-out oracle 0.600
fp8 cpu=6.75 GiB, GPU share 0.750: global 0.967, per-layer 0.966, count-free 0.750, held-out oracle 0.969
fp8 cpu=13.5 GiB, GPU share 0.500: global 0.852, per-layer 0.851, count-free 0.495, held-out oracle 0.856
fp8 cpu=20.25 GiB, GPU share 0.250: global 0.599, per-layer 0.599, count-free 0.244, held-out oracle 0.601
mxfp4 cpu=2.36 GiB, GPU share 0.750: global 0.936, per-layer 0.931, count-free 0.753, held-out oracle 0.936
mxfp4 cpu=4.7 GiB, GPU share 0.503: global 0.778, per-layer 0.771, count-free 0.501, held-out oracle 0.779
mxfp4 cpu=7.1 GiB, GPU share 0.249: global 0.510, per-layer 0.465, count-free 0.229, held-out oracle 0.510
```

Round 6 (`step6.sh`, benchmarks): `bench.py` per config: decode tok/s at batch 1/8/64 (256 tokens, EOS ignored,
median of 3), prefill 32×2048 tokens, KV tokens, load time; configs per format: base, placement at 25/50/75 % of
expert bytes on CPU, per-layer and count-free at 50 %, whole-tensor UVA `--cpu-offload-params w13_weight w2_weight`
at 50 %.

### Round 6 results (gh1, 2026-12-08 17:18–18:07, commit f07ca063, all 21 configs exit 0)

Decode tok/s (median of 3, spread <1 % except the first batch-64 run of MXFP4), KV tokens. "hit" = calibration
GPU hit rate. Residency in every placement run: 0 misplaced / 0 not present / 0 unbound VMAs after serving.

| Config | CPU GiB | hit | bs1 | bs8 | bs64 | KV tokens |
|---|---|---|---|---|---|---|
| bf16 base | 0 | 1 | 248.8 | 926.8 | 4101.7 | 348160 |
| bf16 place | 13.5 | 0.966 | 241.9 | 784.8 | 3475.4 | 496640 |
| bf16 place | 27 | 0.846 | 222.5 | 512.2 | 1603.2 | 645120 |
| bf16 place per-layer | 27 | 0.845 | 222.2 | 506.0 | 1590.5 | 645120 |
| bf16 place count-free | 27 | 0.500 | 119.3 | 254.2 | 1019.1 | 645120 |
| bf16 UVA w13/w2 | 27 | – | 115.8 | 246.7 | 975.4 | 641024 |
| bf16 place | 40.5 | 0.594 | 163.6 | 283.0 | 864.1 | 792576 |
| fp8 base | 0 | 1 | 267.4 | 1209.2 | 6079.7 | 638976 |
| fp8 place | 6.75 | 0.966 | 251.2 | 1064.5 | 5198.6 | 712704 |
| fp8 place | 13.5 | 0.845 | 242.3 | 859.2 | 2828.1 | 786432 |
| fp8 place per-layer | 13.5 | 0.844 | 241.9 | 852.6 | 2808.1 | 786432 |
| fp8 place count-free | 13.5 | 0.500 | 168.8 | 459.7 | 1806.9 | 786432 |
| fp8 UVA w13/w2 | 13.5 | – | 165.0 | 443.1 | 1723.6 | 781312 |
| fp8 place | 20.25 | 0.593 | 203.7 | 524.2 | 1615.8 | 860160 |
| mxfp4 base | 0 | 1 | 298.4 | 1441.6 | 7132.1 | 3208192 |
| mxfp4 place | 2.51 | 0.938 | 287.6 | 1249.4 | 5736.0 | 3320832 |
| mxfp4 place | 4.99 | 0.782 | 252.7 | 864.4 | 3801.4 | 3429376 |
| mxfp4 place per-layer | 5.01 | 0.775 | 252.5 | 856.1 | 3764.0 | 3428352 |
| mxfp4 place count-free | 5.01 | 0.500 | 223.9 | 681.2 | 3089.6 | 3433472 |
| mxfp4 UVA w13/w2 | (4.82, lost) | – | 297.7 | 1449.3 | 7140.2 | 3198976 |
| mxfp4 place | 7.53 | 0.516 | 196.7 | 564.1 | 2592.2 | 3539968 |

Findings:
- Count-based placement at 50 % beats whole-tensor UVA at equal CPU bytes: bf16 1.92×/2.08×/1.64× (bs1/8/64),
  fp8 1.47×/1.94×/1.64×. Count-free placement ≈ UVA, so the gain is from the counts, not the mechanism.
- Per-layer ≈ global (≤1 % apart), matching their hit rates.
- KV capacity grows by the CPU bytes (bf16 27 GiB → +297k tokens).
- **MXFP4 UVA is not a valid baseline**: it equals base and its "Model loading took 13.54 GiB" equals base, so the
  MXFP4 weight swizzle (`replace_parameter` with a new GPU tensor) silently undoes UVA offload. Pre-existing upstream
  behavior of `UVAOffloader`, which does not set the `_vllm_reoffload` hook.
- **Prefill numbers invalid** (0.35–1.2 M tok/s): `enable_prefix_caching` is on by default and the warm-up cached
  all 32 prompts, so the timed runs were cache hits. `bench.py` now calls `llm.reset_prefix_cache()` before each
  prefill run; Round 7 reruns prefill only (`STEP=step7 BENCH_ARGS=--skip-decode`).

### Round 7 results (prefill only, prefix cache reset per run; gh1 2026-12-08 18:27–18:50, all exit 0)

Prefill tok/s, 32 × 2048-token wikitext prompts, median of 3 (spread <1 %). Residency OK in every placement run.

| Format | base | place 25 % | place 50 % | per-layer 50 % | count-free 50 % | UVA 50 % | place 75 % |
|---|---|---|---|---|---|---|---|
| bf16 | 73700 | 61687 | 34324 | 33956 | 21974 | 20976 | 18624 |
| fp8 | 74934 | 62822 | 35410 | 35076 | 23114 | 22323 | 20160 |
| mxfp4 | 56698 | 55256 | 50510 | 50343 | 40248 | (56762, not offloaded) | 42993 |

Placement at 50 % beats UVA in prefill by 1.64× (bf16) and 1.59× (fp8); count-free ≈ UVA again. MXFP4 loses only
11 % at 50 % in prefill (vs 47 % at decode bs64): its expert bytes per token are ~4× smaller.

### UVA re-offload fix (user approved 2026-12-08)

`UVAOffloader` now sets `p._vllm_reoffload = self._offload` (the same CPU copy/pin/UVA-view it applies at load), so
`replace_parameter` keeps a repacked result offloaded (MXFP4 swizzle used to put it back in HBM silently). Test:
`test_uva_offloader_keeps_repacked_weights_offloaded` (UVA and non-UVA) in
`tests/basic_correctness/cpu_offload/test_cpu_offload.py` (CI step "Basic Correctness CPU Offload").
Round 8 (`step8.sh`): fail-before/pass-after of the test, MXFP4 base vs UVA rerun with greedy bs8 comparison.

### Round 8 results (gh1 2026-12-08 18:56–19:00)

- New test: 2 failed on the original `uva.py` (UVA: 512 B left in HBM; non-UVA: weight back on cuda:0); with the
  fix 21 passed (new test, meta-weights test, `replace_parameter` tests).
- MXFP4 UVA w13/w2 4.7 GiB now offloads: "Model loading took" 13.54 → 8.42 GiB, KV 3208192 → 3431424 tokens.
  Decode 208.3/628.3/3002.9 tok/s (bs1/8/64), prefill 40479 (base 297.7/1445.6/7181.0, prefill 56656). Placement at
  the same bytes is 1.21×/1.38×/1.27× faster in decode, 1.25× in prefill; count-free placement ≈ UVA.
- Bench greedy bs8 base vs UVA: 7/8 identical; seq 6 diverges at token 184. Round 9 (`step9.sh`) checks with
  logprobs (e2e_check vs Round 5 off reference) and whether base bs8 itself is reproducible across processes.

### Round 9 results (gh1 2026-12-08 19:03)

- e2e_check MXFP4 with UVA w13/w2 4.7 GiB vs Round 5 off reference: greedy 8/8 identical, max |Δlogprob| 0,
  perplexity 198.296822 identical, live bytes after teardown 0. UVA + MXFP4 is exact.
- The Round 8 bench mismatch is run-to-run nondeterminism of the base config itself: base bs8 seq 6 differs between
  two base processes (step8 vs step9), and the UVA output equals the step9 base run 8/8. Bench greedy tokens are not
  an exactness check; e2e_check (the Round 5 harness) is.

### Round 10 plan: Qwen3.5-122B-A10B-FP8 (larger than HBM)

Checkpoint `Qwen3.5-122B-A10B-FP8` (119 GB, block-128 FP8, 48 MoE layers × 256 experts, ~9.4 MB per expert →
~108 GiB of experts; hybrid GDN/full attention, vision tower, MTP layer not loaded). No offload-off run fits, so:
counts are collected while serving with count-free placement at 54 GiB; correctness compares placement from counts
with whole-tensor UVA at the same 54 GiB (each exact vs off on the three smaller models); bench at 30/54/81 GiB on
CPU plus count-free and UVA at 54 GiB. `step10.sh`.

### Round 10 result (gh1 2026-12-08 19:10)

Counts collection under count-free placement at 54 GiB: placement OK (54.0 GiB on the GPU node, 0 unaligned
boundaries, 48 × 128/256 on GPU), then vLLM refused CUDA graph capture: "max_num_seqs (1024) exceeds available
Mamba cache blocks (550)". Hybrid-model memory constraint, not offload: 122B runs now use `max_num_seqs=256`.
The 30 GiB budget leaves too little HBM for the GDN state; replaced by 40 GiB.

### Round 11 plan (user request: add gpt-oss-120b)

`gpt-oss-120b` in moe_measurement has metadata only; `step11.sh` downloads the 15 safetensors shards (65 GB,
`openai/gpt-oss-120b`) if missing. 36 layers × 128 experts × 13.2 MB = 56.7 GiB of experts: fits HBM, so it gets a
real off reference (off vs placement 50 % with 2 load cycles, off vs UVA 50 %) and budgets 14.2/28.4/42.5 GiB.
Qwen3.5-122B as Round 10 with max_num_seqs 256 and budgets 40/54/81. `bench.py` gained `--engine-args`;
`compare_pair.py` compares two e2e_check results.

### Round 11 results (gh1 2026-12-08 20:16–21:27, all steps exit 0)

Correctness:
- gpt-oss-120b (MXFP4): off vs placement 28.4 GiB (2 load cycles) and off vs UVA 28.4 GiB: greedy 8/8, max
  |Δlogprob| 0, ppl 194.981695 all three; residency [0,0,0] and oracle_equal in both cycles; 0 live bytes.
- Qwen3.5-122B-A10B-FP8 (no off reference): placement 54 GiB vs UVA 54 GiB: greedy 8/8, max |Δlogprob| 0, ppl 4.383924
  both; residency [0,0,0], oracle_equal, 0 live bytes. Counts collected under count-free placement (0 short requests).

Held-out hit rates (calib placement / held-out oracle): oss120 75 % 0.969/0.970, 50 % 0.868/0.869, 25 % 0.646/0.647;
q122 75 % 0.942/0.945, 50 % 0.804/0.808, 25 % 0.564/0.567.

| Config | CPU GiB | bs1 | bs8 | bs64 | prefill | KV tokens (bench) |
|---|---|---|---|---|---|---|
| oss120 base | 0 | 204.9 | 812.7 | 2909.2 | 35009 | 646144 |
| oss120 place | 15.06 | 195.1 | 718.6 | 2547.8 | 34434 | 1080320 |
| oss120 place | 30.11 | 184.9 | 599.9 | 1593.5 | 32632 | 1514496 |
| oss120 place count-free | 30.54 | 153.3 | 340.3 | 964.2 | 25140 | 1537024 |
| oss120 UVA w13/w2 | 29.17 | 141.6 | 326.3 | 941.8 | 25193 | 1531904 |
| oss120 place | 45.07 | 157.3 | 371.9 | 900.0 | 27560 | 1956864 |
| q122 place | 40 | 147.8 | 408.7 | 840.0 | 16169 | 511104 |
| q122 place | 54 | 135.4 | 316.6 | 686.4 | 12453 | 1062336 |
| q122 place count-free | 54 | 100.2 | 193.4 | 496.2 | 10946 | 1062336 |
| q122 UVA w13/w2 | 54 | 97.0 | 181.9 | 455.5 | 10593 | 1060224 |
| q122 place | 81 | 104.9 | 191.6 | 410.6 | 8393 | 2152128 |

Placement vs UVA at equal CPU bytes: oss120 1.31×/1.84×/1.69× decode, 1.30× prefill; q122 1.40×/1.74×/1.51× decode,
1.18× prefill. Count-free ≈ UVA again.

Known deviation: for MXFP4 the plan counts expert bytes in the checkpoint layout at allocation time
(`expert_placement.py:140`); the later swizzle pads 2880 → 3072, so the CPU bytes end ~6 % above
`--cpu-offload-gb` (28.4 → 30.11 GiB; 20b: 4.7 → 4.99). The startup log reports the actual bytes.

# Iteration 2 (2026-12-21): `/implement-moe-offload vllm --interactive`, revising vllm3

## Arguments and requests
- Target: this checkout (vllm3, branch `moe-offload-gh200-vllm3` on `f07ca063`); interactive mode, same gh1 setup.
- Push to `feature/gh200-moe-expert-placement-python` when committing.
- Config as in vllm4 (`MoEPlacementOffloadConfig` under `OffloadConfig.moe_placement`, backend `moe_placement`,
  `EngineArgs.create_offload_config`, `OffloadConfig.offloads_weights`, `--cpu-offload-moe-gpu-experts`).
- Reuse `vllm/utils` first: the DLPack code of `extensible_tensor.py` and `numa_utils.py`.
- PR vllm-project/vllm#73994 review: the re-offload hook must be UVA-only (non-UVA moved Marlin's input to the CPU
  mid-processing), and a repack that is a view of the same storage (FP8 Marlin `layer.weight.t()`) must not be
  re-offloaded. Hooking `replace_parameter` alone may not be enough.
- Experiments: BF16, FP8, MXFP4, plus the Humming and Marlin MoE backends.

## Recon (iteration 2)
Paths that change expert weights after loading, besides `replace_parameter` with the same name:
- `unquantized_fused_moe_method.py:257` assigns `layer.w13_weight.data = _maybe_pad_weight(...)` directly (ROCm
  padding; a no-op on CUDA, but it bypasses the hook).
- Humming MoE (`quantization/humming.py:792` → `utils/humming/moe.py` `_replace_layer_parameters` →
  `humming/linear.py:37 replace_layer_parameters`): installs kernel tensors with `set_kernel_parameter` under names
  that may not exist yet, so `replace_parameter` creates a **new Parameter without the hook**; loaded params it no
  longer reads are adopted under a new name (`move_parameter`) or retired (`retire_parameter`, data kept).
- GPTQ/AWQ (`auto_gptq.py:692`): `replace_parameter` per tensor, then aliases `layer.w13_weight = layer.w13_qweight`;
  a `None` conversion result means the backend rewrote the params itself (Humming).
- `device_loading_context` (`model_loader/utils.py:217`): any param flagged `_vllm_is_uva_offloaded` that comes back
  as a new Parameter without the flag is re-offloaded as a whole pinned UVA tensor (wrong for placement).
- Kernels may keep references taken during processing (`store_params_in_triton` for MXFP4), so re-placing a
  tensor after the module's processing can leave a kernel reading a GPU copy.

Reusable infrastructure:
- `vllm/utils/extensible_tensor.py:uint8_tensor_from_ptr`: DLPack `kDLCUDA` uint8 wrapper (no deleter).
- `vllm/utils/numa_utils.py:get_libnuma`: libnuma handle (`mbind`, `move_pages`, `get_mempolicy`).
- `current_platform.get_device_numa_node(device)`: the GPU's nearest CPU node (falls back from the CPU-less HBM
  node via CPU affinity).
- `vllm/model_executor/utils.py:kernel_parameters`: the live params kernels read, under runtime names.

## Design (iteration 2)
1. **Config like vllm4.** `MoEPlacementOffloadConfig{counts, policy, cpu_offload_gb, gpu_experts}` in
   `OffloadConfig.moe_placement`; `offload_backend="moe_placement"` (picked by `auto` when counts are set);
   `--cpu-offload-gb` becomes the placement budget when `--cpu-offload-moe-counts` is given
   (`EngineArgs.create_offload_config`); `--cpu-offload-moe-gpu-experts` as the alternative budget;
   `OffloadConfig.offloads_weights` replaces the `uva.cpu_offload_gb > 0 or prefetch...` checks (direct reload,
   specialized decode refusals, kimi_k3 dsa).
2. **Two placement points instead of one.**
   - Early: `replace_parameter` calls `_vllm_reoffload` only when the result is in **new storage** (PR #73994), so
     same-storage views (Marlin `.t()`) are left alone; UVA sets the hook only when UVA is on (PR #73994).
   - Late, the new part: `BaseOffloader.process_weights_done(module)` (no-op by default), called by
     `process_weights_after_loading` after each quant method. The placement offloader sweeps the module's kernel
     tensors (`kernel_parameters`, persistent buffers, triton_kernels storages): every expert-major tensor of at least
     a page that is not in placed memory is placed with the layer's mask, in place (`p.data = placed`), and gets the
     hook. This covers new Parameters (Humming), direct `.data =` rebinds, new names and same-storage relayouts.
   - **Hidden-copy check.** Every GPU tensor replaced by either point is tracked with a `StorageWeakRef`; after the
     sweep, a storage still alive means a kernel kept the GPU copy, and loading fails naming layer, tensor and quant
     method.
   - `post_init` no longer tracks construction-time names: it checks every live kernel tensor of every MoE layer.
3. **Reuse.** DLPack through `uint8_tensor_from_ptr`, extended with an optional release callback (the one owner
   frees the mapping when torch drops the storage); `mbind`/`move_pages`/`get_mempolicy` through `get_libnuma()`;
   CPU node from `current_platform.get_device_numa_node`.
4. **Experiments.** BF16 (Triton), FP8 (Triton, Marlin, Humming), MXFP4 (triton_kernels, Marlin, Humming),
   GPTQ-Int4 Qwen3-30B-A3B (Marlin, Humming): each off vs on (greedy + logprobs + perplexity + residency after
   serving + oracle + teardown); Humming runs `off` twice (nondeterministic); then benchmarks vs whole-tensor UVA.

## Implementation (iteration 2, 2026-12-21)

Branch `feature/gh200-moe-expert-placement-python` (from `moe-offload-gh200-vllm3`).

- Config ported from vllm4 (`MoEPlacementOffloadConfig`, `offload_backend="moe_placement"`, `--cpu-offload-moe-gpu-experts`,
  `EngineArgs.create_offload_config`, `OffloadConfig.offloads_weights` at every manual check incl. `kimi_k3/nvidia/dsa.py`).
- Reuse: `numa_memory` now uses `mmap.mmap` + `mmap.madvise` (NOHUGEPAGE, POPULATE_WRITE), `get_libnuma()` `mbind`/`move_pages`
  (CDLL now `use_errno=True`; typed args, no argtypes mutation), `host_memory.pin_tensor`/`unpin_tensor` on a
  `torch.frombuffer` view, `extensible_tensor.uint8_tensor_from_ptr(..., on_release=)` (new optional arg: one immortal
  module-level DLPack deleter + callback dict), CPU node from `current_platform.get_device_numa_node`. Removed: own libc,
  raw syscall numbers, own DLPack structs, cuDeviceGetAttribute ATS probe (NUMA mode implies a coherent C2C system).
- `replace_parameter`: hook only for a result in new storage (PR #73994). UVA sets the hook only under UVA.
- Placement after processing: `BaseOffloader.process_weights_done(module)` (called per module in
  `process_weights_after_loading`) runs the placement sweep: every live kernel parameter (`kernel_parameters`, i.e. new
  names from Humming's `set_kernel_parameter` too) holding >= a page per expert must be `E` dense expert slabs along dim 0
  (else RuntimeError naming dtype/shape/strides) and is re-placed with the layer mask unless already placed with it; it
  gets the hook + flag. Buffers and non-parameter tensors on the layer and its quant method (incl. triton_kernels
  `.storage.data`) of that size must be in placed memory. Every storage a placed copy replaced must be dead after the
  sweep (StorageWeakRef), else a kernel kept a GPU copy -> RuntimeError. `post_init` sweeps again (later module hooks),
  logs per-tensor formats ("MoE expert placement kernel weights"), byte totals and residency.
- `device_loading_context`: a flagged param replaced by a new Parameter is re-offloaded with the recorded
  `_vllm_reoffload` (was: whole-tensor UVA, which would have un-placed experts).
- Same-storage relayout (result smaller than the placed storage, copied into it with another slab) is not hooked under the
  PR rule; the sweep re-places it. If a kernel wraps it before the sweep, the hidden-copy check fails loudly.
- Tests: `test_utils` re-offload (equal/smaller/larger/own-view), `test_cpu_offload` (UVA repack + new param through
  `device_loading_context`; non-UVA stays on device while processing), vllm4 `test_arg_utils` + `test_direct_reload` +
  AMD mocks, new `test_numa_memory.py` (CPU `expert_slab` layouts; GH200 place/read/residency/release).
  Local: ruff 0.17.2 format/check and typos clean; py_compile OK (no torch locally).

### Round 12 plan (gh1): `bash moe_offload/gh200/step12.sh`
env (Humming install check) -> pytest + helper -> GPTQ-Int4 counts -> e2e off/on for bf16_triton, fp8_{triton,marlin,
humming}, mxfp4_{triton,marlin,humming}, int4_{marlin,humming} (budgets 27/13.5/4.7/7 GiB; Humming off twice).

### Round 12 results (gh1 2026-12-21 15:01–15:43, commit 5933b1e2 + working tree)

Rebuilt in place against torch 2.14.0a0+nv26.08 / CUDA 13.4 (other vllm in the env; import check: vllm from this
checkout). `_deep_gemm_C` again fails to compile; rest built. humming-kernels 0.1.20, triton 3.8 / triton_kernels.
- pytest: 261 passed, 2 failed = test bug in `test_expert_slab` (expected `slab * 4`, slab was already bytes); fixed.
- helper: all PASS (place/reads/replace_parameter equal/smaller/larger/released/mask/release; bw GPU 3790, CPU 371 GB/s).
- Int4 counts collected (calib, heldout).
- e2e, all 18 runs exit 0. All 9 configs: placement == oracle, residency 0 misplaced/not present/unbound after load
  and after serving, live bytes 0 after teardown (2 cycles).
  - Exact off == on (8/8 greedy, ppl equal): bf16_triton (6.560324), fp8_triton (6.596175), mxfp4_triton (198.296822;
    triton_kernels Hopper layout w13 (32,5888,1472) strides (8667136,1,5888), scales swizzled and placed, no hidden copy).
  - Humming (fp8/mxfp4/int4): ppl on == off exactly; greedy differs, as off vs off2 (1/8, 1/8, 4/8 identical).
  - Marlin (fp8/mxfp4/int4): greedy 2/8, 1/8, 1/8; ppl 6.573792→6.584972, 197.102→196.918, 8.4016→8.3917. Off was run
    once, so the spread is unknown -> round 13 runs Marlin off twice and compares sha1 of every expert kernel param.
  - Formats logged per backend (all expert-major dense slabs, re-placed after repack): FP8 Marlin w13 int32
    (128,128,6144), Humming FP8 int32 same shape; MXFP4 Marlin int32 (32,192,11776) + e8m0 scales (32,96,5888) placed;
    MXFP4 Humming int32 (32,184,11776); GPTQ Marlin w13_qweight (128,128,3072); GPTQ Humming renamed w13_weight
    (128,128,3072) (new names from `set_kernel_parameter`, placed by the sweep). Small scales/zeros/biases stay on GPU.
  - Decode throughput serve 64x256 (off→on, half of expert bytes on CPU): bf16 4114→1710, fp8 triton 6032→2945,
    fp8 marlin 5443→2713, fp8 humming 5507→2782, mxfp4 triton 5192→3205, mxfp4 marlin 7549→3809,
    mxfp4 humming 7952→3727, int4 marlin 6457→3992, int4 humming 6562→4173 tok/s.

### Change before round 13 (user suggestion: UVA's `cpu_data = p.data.to("cpu")` staging for peak memory)
Upstream `uva.py:121` (5abeebdb) is the same as vllm3's `UVAOffloader._offload`; its `current_platform.
get_accelerator_view_from_cpu_tensor` is not in this base (still `vllm.utils.torch_utils`), so UVA is unchanged.
Placement now stages the same way where it owns the only reference (construction and the post-processing sweep):
copy to a CPU tensor with the same strides, rebind the param (frees the GPU copy; `empty_cache` returns it to the
driver so the HBM NUMA node can back the placed pages), then `place_experts(cpu_src)`, which fills the mapping with a
CPU copy through its host view. Peak per tensor: max(GPU copy, placed GPU part) instead of their sum. The
`replace_parameter` hook keeps the direct GPU copy (the caller still holds the source). `NumaNodes` now carries the
device. Test: `test_place_experts_reads_and_residency` also places from a CPU source.

### Round 13 results (gh1 2026-12-21 15:52–17:32, `step13.sh`: unit, e2e 1 cycle, bench; all steps exit 0)
- pytest: 265 passed (the `test_expert_slab` fix). helper: all PASS (bw GPU node 3795, CPU node 357 GB/s).
- e2e, all 9 configs: placement == oracle, residency 0/0/0 after load and after serving, live bytes 0 after
  teardown, and **every expert kernel tensor byte-identical off vs on (sha1)**. CPU staging changed nothing:
  outputs as in round 12, load +1 to +5 s (69.9 vs 67.5 s BF16), peak during load equal (KV cache fills HBM in both).
  - Exact (8/8 greedy, Δlogprob 0, ppl equal): bf16_triton 6.560324, fp8_triton 6.596175, mxfp4_triton 198.296822.
  - Humming: ppl on == off exactly (fp8 6.578570, mxfp4 195.724479, int4 8.396980); off vs off2 greedy also differs.
  - Marlin is nondeterministic run to run: off vs off2 greedy 1/8, 1/8, 1/8 and ppl |Δ| 0.00288 (fp8), 0.372
    (mxfp4), 0.000114 (int4). On vs off |Δppl| 0.0127, 0.921, 0.000493. Expert bytes identical, so placement
    can only change timing; with one off/off2 pair the spread is not well estimated (on−off is 2.5–4.4× it).
- Benchmarks (`bench.py`: decode tok/s bs1/bs8/bs64 median of 3, prefill 32×2048; same CPU GiB for placement
  and whole-tensor UVA of `w13`/`w2` weights or qweights):

| Config | CPU GiB | No offload bs1/bs8/bs64, prefill | Placement | Whole-tensor UVA | Placement / UVA (bs1/bs8/bs64/prefill) | KV tokens base/place/uva |
|---|---|---|---|---|---|---|
| bf16_triton | 27 | 247/937/4139, 63k | 219/592/1700, 33k | 118/264/1024, 21k | 1.85/2.24/1.66/1.56 | 339k/634k/625k |
| fp8_triton | 13.5 | 267/1204/6084, 75k | 244/875/2920, 35k | 168/458/1785, 22k | 1.45/1.91/1.64/1.58 | 638k/786k/784k |
| fp8_marlin | 13.5 | 237/1162/5661, 44k | 228/858/2804, 32k | 156/445/1472, 20k | 1.46/1.93/1.90/1.60 | 634k/782k/780k |
| fp8_humming | 13.5 | 242/1159/5613, 64k | 231/842/2853, 32k | 159/442/1482, 18k | 1.45/1.90/1.92/1.76 | 636k/784k/782k |
| mxfp4_triton | 4.7 | 298/1453/7152, 56k | 256/902/3891, 50k | 212/652/3095, 41k | 1.21/1.38/1.26/1.24 | 3208k/3430k/3427k |
| mxfp4_marlin | 4.7 | 354/1684/8024, 41k | 295/981/4116, 36k | 235/690/3231, 25k | 1.25/1.42/1.27/1.41 | 3166k/3376k/3375k |
| mxfp4_humming | 4.7 | 348/1740/8365, 69k | 277/951/3963, 41k | 228/679/3073, 26k | 1.21/1.40/1.29/1.59 | 3176k/3398k/3395k |
| int4_marlin | 7 | 235/1406/6637, 45k | 230/1155/4090, 41k | 187/710/2567, 31k | 1.23/1.63/1.59/1.33 | 785k/862k/863k |
| int4_humming | 7 | 236/1427/6748, 64k | 230/1184/4208, 53k | 189/700/2506, 30k | 1.22/1.69/1.68/1.77 | 790k/867k/867k |

  Placement beats whole-tensor UVA at the same CPU bytes in every config and batch size (1.21–2.24× decode,
  1.24–1.77× prefill), with the same KV capacity gain. Residency after the benchmarks: 0 misplaced in every run.

### Round 14 plan (user request: Marlin spread and load-time peak), `bash moe_offload/gh200/step14.sh`
- **spread**: fp8/mxfp4/int4 Marlin, 4 × off and 4 × on each (`e2e_check.py`, 1 load cycle), then
  `moe_offload/spread.py`: per-run ppl, group mean/sd/range, exact permutation test of mean(on) − mean(off)
  (70 splits, smallest p 0.029), greedy agreement off/off, on/on, off/on, and equal expert digests across all 8.
  PASS when p ≥ 0.05 and digests are equal.
- **peak**: `moe_offload/load_peak.py` patches `BaseModelLoader.load_model` in-process, samples the HBM node's
  MemUsed every ~2 ms (counts cudaMalloc and placed pages), split into load (build + checkpoint) and process
  (`process_weights_after_loading`), records torch max reserved and placed GPU bytes, and stops after
  `load_model` (no profile run, no KV cache). Off and on for the 9 configs and for Qwen3.5-122B-A10B-FP8 at
  54 GiB, whose off run is expected to fail out of memory. Not covered: `post_init` (a sweep that allocates
  nothing when every tensor is already placed).

### Round 14 results (gh1 2026-12-21 17:41–18:21, all 44 runs exit 0)
**Marlin spread** (4 × off, 4 × on, separate processes; expert digests equal in all 24 runs):

| Config | ppl off mean ± sd (range) | ppl on mean ± sd (range) | on − off | perm. p | greedy same off/off, on/on, off/on |
|---|---|---|---|---|---|
| fp8_marlin | 6.578783 ± 0.0057 (0.0132) | 6.579527 ± 0.0019 (0.0043) | +0.0007 | 0.857 PASS | 1.2, 1.2, 1.1 of 8 |
| mxfp4_marlin | 197.1080 ± 0.253 (0.567) | 197.6345 ± 0.113 (0.239) | +0.526 | 0.029 FAIL | 2.2, 2.7, 2.1 of 8 |
| int4_marlin | 8.390321 ± 0.0071 (0.0169) | 8.395480 ± 0.0048 (0.0114) | +0.0052 | 0.286 PASS | 2.2, 2.2, 2.6 of 8 |

MXFP4 Marlin, pooled over rounds 12–14: 7 off runs 196.81–197.44; the 5 on runs since CPU staging (round 13+)
197.55–198.10, all above every off run; the 1 on run before staging (round 12) 196.92, inside the off range.
Greedy agreement is the same within and across groups, and the bytes are identical, so this is a shift of a
nondeterministic backend's distribution, not wrong data. Cause open -> round 15 probe.

**Peak HBM during load** (`load_peak.py`, GiB on the HBM node above the base; load = build + checkpoint, process =
`process_weights_after_loading`, stopped before profiling/KV):

| Config | off: peak load / peak process / after | on: peak load / peak process / after | placed GPU | on − off after |
|---|---|---|---|---|
| bf16_triton (27 GiB) | 57.95 / 57.70 / 57.70 | 31.49 / 30.70 / 30.70 | 27.0 | −27.0 |
| fp8_triton (13.5) | 30.22 / 29.97 / 29.97 | 16.47 / 16.47 / 16.47 | 13.5 | −13.5 |
| fp8_marlin | 30.22 / 31.41 / 30.44 | 16.47 / 17.92 / 16.94 | 13.5 | −13.5 |
| fp8_humming | 30.22 / 31.58 / 30.44 | 16.55 / 18.08 / 16.94 | 13.5 | −13.5 |
| mxfp4_triton (4.7) | 13.80 / 26.84 / 14.56 | 9.04 / 13.13 / 9.46 | 5.07 | −5.10 |
| mxfp4_marlin | 15.02 / 15.14 / 14.63 | 10.25 / 10.38 / 9.86 | 5.62 | −4.77 |
| mxfp4_humming | 13.80 / 23.96 / 14.53 | 8.94 / 10.18 / 9.34 | 5.07 | −5.19 |
| int4_marlin (7) | 16.50 / 17.38 / 16.50 | 9.39 / 10.27 / 9.39 | 6.5 | −7.11 |
| int4_humming | 16.50 / 17.36 / 16.50 | 9.50 / 10.36 / 9.50 | 6.5 | −7.00 |
| Qwen3.5-122B-A10B-FP8 (54) | OOM at 94.80 ("Tried to allocate 1.50 GiB", 95 GiB GPU) | 64.22 / 62.90 / 62.90 | 54.0 | fits |

- Placement lowers the peak during load by about the offloaded GiB everywhere. CPU staging keeps the build peak
  within about one expert tensor of the final size (BF16 +0.79 GiB = one layer's w13, 0.75 GiB).
- Repack transients shrink with placement: MXFP4 triton_kernels +12.3 GiB off vs +3.7 on, MXFP4 Humming +9.4 vs
  +0.8 (the sweep places each layer's repacked tensors and frees the GPU copies before the next layer).
- The 122B model, which runs out of memory at 94.8 GiB without offload, peaks at 64.2 GiB with 54 GiB on Grace.

### Round 15 plan: `bash moe_offload/gh200/step15.sh` (`gh200/probe_marlin.py`)
In one eager process: MXFP4 Marlin placed (A) → every placed expert tensor cloned to plain GPU memory (B; the placed
memory must be released, proving no other reference) → re-placed from the GPU copies with the same masks (A2, GPU
fill, no CPU staging); 4 ppl per phase, digests checked per phase. Plus MXFP4 Marlin off (12 ppl) and controls
fp8_marlin on and mxfp4_triton on. Reading: A ≠ B within one process → memory location (or the slower reads'
timing) shifts Marlin; A = B but processes differ → something per process (load path, e.g. staging); A2 ≠ A →
the CPU-staged fill differs from the GPU fill despite equal digests.

### Round 15 results (gh1 2026-12-21 18:25–18:32, `probe_marlin.py`, eager, one process per row, all exit 0)

| Run | A: placed | B: all experts in plain GPU memory | A2: re-placed by GPU copy | p A/B, A2/B, A/A2 |
|---|---|---|---|---|
| mxfp4_marlin on | 198.433 ± 0.665 | 197.947 ± 0.729 | 197.961 ± 0.364 | 0.34, 0.97, 0.26 |
| fp8_marlin on | 6.58241 ± 0.0032 | 6.58631 ± 0.0058 | 6.58474 ± 0.0035 | 0.29, 0.63, 0.37 |
| mxfp4_triton on | 199.731533 × 4 | 199.731533 × 4 | 199.731533 × 4 | identical |
| mxfp4_marlin off (12 ppl) | 197.918 ± 0.532, range 197.05–198.75 | | | off vs A 0.14 |

- Digests equal in every phase. Marlin B is clean: moving the experts to GPU released all placed memory (live 0),
  so nothing else referenced it. (triton_kernels keeps its own reference through its storage wrapper, so its B
  still read placed memory; that row is only the determinism control.)
- MXFP4 Marlin varies by up to 1.9 ppl between repeats of the same request in one process (sd 0.5–0.7 eager), and
  moving the same bytes between Grace and HBM inside one process does not move that distribution; neither does
  CPU-staged vs GPU fill. In-process off (197.05–198.75) overlaps all on phases (197.04–198.98).
- Conclusion: no placement effect on Marlin's numerics is detectable. The round 14 MXFP4 Marlin result (p 0.029,
  the smallest a 4+4 test can give, one of three tests) is consistent with process-to-process variation of a
  backend whose in-process spread is twice the shift. Remaining unknown: what in Marlin MoE is nondeterministic
  (FP8 and Int4 too, smaller); it is the same with offload off.
