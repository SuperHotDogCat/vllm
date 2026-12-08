# MoE offload on GH200 — vLLM — working plan

## Arguments
- target: `vllm` → cloned https://github.com/vllm-project/vllm (shallow) into
  `/home/c64088/moeoffloadexperimenttest/vllm2/vllm`
- base commit: `b338d2085f78c39e0085b80daf79ba70f7021fc0` (2026-12-06)
- branch: `moe-offload-gh200-uva`, pushed to `git@github.com:SuperHotDogCat/vllm.git` (remote `fork`) on 2026-12-07.
  Renamed from `moe-offload-gh200` because the fork already had an unrelated implementation on that name
  (6 commits, `MoEOffloadConfig` design, tip `78e3bc6`); left untouched.
- commits: `19b727b` placement core + tests, `c69a606` numa_memory, `b76a4ef` UVA count mode + config/CLI,
  `0a23ac3` replace_parameter hook, `216e965` plan/scripts/results. Author `SuperHotDogCat`, DCO signed-off.
- `--interactive`: yes — user runs all GH200 steps and pastes results
- user question: can MoE offload be built by reusing `UVAOffloader`'s processing?

## Status
- [x] Phase 0 target resolved
- [x] Phase 1 env check — results below (RT1)
- [~] Phase 2 recon — offload path done (below); quant-method survey pending model choice
- [x] Phase 3 design — confirmed 2026-12-07 (user: BF16+FP8 **and MXFP4/int4**, reuse --cpu-offload-gb, Qwen3-30B-A3B test, go)
- [x] Phase 4 implemented (see below); CPU tests pass locally
- [ ] Phase 5 — RT3 `step3.sh` handed to user
- [ ] Phase 4–6

## Phase 1 results (RT1, `moe_offload/gh200/results/step1.txt`, host gh1, 2026-12-07)
- 1 × GH200 480GB (HBM 97871 MiB, 95 GiB visible to torch); Supermicro ARS-111GL-NHR; aarch64, kernel
  5.14.0-741.29.1.el9_9.aarch64+64k; container Ubuntu 24.04 (NGC torch 2.14.0a0 nv26.08, CUDA 13.4, python 3.12.3).
- Driver 620.70.10 (UMD 13.5), **CoherentGPUMemoryMode = numa** (not CDMM).
- NUMA: node 0 = Grace (72 CPUs, 489905 MB); **node 1 = HBM, CPU-less, 97280 MB**; nodes 2–8 empty (MIG placeholders).
- ATS: Addressing Mode ATS, `pageableMemoryAccess=1`, `usesHostPageTables=1`; `hostNumaId=0`;
  `hostNumaVmmSupported=1`; `CU_MEM_LOCATION_TYPE_HOST_NUMA` present (egm possible too).
- **Page size 64 KiB; THP = always** → PMD huge page is 512 MiB: `MADV_NOHUGEPAGE` on every numa mapping is mandatory.
- libnuma + `numaif.h` present; nvcc 13.4, cmake, ninja, gcc 13.3.
- vLLM on the node is the shared source tree (`/workspace/moeoffloadexperimenttest/vllm2/vllm` = this checkout),
  **not built/installed** (no `_C*.so`, no `_version`). → RT2 builds it (`step2_build.sh`).
- Verdict: **`numa` backend viable** (GPU node 1, CPU node 0), `auto` → numa. egm available as fallback.
  Single GPU → multi-GPU modes can't be tested here; design them to fail at startup or be per-rank-correct.
- Q1 answered: shared filesystem (agent home ↔ `/workspace` in container); source build needed.

## Phase 2 recon (offload path)

### Existing UVA offload = archetype A
- `vllm/config/offload.py`: `OffloadConfig.offload_backend` (`auto|uva|prefetch`), `UVAOffloadConfig.cpu_offload_gb`
  (GiB offloaded **per GPU**), `cpu_offload_params` (name-segment filter). CLI in `vllm/engine/arg_utils.py:1480-1484`,
  built at `arg_utils.py:2935`.
- `vllm/model_executor/offloader/base.py:142 create_offloader` → `set_offloader` in each worker's model runner
  (`vllm/v1/worker/gpu/model_runner.py:391`), so the config already reaches every TP/EP/PP worker.
- `vllm/model_executor/models/utils.py:1002 make_layers` calls `get_offloader().wrap_modules(...)` on each decoder layer
  **right after construction, before checkpoint load** (Ground rule 2 hook). Also called for towers
  (`interfaces.py:447`), transformers backend (`transformers/base.py:750`), whisper.
- `vllm/model_executor/offloader/uva.py:_maybe_offload_to_cpu`: per parameter, greedy in layer order until
  `cpu_offload_gb` is spent: `p.data.to("cpu").pin_memory()` → `get_accelerator_view_from_cpu_tensor`
  (`csrc/cuda_view.cu`: `cudaHostGetDevicePointer` + `torch::stable::from_blob` with a keep-alive deleter) →
  `p.data = view`, `p._vllm_is_uva_offloaded = True`. Granularity: **whole tensor**.
- Consumers of the marker:
  - `model_loader/utils.py:217 device_loading_context`: if `process_weights_after_loading` replaced a UVA param with a
    fresh device tensor, re-offload it (pinned copy + view).
  - `layers/fused_moe/fused_moe.py:1755 _weights_host_resident`: Triton skips naive block assignment for host-resident
    weights (groups each expert's tokens → one read per expert). Correct for CPU-resident experts too.
- Load-time HBM peak with UVA today: one decoder layer's parameters (allocated on GPU at construction, then moved).

### MoE tensors
- `layers/fused_moe/unquantized_fused_moe_method.py:65 create_weights`: `w13_weight (E, 2I, H)`, `w2_weight (E, H, I)`,
  optional `w13_bias (E, 2I)`, `w2_bias (E, H)`; E leading. Owner module: `RoutedExperts`
  (`routed_experts.py`), name in `self.layer_name` (e.g. `model.layers.12.mlp.experts`);
  `models/utils.py:1254 extract_layer_index` gives the block index.
- `process_weights_after_loading` (`unquantized_fused_moe_method.py:216`) → `_setup_kernel` →
  `convert_to_unquantized_kernel_format` → `replace_parameter` (`model_executor/utils.py:179`), which **copies into the
  existing storage** when shape/stride/dtype/device match (placement kept), otherwise rebinds `.data` (placement lost
  → caught by `device_loading_context` re-offload). ROCm padding irrelevant on GH200.
- Quant survey (subagent, verify before relying): `replace_parameter` (`model_executor/utils.py:179`, `_in_own_storage`
  `:140`) keeps the Parameter object and **copies the result into the old storage whenever it is not larger**; only a
  larger result (padding, bf16→fp32 bias) or `uses_meta_device` (online quant) rebinds to new storage.
  | method / backend | default SM90 | storage kept | note |
  |---|---|---|---|
  | unquantized FLASHINFER_CUTEDSL | yes (BF16) | yes (interleave, same size) | `oracle/unquantized.py:80-85,490-497` |
  | unquantized TRITON | fallback | yes | `:522-529` |
  | unquantized FLASHINFER_TRTLLM / CUTLASS | last | TRTLLM rebinds if I padded to 128 | `:484-520` |
  | unquantized MOONEP | no | no, [E+B] layout | `:443-475` |
  | FP8 block TRITON (Fp8MoEMethod, CT W8A8) | yes at TP/EP=1 | yes | `oracle/fp8.py:128-138,572-575` |
  | FP8 FLASHINFER_CUTLASS / DEEPGEMM | EP>1 / no | mostly (requant) | `experts/flashinfer_cutlass_moe.py:71`, `deep_gemm_moe.py:149` |
  | MXFP4 triton_kernels | yes | swizzled opaque layout; biases rebind (fp32) | `oracle/mxfp4.py:85-90,~1569-1603`, `quantization/mxfp4.py:385` |
  | GPTQ/AWQ int4 HUMMING | yes (ahead of Marlin) | renames params, pads N→256 K→128 (may rebind) | `humming/moe.py:319-428,412-413` |
  | GPTQ/AWQ MARLIN | 2nd | yes (same-size repack) | `oracle/int_wna16.py:~1757-1795` |
  Danger: a same-size repack copied into the old storage keeps `data_ptr` but can **change which bytes belong to which
  expert** (swizzle, scale reduction) → placement silently wrong. The post-load check must verify layout, not only ptr.

### Features to check (Ground rule 4)
- EPLB (`--enable-eplb`) moves expert weights between slots at runtime → placement goes stale.
- Sleep mode (`enable_sleep_mode`, default off) — CuMem allocator offload.
- KV-cache sizing from free memory after profiling; CUDA graphs (pointers stable → expected OK).
- Weight reload / RL refit (`replace_parameter`, direct reload).

## Phase 3 — Design (v1)  — status: PROPOSED, awaiting user confirmation

User asked for the design before answering the open questions, so every default chosen for them is marked
**[DEFAULT]** and can be overturned.

### D1. Integration path — archetype A, inside `UVAOffloader`
UVA offload already does "GPU computes on host memory in place", hooked at construction time
(`make_layers` → `wrap_modules`, before checkpoint load), plumbed to every worker. v1 adds a **count-driven expert
mode to the `uva` backend**; no new offloader class, no new `--offload-backend` value, no core-file changes.

| Piece | Reused | New / changed |
|---|---|---|
| CLI → `OffloadConfig` → `create_offloader` → each worker | as is | 2 config fields (D2) |
| hook `wrap_modules` (per decoder layer, pre-load) | as is | in counts mode, look for `RoutedExperts` submodules |
| budget | `--cpu-offload-gb` (GiB moved to CPU, per GPU) | in counts mode spent on the **coldest experts only** |
| tensor filter | `--cpu-offload-params` / `targets()` | optional restriction among per-expert tensors |
| memory | `cuda_view.cu` pattern (`from_blob` CUDA tensor + deleter) | new host-only op: numa-placed allocation (D6) |
| Triton host-resident strategy | `_vllm_is_uva_offloaded` marker | set it on placed params |
| `post_init` hook (`model_runner.py:603`, after load) | as is | validation, layout check, page-residency check, placement log |
| non-counts UVA behaviour | unchanged byte-for-byte | — |

### D2. Options
| Option (field in `UVAOffloadConfig`) | Type / default | Meaning |
|---|---|---|
| `--cpu-offload-moe-counts PATH` (`cpu_offload_moe_counts`) | `str \| None = None` | **new.** JSON `{layer_id: {expert_id: count}}`. Enables count mode. layer_id = transformer block index (as `extract_layer_index`, same as `--enable-return-routed-experts`), expert_id = global logical expert id **[DEFAULT]** |
| `--cpu-offload-gb X` | existing | in count mode: GiB of expert weights (coldest first) kept in Grace memory, per GPU **[DEFAULT]** |
| `--cpu-offload-moe-policy global\|per-layer` | `"global"` | **new.** global = hottest (layer,expert) pairs on GPU; per-layer = same k in every layer |
| `--cpu-offload-params` | existing | optional: restrict which per-expert tensors are placed (e.g. `experts.w13_weight`) |
| `VLLM_MOE_OFFLOAD_MEMORY=auto\|numa` | env, `auto` | debug override of the memory mechanism (vLLM puts debug knobs in `envs.py`) |
- Budget → count: `expert_bytes` = Σ slab bytes of the placed tensors of one expert (after TP sharding);
  `n_cpu = ceil(X GiB / expert_bytes)`, `n_gpu = max(0, pairs − n_cpu)`; per-layer: `k = n_gpu // L`. Oracle:
  `plan_placement.py --gpu-experts n_gpu [--policy per-layer] --num-experts E`.
- numa rounding is a named constant `GPU_UP` (straddling page → HBM), not an option: KV cache is sized from
  memory measured after load, so ≤ (boundaries × 64 KiB) extra HBM is absorbed; every hot expert is fully in HBM.
- Validation: `cpu_offload_moe_counts` requires `cpu_offload_gb > 0` and backend `auto|uva`; error otherwise.

### D3. Placement selection — new pure module `vllm/model_executor/offloader/moe_placement.py`
- `parse_counts(path) -> dict[int, dict[int, float]]`: strict; errors name the key: non-object, non-int key,
  negative / non-finite count, empty file.
- `select_gpu_experts(counts, num_experts, n_gpu, policy) -> dict[layer, frozenset[expert]]`: vendored
  `plan_placement.py`; missing experts = 0; tie-break (-count, layer, expert).
- `page_aligned_runs(gpu_mask, slab_bytes, page) -> list[(begin, end, is_gpu)]`: backends.md §3 algorithm, GPU_UP,
  contiguous/covering/aligned by construction; returns requested vs effective GPU bytes.
- Computed lazily at the first `RoutedExperts` seen (needs E and slab sizes), once per rank. Layers = the file's
  layers. Every later MoE layer must be in the file (error naming the id, both conventions explained) and have the
  same E / slab sizes (heterogeneous MoE layers → error in v1). `post_init`: every file layer must have been seen
  (catches block-index vs MoE-index off-by-N); expert ids ≥ E → error at parse/plan.
- EP: each rank plans over its **local** slots (slot → global id via `expert_map`), with its own budget;
  fused shared-expert slots always GPU, outside the budget.

### D4. Which tensors are placed
- Per-expert params of `RoutedExperts` whose leading dim is E and whose slab ≥ page size (64 KiB):
  w13/w2 weights (BF16, FP8). Scales, zero points, biases (slab < page) stay in HBM — logged.
- Non-expert params are never offloaded in count mode (budget is experts only).

### D5. Quantization / kernel support (Ground rule 3) **[DEFAULT]**
- Supported v1: unquantized BF16 with FLASHINFER_CUTEDSL (SM90 default) or TRITON; FP8 block with TRITON.
- Generic guard in `post_init` for every placed tensor: still the same storage (`data_ptr`), `shape[0] == E`,
  `stride(0)*itemsize == slab`, and the (quant method, backend) pair is in the supported list. Otherwise **startup
  error** naming layer, param, method, backend and how to proceed (`--moe-backend triton`, or drop the counts file).
  No silent fallback to all-HBM. MXFP4, Humming/Marlin, MoonEP, DeepGEMM → error in v1.
- Risk to verify in RT3: CuTe-DSL/CUTLASS kernels using TMA on system (ATS) memory. If they can't, count mode
  will require `--moe-backend triton` with a clear startup error (no silent default change).

### D6. Memory backend
- `auto` → **numa** (this machine: NUMA mode, HBM node 1, Grace node 0, ATS). GPU node = the CPU-less node
  holding this device's HBM, CPU node = `CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID`; both detected, never assumed.
- If numa is not viable (CDMM, no ATS) → **startup error** in v1 naming the check that failed. `egm` (needed for
  CDMM machines, 2 MiB granularity) and `uvm` are **deferred** **[DEFAULT]**: this node does not need them and
  each is a second native path to maintain.
- Native op (host-only C++, `csrc/numa_placement.cpp`, torch stable ABI, registered next to
  `get_cuda_view_from_cpu_tensor`; raw `syscall` for mbind/move_pages → no libnuma link dependency):
  1. `alloc_numa_placed(sizes, dtype, run_ends, run_nodes) -> Tensor(cuda)`: mmap → `MADV_NOHUGEPAGE` (THP is
     `always`, 512 MiB pages) → assert aligned/contiguous/covering → `mbind(MPOL_BIND, MPOL_MF_STRICT|MOVE)` each run
     → `MADV_POPULATE_WRITE` (ENOMEM reported, not an OOM kill later) → `from_blob` CUDA with a deleter that
     `munmap`s and decrements the live-bytes counter (single owner, single release path).
  2. `numa_page_nodes(tensor) -> Tensor[int32]`: `move_pages(…, NULL, status)` over every page.
  3. `numa_placed_live_bytes() -> int`.
  Every syscall checked with `STD_TORCH_CHECK`, message = call, addr, len, node, errno name + strerror.

- **D6' (ADOPTED after RT2): no native op.** The user does not want a build. The same steps in pure
  Python: ctypes syscalls (`mmap`, `madvise`, `mbind`, `move_pages`; vLLM already uses ctypes for cumem/pynccl) and a
  DLPack capsule (kDLCUDA) wrapped by `torch.utils.dlpack.from_dlpack`, whose deleter `munmap`s. Change becomes
  Python-only; no `csrc/`, `CMakeLists.txt` or `torch_bindings.cpp` edits. Probe: `moe_offload/gh200/step2_probe.py`.

### D7. Load-time HBM peak (Ground rule 2)
Layer is built on the GPU (as UVA today), then each placed tensor is replaced before the next layer is built and
before weights are read: peak ≈ GPU-resident experts + one layer + caching-allocator reuse. Weight loaders then
`copy_` into the placed tensor (H2D into ATS memory — verify in RT3).

### D8. Feature compatibility (Ground rule 4) — **no default changes**
| Feature (default) | Status with count mode |
|---|---|
| Options absent | byte-for-byte unchanged |
| CUDA graphs / torch.compile (on) | compatible: pointers stable; `compile_factors` already hashes all offload fields |
| KV-cache sizing (on) | expected compatible: HBM pages on node 1 should show in `cudaMemGetInfo`; **verify in RT3** |
| Prefix caching, chunked prefill (on) | unaffected |
| Default MoE backend on SM90 (CuTe-DSL) | supported; if RT3 shows it can't read ATS memory → startup error asking for `--moe-backend triton` |
| EPLB (off) | incompatible: startup error (moves experts between slots) |
| Sleep mode (off) | incompatible: startup error (cumem pool does not own these tensors) |
| PP > 1 | startup error in v1 (plan needs per-stage layer set); TP, EP, DP supported per rank |
| Spec decode with MoE draft/MTP (off) | its MoE layers are placed only if the file has their block ids, else startup error |
| Weight reload / RL refit | loaders write in place → expected compatible, untested |
| Non-CUDA platforms | startup error |

### D9. Errors, logging, leaks (Ground rule 5)
- Errors: Python `ValueError`/`RuntimeError` with offending path/key/layer; native `STD_TORCH_CHECK`.
- Startup log (once per rank): per layer GPU/CPU experts + GiB; weighted GPU hit rate; per tensor backend + reason;
  page size, rounding rule, boundaries rounded, effective − requested GPU bytes; residency check result
  (device pages off GPU node, host pages off CPU node — non-zero → error).
- Live-bytes counter: logged at `set_offloader(None)`; unit test allocates/frees in a loop and asserts 0.

### D10. Tests (Ground rule 6, `tests/AGENTS.md`)
- CPU-only: extend `tests/model_executor/offloader/` with `test_moe_placement.py`: parser errors, selection vs
  `plan_placement.py` on a synthetic file (both policies, ties), `page_aligned_runs` with slabs not page multiples,
  run < page, page 4 KiB and 64 KiB.
- GH200: op test (placed tensor, CPU write, GPU read, page nodes, leak loop, compute-sanitizer) and an `LLM`
  logprob comparison offload on/off with a small MoE.

### D11. Non-goals v1
Runtime re-placement, HBM prefetch/caching of hot experts, online profiling, egm/uvm, PP, EPLB.

### Files touched (expected)
`vllm/config/offload.py`, `vllm/engine/arg_utils.py`, `vllm/envs.py`, `vllm/config/vllm.py` (EPLB/sleep/PP
rejection), `vllm/model_executor/offloader/uva.py`, **new** `vllm/model_executor/offloader/moe_placement.py`,
**new** `csrc/numa_placement.cpp`, `csrc/ops.h`, `csrc/torch_bindings.cpp`, `CMakeLists.txt`, `vllm/_custom_ops.py`
(if ops are wrapped there), tests. Core files: none.

### Pre-existing issue found (report separately, not fixed here)
`device_loading_context` decides "UVA param was replaced" from the `_vllm_is_uva_offloaded` attribute on the
Parameter, but `replace_parameter` keeps the Parameter object and rebinds `.data`, so the marker survives a rebind
and the re-offload never runs → a repacked, grown UVA tensor silently stays in HBM.

## Phase 4 — Implementation (as built; supersedes D2/D5/D6/D9 where different)

User decisions (2026-12-07): support MXFP4 and int4 too; reuse `--cpu-offload-gb`; block-index layer ids +
global expert ids; Qwen3-30B-A3B BF16 for tests; no native build (D6' pure Python).

- Options: `--cpu-offload-moe-counts PATH`, `--cpu-offload-moe-policy global|per-layer` (UVAOffloadConfig);
  budget `--cpu-offload-gb`. No env knob (only `numa` exists; `auto` would equal it). Rounding: fixed GPU_UP.
- **Quant support is generic, not per method** (D5 replaced): every method installs post-processed weights through
  `replace_parameter`, which keeps the placed storage when the result fits (copy-in). Two hooks keep placement:
  1. `replace_parameter` rebind branch → `numa_memory.place_like`: a grown result (Humming/TRTLLM padding) gets a
     placed copy with the same expert placement instead of plain HBM.
  2. `UVAOffloader.post_init` → `MoeExpertOffload.finalize` → `numa_memory.rebind`: if a same-size repack changed the
     per-expert slab (in-place copy-in), `mbind(MPOL_MF_MOVE)` re-binds pages to the new expert boundaries.
  Then a page-residency check over every placed tensor. Anything else (a kernel weight not in placed memory, a
  non-expert-major replacement such as MoonEP) → startup error naming layer, param, method.
  Open risk per method: kernels whose weight layout is not expert-major after repack (MXFP4 swizzle) are caught by
  the checks; kernels that cannot read ATS memory (TMA?) are only caught by the e2e output comparison.
- Files: new `vllm/model_executor/offloader/{moe_placement.py (pure), numa_memory.py (ctypes mmap/mbind/move_pages
  + DLPack), moe_expert_offload.py (planner/placer/verifier)}`; changed `config/offload.py`, `config/vllm.py`
  (`_verify_moe_expert_offload_compat`: PP>1, EPLB, sleep mode, non-CUDA), `engine/arg_utils.py`,
  `offloader/base.py`, `offloader/uva.py`, `model_executor/utils.py` (replace_parameter hook); tests
  `tests/model_executor/offloader/test_moe_placement.py`, `tests/test_config.py`. No csrc, no core files.
- Placement happens per decoder layer right after construction (`_maybe_offload_to_cpu`), before loading;
  placed memory is zero-filled by `MADV_POPULATE_WRITE` (ENOMEM surfaced at load).
- Leak accounting: `numa_memory.live_bytes()`; single release path = DLPack deleter (munmap). Not logged at
  shutdown (tensors may outlive `set_offloader(None)`); checked by the GH200 unit test's alloc/free loop instead.
- Local verification (x86, no GPU, python 3.9 + postponed annotations): `test_moe_placement.py` 25 passed;
  selection == `plan_placement.py` on a 48×128 synthetic file for both policies × 7 budgets (0 mismatches);
  ruff format/check clean on all changed files. `tests/test_config.py` addition not run locally (needs vLLM).
- GH200 scripts: `step3.sh` = `step3_unit_test.py` (module alone, by path) + e2e (`e2e_run.py` off / on /
  whole-tensor UVA / shifted-counts negative, `e2e_compare.py` vs `plan_placement.py`). Counts are
  **SYNTHETIC** (`make_synthetic_counts.py`): functional testing only.

## Repo rules that apply (AGENTS.md)
- Keep the design minimal, extend existing mechanisms; no new code in core files (`v1/worker/gpu/model_runner.py`
  etc.). The draft design touches none: `create_offloader` is already called there.
- Agree substantial changes with the user before editing; use `uv` / `.venv/bin/python`; `pre-commit run`.
- Read `csrc/AGENTS.md` before adding the native allocator; `tests/AGENTS.md` before adding tests.

## Open questions for the user
1. ~~Code sync / install~~ → shared FS; source build (RT2).
2. Target model(s) and quantization → [DEFAULT] BF16 + FP8-block (D5).
3. Count-file numbering → [DEFAULT] block index + global logical expert id (D2).
4. Budget → [DEFAULT] reuse `--cpu-offload-gb` (D2).
5. ~~Driver mode~~ → NUMA mode.
6. EPLB / sleep mode → [DEFAULT] startup error (D8).
7. egm/uvm deferred (D6) — OK?
8. Test model for RT3+ (proposal: Qwen3-30B-A3B BF16, fits in HBM so on/off is comparable)?

## Round trips log
- RT1 done: `step1_env_check.sh` → `results/step1.txt`
- RT3 run 1 (2026-12-08, `results/step3.txt`): unit test 19 PASS (node detection 1/0; residency 0 misplaced for
  bf16 3 MiB and uint8 8,294,400 B slabs; H2D, GPU→placed and placed→GPU copies exact; matmul per expert exact;
  rebind 6 runs, 0 misplaced; place_like grown/no-op/reject; live bytes 0), then **illegal memory access in the
  leak loop**: `t.fill_(1); del t` unmapped the range while the kernel still wrote it via ATS. Bug class:
  release not ordered after queued GPU work; instances: the deleter (teardown) and `place_like` replacing a
  placed weight still read by queued conversion kernels. Fix (uncommitted): the deleter queues the mapping,
  synchronizes the device, then `munmap`s; during CUDA graph capture it defers to the next `alloc_placed`.
  E2E skipped: `vllm._C` missing → user rebuilding (`step2_build.sh`), then rerun `step3.sh`.
- RT2-build (2026-12-08, `results/step2_build.txt`): `pip install -e .` **failed** (`ninja: build stopped:
  subcommand failed`, last built units were `_vllm_fa3_C` instantiations); the compiler error itself was lost
  because the script kept only `tail -n 200`. Script bugs found: (1) output truncation; (2) smoke/e2e checks
  imported `vllm._C`, which on CUDA does not exist — the module is `vllm._C_stable_libtorch`
  (`setup.py:1637-1640`, `vllm/platforms/cuda.py:23`). Replaced by `step2b_build.sh`: vLLM's incremental CMake
  workflow (persistent `cmake-build-release/`, gitignored), `-k 0`, full log + extracted errors, per-extension
  install so a failing optional extension does not block the rest; `step3.sh` checks `_C_stable_libtorch`.
- RT2b (2026-12-08, `results/step2b_build.txt`): pip deps OK (installed flashinfer-python 0.7.6.post1,
  humming-kernels 0.1.20, compressed-tensors 0.20.1, …; harmless `datasets` vs huggingface-hub 2.6.0 warning).
  Build 1006 s; **only failure: optional DeepGEMM** (`deepgemm_C`): its sources use `torch::stable` ops
  (`bitwise_and`, `permute`, `index_select`, `TORCH_VERSION_2_14_0`) missing from the container's NGC torch
  2.14.0a0 → no `_deep_gemm_C.so`. Not used by BF16 Qwen3-30B-A3B; FP8-block tests must avoid the DeepGEMM
  backend. All other extensions built and installed (`_C_stable_libtorch`, `_moe_C_stable_libtorch`, FA2/FA3,
  FlashMLA, …). Smoke: UVA view op OK, `from vllm import LLM` OK, `SMOKE_EXIT=0`. → rerun `step3.sh`.
- RT2 done (2026-12-07): `step2_probe.sh` → `results/step2_probe.txt`, **all pass**: DLPack wrap accepted
  (`cuda:0`, bf16 (8,2048,768)); CPU→placed `copy_` exact; GPU read/write/matmul exact; 384 pages, misplaced=0;
  `cudaMemGetInfo` free dropped by exactly the 9437184 B bound to node 1 (→ KV sizing sees HBM-bound pages);
  munmap deleter ran, 0 live; GPU read BW node 1 (HBM) 3668 GB/s, node 0 (Grace via C2C) 370 GB/s (≈9.9×).
  → **D6' adopted: pure-Python allocator, no csrc changes, no build for our change.**
  Note: `vllm` is not importable in that python env (`No module named 'vllm'` outside the repo root; step1 showed
  the checkout has no `_C`). E2E runs need a vLLM `_C` for this commit (user's own setup, or
  `VLLM_USE_PRECOMPILED=1` editable install, which downloads it and compiles nothing).
- RT3 run 2 (2026-12-08, `results/step3_run2.txt`): unit ALL PASS (deferred-unmap fix confirmed). e2e Qwen3-30B-A3B
  BF16, GB=27, synthetic counts, default MoE backend (FlashInfer CuTe-DSL, reads ATS memory fine):
  off vs on greedy texts identical, perplexity 4.926954 both, every logprob delta 0; placement equals
  `plan_placement.py` in all 48 layers; residency verified; shifted counts rejected. KV cache 20.2 → 47.1 GiB.
  **Found:** the whole-tensor baseline's filter `experts.w13_weight` matched nothing (real path
  `….mlp.experts.routed_experts.w13_weight`), so it never offloaded (`*_nomatch.*`). **Bug in our code:** the MoE
  path matched `--cpu-offload-params` against `<layer_name>.<param>`, not the module path the UVA path uses →
  `place(module, prefix)` now matches the real path. `step3.sh`: `RUNS`, `SKIP_UNIT`, `on_w13` check.
- RT3 run 3 (2026-12-08, `results/step3.txt`; `RUNS="on uva_whole_tensor on_w13"`): ALL PASS, unchanged `on`
  results; `on_w13` placed `w13_weight` only (1536 of 6144 pairs on GPU, 9 GiB GPU / 27 GiB CPU).
  Decode tok/s, same 27 GiB budget, identical perplexity in all four:

  | run | bs1 | bs32 | KV tokens |
  |---|---|---|---|
  | off (all HBM) | 248.5 | 2476.5 | 220,160 |
  | on (MoE offload, per expert) | 123.2 | 656.1 | 514,048 |
  | uva_whole_tensor (layers 0..~23 experts on Grace) | 116.9 | 600.5 | 508,928 |
  | on_w13 (w13 per expert, w2 all HBM) | 115.2 | 617.7 | 515,072 |

  MoE offload is only +5 % (bs1) / +9 % (bs32) over whole-tensor here: expected, because the counts are
  **synthetic** and unrelated to the real routing of these prompts, so the true GPU hit rate is ≈ the GPU expert
  fraction (0.5), the same bytes per token cross C2C as with whole-tensor offload. The logged 0.8836 is the
  synthetic file's own hit rate. Next: real counts from `--enable-return-routed-experts` on a calibration set.
- RT4 (2026-12-08, `results/step4.txt`, `collect_counts.log`): real counts from `--enable-return-routed-experts`.
  Routing is skewed: top 25/50/75 % of experts per layer take 66/90/98 % of docs traffic. A placement
  calibrated on half of `docs/` transfers to the held-out half almost exactly (GPU hit rate at 50 % of experts
  on GPU: calib 0.909, eval 0.906), but **not** to the timing prompts of `e2e_run.py` (4 short generic prompts,
  128 tokens with ignore_eos): 0.497, i.e. no better than random — a domain mismatch. Per-layer ≈ global.
  Decode tok/s at 27 GiB on Grace, all with identical texts and perplexity 4.926954:

  | run | hit rate on timed prompts | bs1 | bs32 |
  |---|---|---|---|
  | off (all HBM) | 1 | 248.5 | 2476.5 |
  | uva_whole_tensor | (0.5 of bytes) | 116.9 | 600.5 |
  | real_global (calib counts) | 0.497 | 126.1 | 680.1 |
  | real_perlayer (calib counts) | 0.495 | 130.5 | 676.6 |
  | real_oracle (counts of the timed prompts) | 0.861 | 171.2 | 1129.0 |

  With matching counts, per-expert placement is +46 % (bs1) / +88 % (bs32) over whole-tensor UVA at the same
  HBM budget; with mismatched counts it degrades to whole-tensor speed, never below. The oracle is in-sample
  (upper bound). Next: time on held-out in-domain prompts (docs eval chunks) to measure the realistic gain.
- RT5 (2026-12-08, `results/step5.txt`): decode timed on 32 **held-out** docs chunks (odd chunks, never in
  `counts_calib.json`; expected hit rate ≈ 0.906 from RT4), 27 GiB on Grace, perplexity identical:

  | run | bs1 | bs32 |
  |---|---|---|
  | off (all HBM) | 241.2 | 1945.3 |
  | uva_whole_tensor | 110.2 | 495.1 |
  | MoE offload, calib counts, global | 196.8 | 989.4 |

  **Realistic gain: +79 % (bs1) / +100 % (bs32) over whole-tensor UVA at the same HBM budget**; bs1 keeps 82 %
  of all-HBM speed with half the expert bytes in Grace memory, while the KV cache grows 20 → 47 GiB.
- RT6 (2026-12-08, `results/step6.txt`): quantized models, counts from the user's transformers router logs
  (`~/master-research/moe_measurement`, mounted at `/workspace/master-research/moe_measurement`).
  - **GPTQ-Int4** (Qwen3-30B-A3B, Humming MoE, GB=6): works. Placement = oracle, residency OK, greedy texts equal
    in off/moe/uva. Decode bs1 off 235.4 / moe 223.1 / uva 183.2; bs32 4496 / 2599 / 1929. Perplexity differs
    slightly in *both* offload modes (off 5.146413, moe 5.146897, uva 5.143466): suspected nondeterministic kernel,
    checked in RT6b with a second `off` run.
  - **FP8 block** (Qwen3-30B-A3B-Thinking-FP8, GB=13): placement OK, then the default SM90 block-FP8 MoE backend
    (Triton; DeepGEMM is not built) fails at the first forward: `Pointer argument cannot be accessed from Triton
    (cpu tensor?)`. Triton's launcher validates pointers with `cuPointerGetAttribute`; plain mmap memory is unknown
    to the driver (pinned whole-tensor UVA memory is known, so `uva` works: bs1 167 / bs32 1111 vs off 267 / 3651).
    The BF16 runs used FlashInfer CuTe-DSL, which does no such check. **Design gap in D6' (mmap allocator) for
    Triton kernels.** Candidates (RT6b): cudaHostRegister the placed range (risk: pinning may migrate pages off a
    ZONE_MOVABLE HBM node), a non-Triton backend, or the VMM API (cuMemCreate HOST_NUMA/device + cuMemMap, 2 MiB
    granularity) so the driver knows the range.
  - **MXFP4** (gpt-oss-20b): fails with offload **off** too: `triton_kernels` `hopper_value` layout assertion in
    `_swizzle_mxfp4` during weight processing — environment / kernel-package issue, not offload.
- RT6b (2026-12-08, `results/step6b.txt`): probe — every node has a Movable zone; Triton rejects unregistered
  placed memory (`cuPointerGetAttribute` = CUDA_ERROR_INVALID_VALUE); after `cudaHostRegister` the driver knows
  it, Triton reads it exactly, matmul exact, **0 of 384 pages moved by pinning**. After `cudaHostUnregister`, 31
  pages failed the residency check, and FP8 + FlashInfer CUTLASS failed at load with one page at status -2
  (ENOENT, not present): unpinned pages get unmapped for a while (NUMA balancing / compaction), which also means
  GPU ATS faults on them. FlashInfer CUTLASS FP8 (off) is slower than Triton and numerically different (bs1 180
  vs 267) → not a workaround. GPTQ `off` twice: ppl 5.146413 vs 5.149918 → Humming int4 MoE is
  nondeterministic; RT6 GPTQ ppl differences are not offload.
  **D12 (adopted): pin placed mappings.** `numa_memory.pin(t)` = `cudaHostRegister` of the whole mapping, called
  by `finalize()` after the last `rebind` and before the residency check (pinned pages cannot move, so `rebind`
  asserts unpinned); the deleter path unregisters before `munmap`. Unit test checks Triton reads and residency
  after pinning and frees pinned mappings in the leak loop. → `step6c.sh`.
- RT6c (2026-12-08, `results/step6c.txt`), pinned placed memory:
  - FP8 block (Triton MoE) **now works**: off vs moe texts and perplexity identical (4.137862), placement = oracle.
    Decode bs1 off 266.6 / moe 217.2 / whole-tensor uva 167.0; bs32 3650.6 / 1469.3 / 1110.6 (+30 % / +32 % over uva).
  - BF16 `on` (synthetic counts) identical results; speed with pinning bs1 129.2 / bs32 692.5 vs unpinned
    123.2 / 656.1 (+5 %). GPTQ moe bs1 228.1 / bs32 2641.8 vs unpinned 223.1 / 2599.0.
  - The `FAIL page-residency check` lines are a script bug (the log text changed to "all pages pinned and
    verified"); fixed in `e2e_compare.py`. The in-process check after pinning passed in all three loads.
  - **Unit test FAIL**: on the 2nd tensor (uint8, 8 x 8.3 MB), 17 pages of GPU-placed expert 0 were on node 0
    after `pin`. Suspected: long-term pinning migrates pages out of ZONE_MOVABLE, and the target zone may be on the
    other node. A silent HBM→Grace move would only cost speed (the load-time check catches it at startup), but it
    must be understood → `step6d_probe.py` (zone layout, free-page deltas and residency around pinning).
- RT6d (2026-12-08, `results/step6d.txt`): numa_balancing = 0; node 1 (HBM, 95 GiB) is entirely ZONE_MOVABLE (190
  blocks), node 0 Normal (+DMA). Pinning 2 GiB mappings placed all-GPU / all-CPU / mixed: **0 pages moved, no zone
  free-page change** → `cudaHostRegister` does not migrate placed pages; the earlier suspicion is wrong. The unit
  test (17 pages HBM→Grace after pin) and RT6b (31 after unregister) did CPU copies, D2D in/out and matmul before
  pinning → `step6e_probe.py` checks residency after each of those steps, repeated, to find the mover.
- RT6e (2026-12-08, `results/step6e.txt`): the mover is a **Triton read of pinned placed memory**: uint8 (8, 5760,
  1440) tensor, 8/10 iterations, always the same 17 GPU-node pages (from byte 7667712, tail of GPU expert 0) end on
  node 0; no other step (H2D, D2H, D2D, matmul, pin, idle) moves anything; bf16 tensor never. nvidia_uvm:
  `uvm_ats_mode=1`, `uvm_disable_sam_migration=N`, access-counter migration default (-1) → the UVM driver migrates
  system-allocated (mmap) pages on GPU access, ignoring mbind and the "pin". Runtime risk: hot GPU experts could
  drift to Grace during serving with no error. → `step6f_probe.py`: cuMemAdvise preferred location per run
  (+ accessed-by); fallback D13 = VMM allocator (cuMemCreate device / HOST_NUMA + cuMemMap).
- RT6f (2026-12-08, `results/step6f.txt`): `VmPin` stays 0 kB around `cudaHostRegister` → on this ATS system it
  registers, it does not pin. Moves reproduce 10/10 (27-30 pages, starting at GPU/CPU boundary pages). cuMemAdvise
  SET_PREFERRED_LOCATION per run (device 0 for HBM runs — HOST_NUMA 1 is rejected, CUDA_ERROR_INVALID_VALUE — and
  HOST_NUMA 0 for CPU runs), with or without SET_ACCESSED_BY, changes nothing. **Conclusion: an mmap/mbind
  allocator cannot guarantee placement under UVM SAM migration (`uvm_disable_sam_migration=N`).**
  **D13 (proposed): VMM allocator** — per run one `cuMemCreate` (DEVICE 0 / HOST_NUMA cpu node), mapped back to
  back into one `cuMemAddressReserve` range, `cuMemSetAccess` RW for the device; CUDA-owned, not migrated, known to
  Triton. Granularity replaces PAGE_SIZE in `page_aligned_runs`; location verified by allocation properties.
  Feasibility: `step7_vmm_probe.py`.
- RT7 probe (2026-12-08, `results/step7_vmm_probe.txt`): VMM feasible. Granularity 2 MiB for DEVICE 0 and
  HOST_NUMA 0; cudaMemGetInfo drops by exactly the GPU runs; allocation location per run as placed, unchanged
  after H2D/D2H/D2D, matmul and Triton reads (all exact). Its bandwidth numbers were launch-bound and its
  "memory returned" check ignored the caching allocator (probe bugs; fixed in the unit test).
  **D13 adopted, implemented**: `numa_memory.py` rewritten on `cuMemAddressReserve` + one `cuMemCreate` per run
  (DEVICE / HOST_NUMA nearest CPU node) + `cuMemMap` + `cuMemSetAccess`; `Placement(device, cpu_node)` replaces
  `NumaNodes` (no NUMA-mode driver requirement any more: GPU experts are plain device memory);
  `granularity(placement)` replaces PAGE_SIZE in `page_aligned_runs`; `residency` reads each run's allocation
  properties back from the driver; `rebind`/`pin` removed, `relocate(t)` returns a placed copy if an in-place
  repack shifted experts across runs (finalize rebinds `.data`); release = unmap + release + address free, still
  deferred past CUDA-graph capture. Unit test adds GPU-memory accounting and a read-bandwidth check (GPU experts at
  HBM speed, CPU experts well below). → `step7.sh` (unit test, FP8/BF16/GPTQ e2e, held-out docs timing).
- RT7 (2026-12-08, `results/step7.txt`), D13 VMM allocator: unit test ALL PASS and FP8/BF16 off-vs-on identical,
  placement = oracle — **but rejected**: (1) GPU reads of HOST_NUMA `cuMemCreate` memory are slow: copy 89 GB/s
  for CPU experts (HBM 1568-1601), vs ~370 GB/s through ATS for mmap memory (RT2); decode BF16 synthetic 45.3 / 180.3
  tok/s (mmap 129.2 / 692.5), held-out docs 113.0 / 302.5 (mmap 196.8 / 989.4), FP8 100.7 / 397.8 (slower than
  whole-tensor UVA). (2) 2 MiB granularity: experts < 2 MiB cannot be placed (FP8 `w2` 1.5 MiB stayed on GPU;
  GPTQ: no weight placeable → startup error). VMM source kept for reference: `moe_offload/gh200/numa_memory_vmm_D13.py.txt`.
- **D14 (adopted): mmap allocator with placement boundaries on UVM blocks.** Re-reading RT6e/f: every moved page
  was a GPU page inside a 2 MiB block that also held CPU pages (uint8 tensor: block [6291456, 8388608) holds
  GPU expert 0's tail and CPU expert 1's head = 31 GPU pages; observed 17-30; same at 24838144). UVM manages
  pageable memory in 2 MiB va_blocks and consolidates a mixed block. So: `GRANULARITY = max(PAGE_SIZE, 2 MiB)` is
  the rounding unit of `page_aligned_runs` (shared blocks go to the GPU), the mapping base is 2 MiB aligned
  (`_mmap_aligned`), mbind/move_pages stay per page; `register` (= cudaHostRegister, needed by Triton; it pins
  nothing on ATS) after the last `rebind`. Experts smaller than a block can still be placed (blocks mixing GPU
  and CPU experts go to the GPU, costing budget accuracy). `e2e_run.py` now re-checks every placed page **after
  serving** (`placed_pages_after_serving`). → `step8.sh`.
- RT8 (2026-12-08, `results/step8.txt`), D14: **0 misplaced pages after serving** in every e2e run (FP8 442368,
  BF16 884736, GPTQ 221184, docs 884736 pages); unit test: residency 0 after 10x Triton reads on both tensors.
  Off-vs-on identical for FP8 (4.137862) and BF16 (4.926954); GPTQ texts identical (ppl nondeterministic, RT6b).
  Decode bs1 / bs32: BF16 held-out docs 204.5 / 1080.8 (RT5 mmap 196.8 / 989.4; whole-tensor 110.2 / 495.1 →
  +86 % / +118 %); BF16 synthetic 135.0 / 746.1; FP8 231.8 / 1904.1; GPTQ 233.0 / 4072.8.
  **Cost of 2 MiB blocks**: experts < 2 MiB share blocks, mixed blocks go to the GPU → FP8 offloads 9.16 of 13 GiB
  requested (w2 1.5 MiB), GPTQ 2.03 of 6 GiB (0.75-1.5 MiB experts); their speedups are at a smaller offload than
  the whole-tensor baseline. Fix candidate (D15): physical expert order per layer so GPU experts are contiguous
  (permute slots via expert_map), making the budget exact for any expert size.
  Unit-test FAILs were test bugs: copy_ of pageable memory runs on the copy engine at ~380 GB/s whatever node
  (now a kernel read); cudaMemGetInfo lags freed HBM-node pages (now informational).
- RT9 (2026-12-08, `results/step9.txt`): **Qwen3.5-122B-A10B-FP8** (118 GiB, does not fit in HBM), GB=60,
  `language_model_only`, `max_num_seqs` 128 (hybrid model: one Mamba cache block per sequence, 380 fit).
  Counts on 128 docs chunks collected under whole-tensor offload: top 25/50/75 % experts take 64/84/95 % of
  traffic; calibration → held-out docs hit rate 0.852 at 50 % GPU (generic e2e prompts 0.556). No fused
  shared-expert slot (12288 = 48 x 256 pairs, no ids >= 256).
  Reference = whole-tensor UVA at the same budget. MoE offload vs UVA: greedy texts identical, perplexity
  2.678066 both (every logprob delta 0), placement = oracle in all 48 layers, 1769472 placed pages, 0 misplaced
  after serving. Decode on held-out docs prompts: **bs1 121.4 vs 83.1 (+46 %), bs32 470.9 vs 250.9 (+88 %)**.
  Not exactly equal budgets: block rounding (w2 = 3 MiB) keeps +3.05 GB more on the GPU (57.16 GiB on Grace vs
  60.01), so MoE offload's KV cache is smaller (134,050 vs 154,530 tokens). An exact comparison would set
  GB ≈ 63 for MoE offload.
- RT10 (2026-12-08, `results/step10.txt`): **MXFP4, gpt-oss-20b** (triton_kernels `matmul_ogs`), GB=5.
  - triton_kernels: the container's site-packages copy fails with offload off
    (`HopperMXValueLayout` asserts `mx_axis in [-1, -2]`; this vLLM expects the (class, kwargs)
    API). `pip install --no-deps --target tk/v3.6.0` of triton tag v3.6.0 (with the container's
    triton 3.8.0) passes a GPU `_swizzle_mxfp4` and runs gpt-oss; vLLM infers API "3.6".
  - **No offload code change needed.** This vLLM installs the swizzled weights and scales with
    `store_params_in_triton` → `replace_parameter`, and the triton_kernels tensors share the
    param storage, so `place_like` (D5) keeps the placement; swizzle is same-size and expert-major
    (0 runs re-bound). Placed: w13/w2 weights and their scales (13,219,200 B per expert).
  - Off vs MoE offload: greedy texts identical, ppl 4.911103 both (every logprob delta 0),
    placement = oracle in all 24 layers, 0 of 160,512 placed pages misplaced after serving.
    4.06 GiB on Grace of 5 requested (2 MiB blocks: scales are 0.25-0.5 MiB slabs; +1.15 GB GPU);
    KV cache 1,354,918 → 1,443,824 tokens.
  - Decode (router-log counts, generic prompts; hit 0.7535 on the log corpus): off 318.7 / 5102.7,
    MoE 282.3 / 2855.6 tok/s (bs1 / bs32). Docs counts (top 50 % experts take 79 % of traffic,
    calib → eval hit 0.793), held-out docs: bs1 off 307.9, MoE 278.7. The docs bs32 numbers
    (off 1530.2, MoE 1220.3, uva 3441.5) are not trustworthy: off and uva are effectively the same
    config (below) yet differ 2.2×; likely Triton JIT for new shapes inside the timed region
    (warm-up uses short prompts), cached for later processes.
  - **Whole-tensor UVA baseline is a no-op for MXFP4**: "Total CPU offloaded 5.12" at
    construction, but "Model loading took 13.22 GiB" = off, Grace pages unchanged, speed = off.
    The swizzle rebinds the UVA params to new GPU tensors and `device_loading_context` does not
    re-offload them (the marker bug noted in Phase 3, "Pre-existing issue"). No valid UVA
    baseline for MXFP4 at this base.
