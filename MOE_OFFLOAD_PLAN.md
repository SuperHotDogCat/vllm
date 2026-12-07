# MoE expert offload on GH200 — vLLM

## Arguments
- target: `vllm` (software name) → cloned https://github.com/vllm-project/vllm (shallow)
- `--interactive`: on. The agent cannot reach the GH200; the user runs `moe_offload/gh200/*.sh` and pastes `moe_offload/gh200/results/*.txt`.

## Phase 0 — Target
- Commit: `b338d2085f78c39e0085b80daf79ba70f7021fc0` (2026-12-06, "[ROCm][Perf][Qwen4Exp] Add tuned FP8 MoE config for gfx1151 (#72143)")
- Working branch: `moe-offload-gh200` (nothing committed yet)
- Repo rules: `AGENTS.md` (no bolted-on features, minimal code in core files such as `v1/worker/gpu/model_runner.py`, no CPU/GPU sync on the steady-state path, use `uv`/`.venv`, `pre-commit`).
- Sync to GH200: **shared filesystem** (the GH200 node sees this directory).

## User answers (round 0, 2026-12-07)
- vLLM install on GH200: **full source build is OK** → the placement helper may be a C++ op in `csrc/` with a real `from_blob` deleter (preferred for Ground rule 5); a pure-Python ctypes path is still probed in round 1 as a fallback.
- Formats to support in v1: **BF16/FP16, FP8 (block + per-tensor), MXFP4 (gpt-oss), GPTQ/AWQ int4 (Marlin/Humming)** — all four. Each repack path that changes shape needs a hook (Phase 3).
- Count data: **none yet** → generate a clearly-marked synthetic file for functional tests, and provide a collection script based on `--enable-return-routed-experts`. Convention proposed: absolute decoder block index + global expert id (user did not object; re-confirm once real data exists).

## Phase 1 — Environment [GH200]
- Script: `moe_offload/gh200/step1_env_check.sh` (bundled `gh200_env_check.sh` + vLLM install facts + `probe_placement.py`).
- `probe_placement.py` tests, from Python only (ctypes + DLPack): numa backend (mmap/MADV_NOHUGEPAGE/mbind/move_pages, GPU checksum, `cudaMemGetInfo` delta, per-node GPU read bandwidth, residency after GPU access) and egm backend (cuMemCreate DEVICE/HOST_NUMA in one VA range).
- Results (round 1, `results/step1.txt`, host `gh1`, 2026-12-07):
  - 1× NVIDIA GH200 480GB, HBM 97871 MiB, driver 620.70.10, CUDA UMD 13.5, nvcc 13.1 (`cuda.h` has `HOST_NUMA` + `HOST_NUMA_ID`).
  - Kernel 5.14.0-741 (RHEL9 `+64k`) in an Ubuntu 24.04 userland; **page size 64 KiB**; **THP = always** (PMD huge page 512 MiB) → `MADV_NOHUGEPAGE` is mandatory; `numa_balancing=0`.
  - **`CoherentGPUMemoryMode: "numa"`**: node 0 = Grace (72 CPUs, 478 GiB), **node 1 = HBM (95 GiB, CPU-less)**, nodes 2–8 empty (MIG placeholders).
  - ATS: `pageableMemoryAccess=1`, `usesHostPageTables=1`; `hostNumaId=0`; `HOST_NUMA` VMM supported=1.
  - `uvm_perf_access_counter_migration_enable=-1` (driver default) → access-counter migration of host pages toward the GPU is possible: residency after warm-up must be checked.
  - Shared FS path on the GH200: `/workspace/moeoffloadexperimenttest/vllm1/vllm` (= `/home/c64088/moeoffloadexperimenttest/vllm1/vllm` here).
  - **Python env broken for this checkout**: `/usr/bin/python` 3.12, torch `2.10.0a0` source build at `/workspace/pytorch` fails to import (`undefined symbol: ompi_mpi_short_float` → built against a different OpenMPI than the one loaded); installed vLLM is an editable 0.17.1.dev at `/workspace/vllm`. This checkout requires **torch==2.14.0**. Probe did not run.
  - Backend verdict: `numa` viable (NUMA mode + HBM node + ATS) → preferred backend; `egm` available as fallback. Pending: probe results (migration after GPU access, `cudaMemGetInfo` accounting, bandwidth).

- Results (round 1b, `results/step1b.txt`, new container: NGC PyTorch `2.14.0a0+4fdf77b940.nv26.08`, CUDA 13.4, nvcc 13.4, triton 3.8.0 nv, cutlass-dsl 4.6.2, `/usr/bin/python` 3.12.3):
  - **numa probe passed**: 4×64 MiB runs mbind'ed 1/0/1/0 → `move_pages` residency exactly as requested (1024/1024 pages each), GPU checksum == CPU checksum through a DLPack CUDA tensor over the mmap pointer, **residency unchanged after GPU read+write**.
  - **`cudaMemGetInfo` counts HBM-node pages** (free dropped 126.6 MiB for 128 MiB on node 1) → vLLM's KV-cache sizing sees GPU-placed experts without changes.
  - GPU read bandwidth (64 MiB, rough): **HBM node 1941 GB/s, Grace node 359 GB/s** (numa); egm: DEVICE 2123 GB/s, **HOST_NUMA 89 GB/s**.
  - **egm probe passed** (granularity 2 MiB both sides, `cudaMemGetInfo` delta exactly 128 MiB), but host-side bandwidth is 4× lower than the numa backend's in this test.
  - Verdict: **`numa` is the backend on gh1**; `egm` is a functional fallback only.

## Phase 2 — Recon (paths relative to the commit above)

1. **MoE layer / tensors.** `RoutedExperts` (`vllm/model_executor/layers/fused_moe/routed_experts.py:81`) owns the expert params; `quant_method.create_weights(layer=self, ...)` at `routed_experts.py:240`. Unquantized: `UnquantizedFusedMoEMethod.create_weights` (`unquantized_fused_moe_method.py:62`) allocates `w13_weight (E_local, 2I, H)`, `w2_weight (E_local, H, I)`, optional `w13_bias (E,2I)`, `w2_bias (E,H)` with `torch.empty` on the default device (set by the loader's `torch.device` context). E leads → one contiguous slab per expert.
2. **Ids.** `layer_name` is the module prefix (`model.layers.N.mlp.experts`); `extract_layer_index` (`models/utils.py:1254`) gives the absolute decoder-block index N. The routed-experts capturer (`routed_experts_capturer.py:46`, `--enable-return-routed-experts`) numbers layers by absolute block index (`get_total_num_hidden_layers`) and experts by global logical id. Proposed count-file convention: **layer = absolute decoder block index, expert = global logical expert id** (same as the capturer). EP local↔global via `expert_map_manager.map_global_to_local` (`routed_experts.py:371`). **Pending: confirm with user's count data.**
3. **Allocation point / load path.** Model built under `torch.device(target)`; layers created lazily one by one inside `make_layers` (`models/utils.py:975`) which passes them through `get_offloader().wrap_modules(...)` *before weights are loaded*. Checkpoint shards are then copied into the params by `RoutedExperts.weight_loader` (`_load_w13`/`_load_w2`, `routed_experts.py:577/628`), i.e. into whatever storage the param has.
4. **Kernel path.** On SM90 the unquantized oracle prefers `FLASHINFER_CUTEDSL`, then Triton (`oracle/unquantized.py:73-86`). Triton `fused_moe` takes plain pointers+strides and already has a host-resident mode (`fused_moe.py:1755 _weights_host_resident`, keyed on `_vllm_is_uva_offloaded`). Whether CuTe-DSL (likely TMA) can read ATS host memory is **unverified** → Phase 5 item 4.
5. **Post-load moves.** `process_weights_after_loading` (`model_loader/utils.py:141`) → quant method → `replace_parameter` (`model_executor/utils.py:179`): **copies into the existing storage when shape/stride/dtype/device match** (placement preserved), otherwise copies into own storage if smaller, else rebinds `.data` (placement lost). CuTe-DSL interleave and `.contiguous()` produce same-shape tensors → copied back in place (one transient full-layer GPU tensor). FlashInfer TRTLLM may pad (shape change). `device_loading_context` (`model_loader/utils.py:217`) moves `cpu` params to GPU and re-offloads UVA params that were replaced — the existing "repack lost the placement" fix.
6. **Quant methods that reallocate** (Ground rule 3): every method goes through `replace_parameter`; those whose kernel format changes shape/dtype (Humming `convert_to_humming_moe_kernel_format` padding, Marlin repack, MXFP4/NVFP4 swizzles, FlashInfer TRTLLM padding, MoonEP layout) lose placement. Design: detect generically after `process_weights_after_loading` (param storage no longer inside the placed range) and fail loudly. **Pending: which formats the user needs.**
7. **Existing offload / archetype.** `OffloadConfig` (`vllm/config/offload.py`): `--offload-backend auto|uva|prefetch`; UVA = `--cpu-offload-gb`, `--cpu-offload-params` (`offloader/uva.py`, GPU reads pinned host memory in place) → **archetype A** (UVA); prefetch = copy-before-use variant. Offloader is a per-worker singleton created in `v1/worker/gpu/model_runner.py:391` (`set_offloader(create_offloader(...))`), `post_init` at `:603`, reset at `:2577`. Reusable: offload config + `create_offloader` plumbing, `wrap_modules` hook (allocation-time, layer by layer), `_weights_host_resident`, `device_loading_context`. Python-only building blocks already in tree: `vllm/utils/vmm_driver.py` (ctypes cuMem* driver) and `vllm/utils/extensible_tensor.py:uint8_tensor_from_ptr` (DLPack wrap of a raw device pointer); C++ precedent `csrc/cuda_view.cu` (`torch::stable::from_blob` with deleter).
8. **Memory-related features.** KV-cache sizing from `cudaMemGetInfo` (`v1/worker/gpu_worker.py:714`, `utils/mem_utils.py:154`; default on) — must see HBM-node pages (probe measures it); CUDA graphs (default on; pointers stable → fine); torch.compile (default on; params are graph inputs); sleep mode/CuMemAllocator (default off); weight reload / RL weight sync (default off; in-place copy keeps placement); EPLB (default off; moves experts between slots at runtime); prefix caching/spec decode (no interaction with weight memory).
9. **Parallelism.** TP shards I (slab = per-rank slice), EP shards E (`num_local_experts`, linear/round_robin `expert_placement_strategy`), PP via `make_layers` (`PPMissingLayer`), DP. Ranks are processes, one GPU each; offloader is per process.
10. **Conventions.** `vllm.logger.init_logger`, `logger.info_once`; errors as `ValueError/RuntimeError` with context; ctypes error style in `vmm_driver._check`; tests in `tests/` with pytest (`tests/AGENTS.md`).


## Phase 3 — Design (approved by user 2026-12-07)

### Integration path
Archetype A (UVA offload exists, GPU computes on host memory), but the GH200 offload is **not** a new `BaseOffloader`: the offloader singleton only sees decoder layers through `make_layers`, and selection needs per-expert granularity inside `RoutedExperts`. Instead:
- **Allocation hook**: one call at the end of `RoutedExperts.__init__` (after `create_weights`, `routed_experts.py:240`) → `place_routed_experts(self)` in a new module. Every MoE model goes through `RoutedExperts`, so no per-model work and no silent miss for models that don't use `make_layers`. Expert params are still created by `create_weights` with `torch.empty` on the GPU, then immediately replaced by a placed tensor (the GPU block returns to the caching allocator and is reused by the next layer) → **load-time HBM overhead ≤ one layer's experts**, same pattern as the existing UVA offloader.
- **Post-processing hook**: generalize the existing UVA re-offload in `device_loading_context` (`model_loader/utils.py:217`). Today it re-offloads params marked `_vllm_is_uva_offloaded` that a quant method replaced. Change the marker into a per-param re-offload callback (`_vllm_reoffload`) set by both UVA and the expert placer; for placed params it re-places the converted tensor with the same expert placement when it is still E-leading, and raises otherwise (naming the layer, param, shape and the quant/kernel backend). `_weights_host_resident` (`fused_moe.py:1755`) reads the same generic marker. → **One mechanism covers BF16, FP8, MXFP4, GPTQ/AWQ** as long as each format's final kernel tensors are E-leading parameters.
- **Guard against hidden copies**: around each RoutedExperts' `process_weights_after_loading`, compare `torch.cuda.memory_allocated()` before/after re-placement; growth larger than the layer's unplaced companions means the kernel kept its own GPU copy (e.g. a non-parameter buffer) → fail at startup naming the backend, instead of silently using HBM.
- **End-of-load step** (in `process_weights_after_loading`, `model_loader/utils.py`, not a core file): validate the count file against the MoE layers actually built, run the page-residency check over every placed range, and log the effective placement once.
- Core files (`v1/worker/gpu/model_runner.py` etc.): **no changes**.

### Options (all in `OffloadConfig`, `vllm/config/offload.py`, new sub-config `MoEOffloadConfig` at `offload.moe`, exposed via `arg_utils.py` like the `uva`/`prefetch` sub-configs)
| CLI | Type / default | Reuse? |
|---|---|---|
| `--moe-offload-counts PATH` | `str | None`, None | new (nothing existing means routing counts). Presence enables the feature. |
| `--moe-offload-gpu-experts N` | `int | None` | new; exactly one of the three budgets is required when counts are given |
| `--moe-offload-gpu-experts-per-layer K` | `int | None` | new; implies per-layer policy |
| `--moe-offload-gpu-budget-gib X` | `float | None` | new (`--cpu-offload-gb` is the UVA budget for *all* params and selects the UVA backend, so reusing it would entangle the two). Per GPU. |
| `--moe-offload-policy global|per-layer` | `global` | new |
| `--moe-offload-memory auto|numa|egm` | `auto` | new. Named `memory` (not `backend`) because `--offload-backend` and `--moe-backend` already exist and mean different things. `uvm` is **not offered** in v1 (numa works on gh1; egm is the fallback). |
| `--moe-offload-numa-rounding gpu-up|gpu-down` | `gpu-up` | new |
Validation at config time: counts file exists; exactly one budget; numbers ≥ 0. Plumbing: `VllmConfig.offload_config` already reaches every worker process (TP/EP/PP), read in `RoutedExperts` via `get_current_vllm_config()`.

### Placement selection (pure core, new module `vllm/model_executor/offloader/expert_placement.py`)
- `load_counts(path) -> ExpertCounts` (parse once at the boundary; reject non-object JSON, non-integer ids, negative/NaN counts, naming the offending key).
- `select_gpu_experts(counts, candidates, budget, policy) -> {layer: frozenset(gpu experts)}` — vendored from `plan_placement.py`: global = top-N over (layer, expert) by (-count, layer, expert); per-layer = top-K per layer by (-count, expert); missing experts count 0.
- Candidates are this rank's local experts (global logical ids, via the expert map) in this rank's layers (PP). Budget is **per GPU**; every rank of a TP group computes the same result; EP ranks each choose among their own experts.
- Byte budget → N using the real per-expert bytes of the placed tensors (all E-leading params of the layer at their stored dtype, per-rank slice). Computed at the first MoE layer; a later layer with different per-expert bytes raises.
- Count-file convention: **layer = absolute decoder block index (`model.layers.N`), expert = global logical expert id** (as `--enable-return-routed-experts`). Errors: expert id ≥ num logical experts; a file layer that is not a MoE layer of the model (checked at end of load); a MoE layer missing from the file (checked when that layer is built). Fused shared-expert slots always stay on the GPU.
- `align_runs(runs, gran, rounding) -> aligned ranges` — pure; snaps every GPU/CPU boundary to `gran` (page size for numa, 2 MiB for egm) with `gpu-up`/`gpu-down`, contiguous, non-overlapping, covering the mapping; collapsed runs reported under the neighbour. Same function for both backends.

### Memory backend (native helper, C++ op in `csrc/`)
- `torch.ops._C.alloc_placed_tensor(sizes, dtype, device, ranges[(begin, end, on_gpu)], backend, cpu_node, gpu_node) -> Tensor`, `placed_residency(tensor) -> (misplaced_gpu_pages, misplaced_cpu_pages, samples)`, `placed_memory_stats() -> (live bytes per backend, total mapped, total released)`. Wrapped with `torch::stable::from_blob` + deleter (precedent `csrc/cuda_view.cu`): **the deleter is the only release path**.
- numa: `mmap` → `madvise(MADV_NOHUGEPAGE)` → `mincore` check (must be 0 resident) → `mbind(MPOL_BIND, STRICT|MOVE)` every range (via `syscall`, no libnuma link) → `madvise(MADV_POPULATE_WRITE)` (fault every page under its policy before any weight is written). Asserts `addr % page == 0`, `len % page == 0` before each `mbind`. Teardown `munmap`.
- egm: `cuMemAddressReserve` → per range `cuMemCreate(DEVICE | HOST_NUMA)` + `cuMemMap` + `cuMemRelease` → `cuMemSetAccess(device)`. Teardown `cuMemUnmap` + `cuMemAddressFree`.
- `auto`: numa if the GPU has a CPU-less NUMA node with memory (resolved from `/sys/devices/system/node` + `CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID`) and `pageableMemoryAccess && usesHostPageTables`; else egm. Each tensor's choice and reason is logged.
- Every syscall/driver call checked; messages name call, address, length, node/device and `strerror`/CUDA error string; `EINVAL` (alignment), `ENOMEM`, `EPERM`/`EFAULT` reported distinctly.
- Byte counters per backend; at interpreter exit a warning if live bytes ≠ 0; Phase 5 load/teardown loop asserts they return to 0.

### Feature compatibility (with only the offload options added to a default launch)
| Feature (default) | Status |
|---|---|
| KV-cache sizing from `cudaMemGetInfo` (on) | compatible as is (measured: HBM-node pages are counted) |
| CUDA graphs, torch.compile (on) | compatible (pointers stable, placed before capture) — verify |
| Default unquantized MoE kernel on SM90 = FlashInfer CuTe-DSL (on) | **unknown** whether it can read host-resident experts (TMA). Verify in Phase 5; see question Q2 |
| UVA offload `--cpu-offload-gb` (off) | compatible: placed params are skipped by UVA |
| Prefetch offload (off) | **incompatible** → startup error naming both options |
| EPLB / elastic EP (off) | **incompatible** (moves experts between slots at runtime) → startup error |
| Sleep mode (off) | **incompatible** (placed memory is outside the CuMem pool) → startup error |
| Weight reload / RL weight sync (off) | in-place copies keep placement; untested |
| Pre-processed (IPC weight cache) load (off) | **incompatible** → startup error |
| Prefix caching, spec decode, LoRA on dense layers | no interaction |

### Multi-GPU
gh1 has **1 GPU**. Design supports TP (per-rank slab), EP (local experts, per-rank selection), PP (local layers), DP (per process); each rank binds to its own GPU's HBM node and nearest CPU node. None of it can be verified on gh1 → reported as untested.

### Effective-placement log (once per process)
Per layer: #experts and GiB on GPU vs CPU, GPU hit rate; total weighted GPU hit rate; per tensor: backend + reason, granularity, rounding rule, #boundaries rounded, GPU-byte deviation from the request; residency check result (misplaced page counts, sample offsets).

### Phase 4/5 artifacts
- Tests (CPU-only, run here): `tests/model_executor/offloader/test_expert_placement.py` — selection vs `plan_placement.py` oracle on a synthetic file; `align_runs` with 4 KiB/64 KiB pages, both rules, sub-page runs; count-file validation errors.
- GH200 scripts: `moe_offload/gh200/{build,unit_test,e2e_check,bench}.sh`; `collect_counts.py` (aggregates `CompletionOutput.routed_experts` into the count file); `make_synthetic_counts.py` (file name contains `SYNTHETIC`).

### Non-goals (v1)
Runtime re-placement, prefetch to HBM, online profiling, `uvm` backend.

### Questions for the user
- Q1 (formats): generic re-placement covers formats whose final kernel tensors are E-leading params. For each of BF16/FP8/MXFP4/GPTQ-AWQ, Phase 5 loads one model with the default kernel and reports whether the guard passes. If the default kernel for a format keeps a hidden copy or a non-E-leading layout: (a) add a targeted hook for that kernel, or (b) fail at startup and suggest `--moe-backend <compatible>`?
- Q2 (default change): if FlashInfer CuTe-DSL (default BF16 kernel on SM90) gives wrong results / faults on host-resident experts, may offload switch the default to Triton automatically (logged at startup), only when `--moe-backend` was not set explicitly?
- Q3 (test models): which concrete models (HF ids, already downloaded paths on gh1?) per format?

### User answers (2026-12-07)
- Q1: **hook the kernel** for any format whose default GH200 kernel defeats generic re-placement, and **log it** (system log line at startup naming the hook). No user-visible restriction.
- Q2: **yes, auto-switch** BF16 from FlashInfer CuTe-DSL to Triton when offload is active and `--moe-backend` was not set, if CuTe-DSL turns out not to read host-resident experts correctly (logged at startup as a default change).
- Q3: test models: BF16 `Qwen/Qwen3-30B-A3B`, FP8 `Qwen/Qwen3-30B-A3B-FP8`, MXFP4 `openai/gpt-oss-20b`, int4 `Qwen/Qwen3-30B-A3B-GPTQ-Int4`.
- Design approved → Phase 4.

## Phase 4 — Implementation (in progress, 2026-12-07)

### Files
| File | Change |
|---|---|
| `csrc/placed_memory.cpp` (new) | `placed_alloc` (numa: mmap → MADV_NOHUGEPAGE → mincore==0 check → mbind every range (STRICT|MOVE) → MADV_POPULATE_WRITE; egm: cuMemAddressReserve/Create(DEVICE, HOST_NUMA)/Map/SetAccess via `cudaGetDriverEntryPointByVersion`), returns a uint8 CUDA tensor whose `from_blob` deleter is the only release path; `placed_granularity`, `placed_device_numa` (CUDA NumaConfig/NumaId/HostNumaId/ATS attrs), `placed_memory_stats` (mapped/released bytes per backend). Every syscall/driver call checked with call, address, length, node and errno/CUDA string. |
| `csrc/ops.h`, `csrc/torch_bindings.cpp`, `CMakeLists.txt` | op declarations, schemas (`CompositeExplicitAutograd`, no tensor inputs), source in `VLLM_STABLE_EXT_SRC` |
| `vllm/model_executor/offloader/expert_placement.py` (new) | pure core: `parse_expert_counts`/`load_expert_counts`, `select_gpu_experts` (vendored `plan_placement.py`), `expert_runs`, `align_runs` (one function for numa pages and egm 2 MiB), `gpu_bytes` |
| `vllm/model_executor/offloader/placed_experts.py` (new) | shell: system detection, backend `auto`, per-process `_ExpertPlacer`, `place_routed_experts`, `expert_placement_context` (re-place converted tensors + hidden-GPU-copy guard), `finalize_expert_placement` (count-file vs model check, page residency via `move_pages`, startup report), `expert_placement_snapshot`, `placed_memory_stats` |
| `vllm/config/offload.py`, `vllm/config/__init__.py`, `vllm/engine/arg_utils.py` | `MoEOffloadConfig` at `offload.moe` + 7 CLI options; prefetch combination rejected |
| `routed_experts.py` | 1 call after `create_weights` |
| `model_loader/utils.py` | `expert_placement_context(module)` around each quant method's `process_weights_after_loading`; `finalize_expert_placement()` at the end |
| `offloader/uva.py` | UVA skips placed params |
| `tests/model_executor/offloader/test_expert_placement.py` (new) | 20 CPU tests |
| `moe_offload/gh200/*` | build/round scripts, `helper_test.py`, `compare_with_oracle.py`, `make_synthetic_counts.py` |

Core files (`v1/worker/gpu/*`, scheduler, engine core): unchanged.

### Results run locally (x86, no GPU, Python 3.9 with the torch-free core loaded by path)
- `test_expert_placement.py`: **20 passed** (one initial failure was a wrong expected value in the test — layer 3 expert 3 has count 1 > unseen experts; test fixed, code unchanged).
- `compare_with_oracle.py` on a SYNTHETIC 48×128 file: **10/10 PASS** (global: N = 0, 1, 37, 2048, 6144; per-layer: K = 0, 1, 5, 64, 128).
- Not compiled locally (no CUDA/torch here); C++ and the 3.10+-syntax Python files are first built/imported in round 2.

### Known deviations from the design
- egm residency is not page-checked (pinned by the driver); only numa ranges go through `move_pages`.
- The rounding option (`--moe-offload-numa-rounding`) also governs egm 2 MiB grouping.
- CuTe-DSL → Triton auto-switch (Q2) is deferred until round 3 shows whether CuTe-DSL reads host-resident experts correctly.

## Phase 5 — Verification [GH200]

### Round 2 (`results/step2.txt`, `results/build.log`, 2026-12-07)
- Build **failed after 1675 s**, outside this change: DeepGEMM's JIT extension (`tools/build_deepgemm_C.py`, built for SM90) needs `<elfutils/libdwfl.h>`, missing in the NGC container. `csrc/placed_memory.cpp` compiled without warnings (`[4/579]`).
- Steps 2–5 did not run (script stops on build failure).
- Fix: `build.sh` now installs `libdw-dev` + `ccache` via apt when root (DeepGEMM is kept, not skipped: it is a likely default FP8 MoE kernel on SM90, needed for the FP8 offload test).

### Round 2b (second build, 2026-12-07)
- `placed_memory.cpp` and `_C_stable_libtorch` built and linked; only DeepGEMM failed: its pinned commit
  needs the torch **2.14.0 release** stable ABI (`TORCH_VERSION_2_14_0`, `torch::stable::permute`,
  `bitwise_*`, `index_select`, `floor_divide`), absent from the container's NGC `2.14.0a0+nv26.08`.
- The container also presets `TORCH_CUDA_ARCH_LIST` to six archs; `build.sh` now forces `9.0`.

### Rebase onto an older vLLM (user decision)
- Branch `moe-offload-gh200-1015` = the 8 commits cherry-picked onto `8f93c6486` (2026-10-15), whose
  DeepGEMM pin `6ce1c5ec` uses no torch stable ABI. Branch `moe-offload-gh200` (newer base) is kept.
- Conflicts: `arg_utils.py` (kept base field defaults), `routed_experts.py` / `model_loader/utils.py`
  (same hook points, adjusted to the older surrounding code). The `fused_moe.py`
  `_weights_host_resident` hunk is dropped: the older base has no host-resident Triton tuning (perf only).
- Re-checked at this base: `replace_parameter` registers a new Parameter unless `prefer_copy`
  (the post-processing re-scan re-places it; in-place copies land in the placed tensor);
  `device_loading_context` only moves CPU params (placed params are CUDA tensors);
  `create_weights`, `get_pp_indices`, `extract_layer_index`, config flags, stable op registration unchanged.
- The SM90 unquantized MoE oracle at this base picks Triton, so the Q2 CuTe-DSL auto-switch is not needed here.

### Round 2c (first build on `moe-offload-gh200-1015`, 2026-12-07)
- Same DeepGEMM errors: `.deps/deepgemm-src` was still at `e9ba734` from the newer branch; FetchContent
  does not re-checkout a populated source dir when the pin changes.
- Fix: `build.sh` hashes the CMake files holding the pins and removes `.deps` when the hash differs
  from the one stamped after the last build.

### Round 2d (`results/step2.txt`, 2026-12-07, git 2dfcd5986)
- Build **passed** (411 s, `.deps` refetched); all four `placed_*` ops registered.
- CPU unit tests 20/20; oracle 10/10; CLI parse + 3 rejections PASS; compute-sanitizer 0 errors / 0 leaks
  (it ran on a process that failed early, so it covers little).
- helper_test FAIL at the first `placed_alloc`: `torch::stable::from_blob` resolves the device via
  `cudaPointerGetAttributes`, which reports pageable mmap memory as unregistered ("pointer resides on
  host memory and is not registered with any CUDA device"). The probe (round 1b) worked because it
  went through DLPack, whose import takes the device from the descriptor.
- Fix: `placed_alloc` returns a legacy `DLManagedTensor*` (structs defined locally, deleter frees the
  mapping); `placed_experts.alloc_placed_tensor` wraps it in a `dltensor` capsule and calls
  `torch.from_dlpack`.
- Found while fixing: placements were tracked with `weakref.ref` to the temporary buffer tensor, which
  dies when `_place_param` returns (only views survive), so every placement would have looked freed
  (re-placement on each scan, no residency check, empty report). Now tracked with `StorageWeakRef`
  on the storage; helper_test checks that a view alone keeps the mapping alive and that freeing it
  expires the reference and returns the byte counters to zero.

### Round 2e (`results/step2.txt`, 2026-12-07, git afd9fd358)
- Build 130 s (incremental). numa: data + residency PASS for bf16 (64 KiB pages, 51 ranges, 0 misplaced
  pages); egm bf16 PASS; lifetime-follows-views PASS for both backends; counters return to 0.
- FAILs judged to be test defects (helper_test rewritten, no product change):
  - uint8 "data": float32 sums / GEMM with tolerances (TF32 likely on in NGC) on values up to 120; the
    log did not say which sub-check failed. Now exact: byte compare, int64 per-expert sums on GPU,
    float64 GEMM, each reported.
  - `cudaMemGetInfo` delta was read after `t.float()` temporaries (+768 MiB); now read right after copy.
  - leak-loop HBM drift 132 MiB with counters 0 and 0 MiB of process pages on node 1: freed pages not
    yet back in node free counts. Now per backend: egm must not drift; numa must hold no node-1 pages.
  - compute-sanitizer "leaks" were the caching allocator's float32 copies + cuBLAS workspaces held at
    exit; the test now empties the cache and cuBLAS workspaces before exiting.

### Round 2f (`results/step2.txt`, 2026-12-07, git 7419dcf5b) — PASS
- helper_test 0 failures: exact bytes / int64 sums / float64 GEMM for bf16 and unaligned uint8 slabs on
  numa and egm, 0 misplaced pages, lifetime follows views, numa leak loop 0 MiB node-1 pages, egm leak
  loop 0.0 MiB drift.
- compute-sanitizer still lists 3 GiB + 64 MiB + 128 KiB + 1 KiB "leaks" with our counters at zero;
  step3 section 0 records their host backtraces to attribute them.

## Round 3 preparation
- Q1 hook (gpt-oss, SM90): the MXFP4 Triton backend swizzles experts into `triton_kernels` `Tensor`s
  assigned as plain layer attributes (not Parameters), which the re-scan did not see; the hidden-copy
  guard would have stopped the load. `place_params` now also places `<attr>.storage.data` of such
  objects (leading dim = local experts) and logs once at INFO. The Hopper value layout keeps experts as
  the leading batch dim, so placement is unchanged in kind.
- Placement now accepts any dense, expert-major tensor (not only contiguous), keeping its strides.
- `e2e_check.py` (one mode per process, engine in-process), `compare_e2e.py`, `step3_e2e.sh`.
- Test models (local copies where complete): gpt-oss-20b (MXFP4), Qwen3-30B-A3B-Thinking-FP8 (block
  FP8 128x128), Qwen3-30B-A3B-Instruct (BF16); same architecture as the planned Qwen3-30B-A3B ids.
  Qwen3-30B-A3B-GPTQ-Int4 from Hugging Face if reachable.

### Round 3a (`results/step3.txt`, 2026-12-07, git 746e294b0)
- Every offload-on run failed at model construction: `torch._prims_common.is_non_overlapping_and_dense`
  does not exist in this torch. Replaced by a local `_is_dense` (+ unit test).
- gpt-oss-20b failed with offload **off** as well: the container's site-packages `triton_kernels`
  (paired with NVIDIA triton 3.8.0) wins over vLLM's vendored v3.5.1 copy and its
  `HopperMXValueLayout` API differs (`assert mx_axis in [-1, -2]`). Environment issue, not offload;
  `e2e_check.py` registers the vendored copy as `triton_kernels` (as vLLM's own fallback does);
  `E2E_SITE_TRITON_KERNELS=1` restores the site copy.
- GPTQ-Int4 offload off: OK (load 173 s, ppl 7.8278, KV blocks 42158). FP8 offload off was
  interrupted (SIGINT) while FlashInfer/TRT-LLM JIT-compiled FP8 GEMMs.
- compute-sanitizer leak origins: torch caching allocator `cudaMalloc` (3 GiB) and `cublasCreate`
  workspaces — none from `placed_memory.cpp`. Sanitizer now off by default in step3.
- Memory metric: peak during `LLM()` includes the KV cache (~0.85 of HBM either way). Now recorded
  at vLLM's "Model loading took" log line (cudaMemGetInfo + peak so far, before KV allocation); the
  log's own number counts only the torch allocator and misses placed memory.

### Round 3b (`results/step3.txt`, 2026-12-07, git 3fa7a17f3)
- Unit tests 21/21. gpt-oss-20b offload off now runs with the vendored triton_kernels (ppl 7.0463).
- gpt-oss offload on: numa backend chosen; the triton_kernels storage hook fired
  (`HopperMXValueLayout`); then `logger.info_once` failed on a list argument (cache key must be
  hashable). Fixed (names joined into a string).
- HBM-at-weights-loaded metric was empty: vLLM re-applies `dictConfig` during `LLM()`, dropping the
  added log handler. Now measured by wrapping `GPUModelRunner.load_model` (both runner classes).
- GPTQ offload on was interrupted (KeyboardInterrupt) during Humming kernel config selection.

### Round 3c (`results/step3.txt`, 2026-12-07, git 0e9b1efe0)
- **Qwen3-30B-A3B-GPTQ-Int4 (Humming WNA16 MoE): all PASS.** Placement == oracle (48 layers), 0 pages
  misplaced after generation, greedy 8/8 identical, ppl 7.8278 = off, HBM at weights loaded
  17.31 -> 10.40 GiB (6.91 GiB saved for 6.75 GiB CPU-resident experts), load peak 21.04 -> 14.41 GiB,
  KV blocks 42158 -> 46862, all placed memory released on delete. Hidden-copy guard did not trip
  (Humming re-layout re-placed via `place_params`).
- BF16 (Instruct) and block FP8 (Thinking-FP8): the Triton fused-MoE launch rejects the weights:
  "Pointer argument cannot be accessed from Triton (cpu tensor?)" — Triton's launcher checks each
  pointer with `cuPointerGetAttribute`, which fails for unregistered pageable (mmap) memory.
- gpt-oss-20b (MXFP4, Triton matmul_ogs, Hopper layout): storage hook placed w13/w2, then an illegal
  memory access in the first kernels — likely TMA descriptors over ATS-only pageable memory.
- Round 4: probe Triton pointer + TMA loads on numa / numa + cudaHostRegister(base granule) /
  numa + cudaHostRegister(all) / egm, with GPU-half and CPU-half read bandwidth; egm e2e reruns.

### Round 4 (`results/step4.txt`, 2026-12-07, git 3c1ca6015)
- Probe (64 x 4 MiB experts, GPU half first): numa as placed: Triton pointer loads FAIL (launcher's
  `cuPointerGetAttribute`), TMA loads PASS, read BW GPU half 2818 / CPU half 362 GB/s, residency exact.
  numa + `cudaHostRegister` of the base granule only: crashed. numa + `cudaHostRegister` of the whole
  buffer: both PASS, BW 2835 / 359 GB/s (unchanged), residency exact. egm: both PASS, BW 2852 / 90 GB/s.
- egm end-to-end: **FP8 (Thinking-FP8) and BF16 (Instruct) all PASS** (identical greedy 8/8, ppl equal,
  HBM saved 7.49 / 25.49 GiB for 7.48 / 25.48 GiB CPU-resident, KV blocks 32752 -> 37859 and
  13815 -> 31209). egm 2 MiB rounding adds ~1.5 GiB GPU over the request (1554 boundaries).
- gpt-oss-20b on egm: placement/residency/memory PASS but **outputs garbage** (ppl 2732 vs 7.05); on numa
  an illegal address. Not TMA (probe). No pointer caching found in vLLM's MXFP4 path or triton_kernels.
- Decision: numa mappings are registered (`cudaHostRegisterPortable`) after bind + populate;
  unregistered before munmap. Diagnostics in the triton_kernels hook (layout of the first tensor,
  storage size vs view size, equality of every placed copy). Round 5 reruns everything plus
  gpt-oss with all experts on GPU (placement mechanics without Grace residency).

### Round 5 (`results/step5.txt`, 2026-12-07, git d85b8ac95) — numa registered
- Build OK; helper_test 0 failures with registration (residency exact, leaks 0, HBM drift 0.0 MiB).
  Probe on numa as now placed: Triton pointer + TMA loads PASS, BW 2844 / 358 GB/s.
- **End-to-end on numa (default), all four formats: every check PASS.**

  | model (format, kernel) | HBM at weights loaded off -> on | CPU-resident experts | KV blocks off -> on |
  |---|---|---|---|
  | gpt-oss-20b (MXFP4, triton_kernels) | 14.95 -> 10.71 GiB | 4.43 GiB | 176755 -> 188310 |
  | Qwen3-30B-A3B-GPTQ-Int4 (Humming) | 17.55 -> 10.79 GiB | 6.75 GiB | 42181 -> 46754 |
  | Qwen3-30B-A3B-Thinking-FP8 (block FP8, Triton) | 30.96 -> 17.30 GiB | 13.50 GiB | 32768 -> 42053 |
  | Qwen3-30B-A3B-Instruct (BF16, Triton) | 58.51 -> 31.47 GiB | 27.00 GiB | 13829 -> 32264 |

  Greedy 8/8 identical and ppl identical for all; placement == oracle; 0 misplaced pages.
- gpt-oss on egm: illegal address even with all 768 pairs on GPU (numa all-on-GPU PASS) — an egm x
  triton_kernels interaction, not Grace residency; round 4 showed it can also return garbage
  silently. Now refused at load with a clear error (`--moe-offload-memory numa` required).
- Swizzled Hopper MXFP4 layout as seen by the hook: w13 (32, 5760, 1440) stride (8294400, 1, 5760),
  offset 0, storage == view bytes.

## Round 6 — real counts and decode benchmark
- `collect_counts.py` (enable_return_routed_experts, alpaca[0:512], prompt + 128 generated tokens),
  `bench_offload.py` (alpaca[20000:...], batch-1 TPOT and batch-64 tok/s, greedy, ignore_eos, 256
  output tokens), `step6_bench.sh`: off; real counts at GPU fraction 1.0/0.75/0.5/0.25/0.0; random
  SYNTHETIC placement at 0.5. Models: Qwen3-30B-A3B-Instruct (BF16), gpt-oss-20b.

### Round 6 (`results/step6.txt`, 2026-12-08, git 2a56400bd)
- Real counts, Qwen3-30B-A3B-Instruct: 512 alpaca prompts, 63867 tokens, 6083 of 6144 pairs seen.
- Decode benchmark (BF16, numa, global policy; gpu_memory_utilization 0.9; alpaca[20000:20065]):

  | config | hit (calib) | TPOT b1 | tok/s b64 | KV blocks |
  |---|---|---|---|---|
  | off | 1 | 4.03 ms | 3785 | 18355 |
  | real 1.0 | 1.000 | 4.21 ms | 3227 | 18721 |
  | real 0.75 | 0.965 | 4.30 ms | 2782 | 27851 |
  | real 0.5 | 0.846 | 4.94 ms | 1268 | 36968 |
  | real 0.25 | 0.580 | 7.23 ms | 739 | 46098 |
  | real 0.0 | 0 | 12.75 ms | 516 | 55220 |
  | random 0.5 (SYNTHETIC) | (n/a) | 8.05 ms | 987 | 36788 |

  Count-based placement at 0.5: 1.63x lower batch-1 TPOT and 1.28x the batch-64 throughput of a
  random placement with the same HBM. Placed-but-all-HBM (1.0) costs 4% at batch 1 and 15% at
  batch 64 vs cudaMalloc weights: suspected page size (64 KiB system pages via ATS vs 2 MiB);
  round 7 measures egm (2 MiB VMM) at 1.0 and 0.5.
- gpt-oss count collection failed: routed-experts capture is unsupported with the monolithic
  MXFP4 kernel; round 7 collects with `--moe-backend triton_unfused` (routing is kernel-independent).
- gpt-oss on egm is refused with the intended error.

### Round 7 (`results/step7.txt`, 2026-12-08, git 77951fe5c)
Hit rates re-evaluated on the real calibration counts; x off = ratio to offload off (TPOT: lower is
better; tok/s: higher is better). Benchmark prompts disjoint from calibration prompts.

Qwen3-30B-A3B-Instruct (BF16, Triton fused MoE):

| config | hit | TPOT b1 | x off | tok/s b64 | x off | KV blocks |
|---|---|---|---|---|---|---|
| off | 1 | 4.03 ms | 1.00 | 3785 | 1.00 | 18355 |
| real 1.00 numa | 1.000 | 4.21 | 1.04 | 3227 | 0.85 | 18721 |
| real 1.00 egm | 1.000 | 4.06 | 1.01 | 3784 | 1.00 | 18681 |
| real 0.75 numa | 0.965 | 4.30 | 1.07 | 2782 | 0.74 | 27851 |
| real 0.50 numa | 0.846 | 4.94 | 1.23 | 1268 | 0.34 | 36968 |
| real 0.50 egm | 0.846 | 8.93 | 2.22 | 337 | 0.09 | 35965 |
| random 0.50 numa | 0.490 | 8.05 | 2.00 | 987 | 0.26 | 36788 |
| real 0.25 numa | 0.580 | 7.23 | 1.79 | 739 | 0.20 | 46098 |
| real 0.00 numa | 0 | 12.75 | 3.16 | 516 | 0.14 | 55220 |

gpt-oss-20b (MXFP4, triton_kernels; counts collected with triton_unfused, 72850 tokens):

| config | hit | TPOT b1 | x off | tok/s b64 | x off | KV blocks |
|---|---|---|---|---|---|---|
| off | 1 | 2.98 ms | 1.00 | 8861 | 1.00 | 195085 |
| real 1.00 | 1.000 | 2.95 | 0.99 | 8695 | 0.98 | 195435 |
| real 0.75 | 0.952 | 2.98 | 1.00 | 7580 | 0.86 | 201049 |
| real 0.50 | 0.825 | 3.19 | 1.07 | 4545 | 0.51 | 207796 |
| random 0.50 | 0.529 | 4.03 | 1.35 | 3998 | 0.45 | 207725 |
| real 0.25 | 0.553 | 3.85 | 1.29 | 3088 | 0.35 | 213287 |
| real 0.00 | 0 | 5.46 | 1.83 | 2142 | 0.24 | 219797 |

## Phase 6 — Findings
1. Correctness: all four formats (BF16, block FP8, GPTQ-Int4/Humming, MXFP4/gpt-oss) give identical
   greedy outputs and perplexity with half the experts in Grace memory (numa backend); placement
   equals plan_placement.py; pages stay on their nodes; memory is released; the default launch is
   untouched (no placed memory mapped).
2. Count-based placement matters: at the same HBM (0.5), hit rate 0.85 / 0.83 vs 0.49 / 0.53 random;
   batch-1 TPOT 1.63x (BF16) and 1.26x (gpt-oss) better than random; batch-64 1.28x / 1.14x.
3. Batch-1 decode tolerates offload well: <= 7% slower down to 0.5 (gpt-oss) / 0.75 (BF16). Batched
   decode is bandwidth-bound on the Grace half (C2C ~360 GB/s vs HBM ~2.8 TB/s) and degrades faster
   because a batch touches many more experts per step.
4. numa costs 15% at batch 64 with all experts in HBM (BF16; 2% gpt-oss) where egm (2 MiB VMM) costs
   nothing: HBM pages mapped as 64 KiB system pages. egm's Grace side is 4x slower (90 vs 359 GB/s),
   so egm loses as soon as experts are offloaded. A hybrid mapping (VMM device memory for GPU ranges,
   system pages for CPU ranges in one VA) would combine the two — untested.
5. egm with triton_kernels (gpt-oss MXFP4) is incorrect on GH200 and is refused at load.
6. Environment notes: container triton_kernels must be overridden by vLLM's vendored copy (gpt-oss
   fails without offload too); routed-experts capture needs a non-monolithic MoE kernel
   (`--moe-backend triton_unfused` for gpt-oss) when collecting counts.

## Round 8 — hybrid mapping probe (user: "go ahead with the hybrid mapping probe")
- Goal: GPU ranges as CUDA VMM device memory (2 MiB pages) and CPU ranges as Grace system pages
  (ATS, ~360 GB/s) in one virtual range, removing numa's HBM overhead without egm's slow Grace side.
- `probe_hybrid.py`: two constructions (CUDA reservation with MAP_FIXED system pages inside; system
  mapping with CUDA reservations in munmap'ed holes) vs cudaMalloc / numa / egm; timed with vLLM's
  Triton `fused_experts` (Qwen3-30B-A3B shapes, 4 layers, uniform top-8 routing, batch 1 and 64) at
  GPU fraction 1.0 and 0.5; outputs compared with the cudaMalloc run; CPU-range page residency.

### Round 8 (`results/step8.txt`, 2026-12-08, git 5c186fdef)
- fused_experts, 4 layers (~4.7 GiB): all-in-HBM numa 350.4 us/layer at b64 vs cudaMalloc 349.9,
  egm 349.5 — **no overhead at this footprint**; page size alone is not visible here.
- 0.5 on GPU: numa b64 1773.5 us (x5.07), egm 6737.4 (x19.3); b1 numa x0.98, egm x2.52.
- Hybrid constructions both fail: MAP_FIXED system pages inside a CUDA reservation -> "invalid
  argument" on use; cuMemAddressReserve does not honour a fixed address in an munmap'ed hole.
- Round 9: same timing at 48 layers (full BF16 expert footprint; e2e lost 15% at b64, gpt-oss with
  12 GiB of experts only 2%, so the cost may grow with footprint), plus `numa-thp` (bind, then
  MADV_HUGEPAGE so the kernel may use mTHP/THP folios), with the kernel's THP settings recorded.

### Round 9 (`results/step9.txt`, 2026-12-08, git d8ea7a5da) — inconclusive
- Kernel: 64 KiB pages, THP `always` (PMD = 512 MiB), **no per-size mTHP** (`hugepages-*` absent), so
  2 MiB folios are unavailable; `numa-thp` == `numa` (0.5, 48 layers: b64 1771 vs 1768 us/layer).
- 48 layers at 1.0: cudaMalloc failed (error not captured), numa / numa-thp SIGKILLed (OOM: ~54 GiB
  strictly bound to the HBM node next to the probe's own cudaMalloc'd source tensors). No reference,
  so the "DIFF" outputs carry no information.
- 0.5 at 48 layers matches 4 layers (numa 1768, egm 6748 us/layer at b64); residency exact.
- Conclusions so far: hybrid mapping is not constructible with the CUDA driver here; large folios are
  unavailable on this kernel; at 4.7 GiB numa has no HBM-side overhead. The 15% e2e loss (BF16, 1.0,
  b64) remains unexplained — either footprint-dependent translation cost or an e2e-only effect.
- Round 10 (user: one more round; if it fails, stop and wrap up): all-in-HBM fused_experts at 4 / 16 /
  32 layers, cudaMalloc vs numa vs egm, full failure text, probe frees its staging buffers.

### Round 10 (`results/step10.txt`, 2026-12-08, git 98bc926c8) — failed; stop per user decision
- HBM node 1 had only 34.7 of 99.6 GB free at the start (something else on gh1 holds ~60 GB of it;
  dmesg still shows the round-9 OOM kill, CONSTRAINT_MEMORY_POLICY nodemask=1).
- All-in-HBM fused_experts, us/layer at b64 (x vs cudaMalloc):
  4 layers: cudaMalloc 475.5, numa 473.0 (x0.99), egm 474.4 (x1.00) — b1 cudaMalloc 270.6 is an outlier.
  16 layers: cudaMalloc 392.3, numa 413.3 (x1.05), egm 476.9 (x1.22).
  32 layers: cudaMalloc 867.2 (anomalous), numa 450.7 with 9977 pages off node 1, egm cuMemCreate OOM.
- Outputs matched cudaMalloc everywhere. The 32-layer point is invalid (node-1 memory exhausted);
  absolute numbers drift ~35% between rounds 8 and 10 at 4 layers, so the 5% at 16 layers is within
  noise. No footprint trend can be claimed.
- Note: with MPOL_BIND|STRICT|MOVE the 9977 off-node pages should have been an allocation failure, not
  a silent fallback (the probe measured it with move_pages). In vLLM, `finalize_expert_placement`
  runs the same residency check and fails the load on any misplaced page, so this cannot go unnoticed.

## Phase 7 — Wrap-up (2026-12-08)
- Delivered: `--moe-offload-*` options; count-based global/per-layer placement; numa (default) and egm
  backends; BF16, FP8 (block/per-tensor), GPTQ int4, MXFP4 (gpt-oss, triton_kernels storages hooked and
  logged) verified end to end on GH200 (identical greedy output and ppl, placement == oracle, 0
  misplaced pages, memory released, default launch untouched).
- Known limitations:
  1. numa all-in-HBM costs up to 15% at batch 64 for BF16 Qwen3-30B-A3B e2e (2% gpt-oss); not
     reproduced in kernel-level probes up to 16 layers; cause unexplained (64 KiB system-page
     translation is the leading hypothesis). Use offload only when experts must leave HBM, or egm when
     everything fits (egm is 4x slower on the Grace side).
  2. Hybrid VMM+system mapping not constructible with this driver; 2 MiB folios unavailable on this
     kernel (no mTHP; PMD THP is 512 MiB).
  3. egm is refused for triton_kernels formats (gpt-oss MXFP4): incorrect results on GH200.
  4. Count collection for gpt-oss needs `--moe-backend triton_unfused`; the container's triton_kernels
     must be replaced by vLLM's vendored copy.
