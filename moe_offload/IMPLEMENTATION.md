# Count-based MoE expert offload in UVA offloading (GH200): implementation

Branch `moe-offload-gh200-uva` of https://github.com/SuperHotDogCat/vllm, on vLLM `b338d20`. The verification
history, round by round (RT1–RT9) with design decisions D1–D14, is in
[`MOE_OFFLOAD_PLAN.md`](../MOE_OFFLOAD_PLAN.md). Results and scripts are in [`gh200/`](gh200/). §9 compares this
branch with the earlier, independent implementation on `moe-offload-gh200-1015` (local checkout `vllm1`).

## 1. What it does

On a GH200 the GPU can read Grace (LPDDR5X) memory in place over NVLink-C2C through ATS. vLLM's existing UVA
offload (`--cpu-offload-gb`) already uses that, but at whole-tensor granularity: it moves entire parameters, layer
by layer, until the budget is spent. This branch adds a **count-driven expert mode to the same UVA offloader**.
With a routing-count file, the `--cpu-offload-gb` budget is spent only on the **least-routed experts**, inside each
expert weight tensor.

- **Placement is static.** It is decided once, from the count file, as each decoder layer is built (before the
  checkpoint is read). Nothing is copied or prefetched at runtime.
- **The tensor layout is unchanged.** Each expert weight `(E, …)` stays one dense CUDA tensor with its original
  shape, strides and dtype. Hot expert slabs are backed by HBM pages, cold ones by Grace pages. MoE kernels, CUDA
  graphs and torch.compile are unchanged.
- **Freed HBM goes to the KV cache.** HBM-node pages count in `cudaMemGetInfo`, from which vLLM sizes the KV cache.
- **Without `--cpu-offload-moe-counts` nothing changes.** UVA offload keeps its whole-tensor behaviour.

## 2. Usage

```bash
# 1. routing counts {layer_id: {expert_id: count}} from --enable-return-routed-experts on in-domain text
python moe_offload/gh200/collect_counts.py MODEL OUT_PREFIX [--engine-args '{...}']
# 2. serve: 27 GiB of the coldest experts in Grace memory
vllm serve MODEL --cpu-offload-gb 27 --cpu-offload-moe-counts counts.json
```

| Option | Default | Meaning |
|---|---|---|
| `--cpu-offload-moe-counts PATH` | none | Turns the mode on. JSON `{layer_id: {expert_id: count}}`. |
| `--cpu-offload-gb X` | existing | In this mode: GiB of expert weights, coldest first, placed in Grace memory, per GPU. Must be > 0. |
| `--cpu-offload-moe-policy global\|per-layer` | `global` | `global` keeps the hottest (layer, expert) pairs of the whole model in HBM; `per-layer` keeps the same number in every layer. |
| `--cpu-offload-params` | existing | Optional: restricts which expert weights are placed (matched against the real module path, e.g. `routed_experts.w13_weight`). |

**Count file convention.**
- `layer_id` is the transformer block index (the N in `model.layers.N`), the numbering
  `--enable-return-routed-experts` reports.
- `expert_id` is the global logical expert id. Absent experts count as 0.
- Every MoE layer must be listed, and every listed layer must be a MoE layer. Both are checked, with errors that
  explain the numbering.

The options are fields of `UVAOffloadConfig` ([`vllm/config/offload.py`](../vllm/config/offload.py)) and reach every
worker through the existing `create_offloader`. `OffloadConfig` rejects the counts with the prefetch backend or
`cpu_offload_gb <= 0`. `VllmConfig._verify_moe_expert_offload_compat` rejects PP > 1, EPLB, sleep mode and
non-CUDA platforms at startup.

## 3. Architecture

```
CLI ─► UVAOffloadConfig ─► create_offloader ─► UVAOffloader(moe_counts=…)
                                                   │ owns
                                                   ▼
make_layers ─► wrap_modules ─► _maybe_offload_to_cpu ─► MoeExpertOffload.place(module, prefix)
                                                           ├─ moe_placement.py   (pure: counts, selection, runs)
                                                           └─ numa_memory.py     (ctypes mmap/mbind + DLPack)
checkpoint load ─► weight_loader copies into the placed tensors
process_weights_after_loading ─► replace_parameter ─► numa_memory.place_like (grown results keep placement)
UVAOffloader.post_init ─► MoeExpertOffload.finalize ─► rebind ─► register ─► residency check ─► report
```

| File | Lines | Responsibility |
|---|---|---|
| [`offloader/moe_placement.py`](../vllm/model_executor/offloader/moe_placement.py) (new) | 138 | Pure: parse and validate counts, budget → expert count, `select_gpu_experts`, `page_aligned_runs` |
| [`offloader/numa_memory.py`](../vllm/model_executor/offloader/numa_memory.py) (new) | 433 | NUMA node detection, placed allocation, release, `place_like`, `rebind`, `register`, `residency` |
| [`offloader/moe_expert_offload.py`](../vllm/model_executor/offloader/moe_expert_offload.py) (new) | 233 | Planner, per-layer placer, post-load verifier and startup report |
| `offloader/uva.py`, `offloader/base.py` | +24 | Construct `MoeExpertOffload`; route `_maybe_offload_to_cpu` and `post_init` to it |
| `config/offload.py`, `config/vllm.py`, `engine/arg_utils.py` | +53 | Two options, validation, feature rejection |
| `model_executor/utils.py` | +7 | `replace_parameter` rebind branch wraps the result in `place_like` |
| `tests/model_executor/offloader/test_moe_placement.py`, `tests/test_config.py` | +148 | CPU-only unit tests |

No `csrc/` change, no build step, and no core file (`v1/engine`, scheduler, model runner) is touched.

## 4. Load-time flow

### 4.1 Placement at construction (`MoeExpertOffload.place`)
`make_layers` calls `wrap_modules` on each decoder layer right after it is built, before the checkpoint is read
(the existing UVA hook). In count mode, `_maybe_offload_to_cpu` hands the module to `place`, which finds every
`RoutedExperts` submodule. `RoutedExperts` is shared by every MoE model, so no per-model work is needed.

1. **Layer and nodes.** The layer id is `extract_layer_index(layer_name)`. It must be in the count file. NUMA
   nodes are detected once (§5.1).
2. **Placeable weights** (`_expert_params`). These are the kernel parameters whose leading dimension is the number
   of local slots (with fused shared-expert slots), that are dense and expert-major (`expert_slab_bytes`), whose
   slab is at least one page, and that match `--cpu-offload-params`. Scales and biases smaller than a page stay in
   HBM. Meta tensors (online quantization) are rejected.
3. **Plan, once, at the first MoE layer** (`_plan`).
   - `expert_bytes` is the sum of the slab sizes of one expert's placed weights, at the stored dtype and per-rank
     slice.
   - The number of GPU pairs is `num_pairs − ceil(budget / expert_bytes)`.
   - `select_gpu_experts` picks the GPU experts. `global` sorts pairs by (−count, layer, expert); `per-layer` keeps
     the k hottest of every layer. Ties are deterministic.
   - Local slots map to global ids through `expert_map` (EP). Fused shared-expert slots always stay on the GPU.
   - Every later layer must have the same weight layout (shape, stride, dtype), or loading fails.
4. **Allocate.** Each placeable parameter gets `p.data = alloc_placed(...)`, zero-filled, with the layer's
   `on_gpu` mask. It is marked `_vllm_is_uva_offloaded`, so Triton's fused MoE uses its host-resident
   strategy, which groups tokens per expert so each expert is read once. The original GPU block returns to the
   caching allocator for the next layer, so the extra HBM at load is about one layer's experts.

Checkpoint loading then writes into the placed memory through the normal `weight_loader`.

### 4.2 Post-load weight processing
Quantization methods install repacked weights with `replace_parameter`, which copies into the existing storage
when the result fits. Two cases are handled:
- **The result is larger** (padding, for example Humming int4). The rebind branch calls `place_like(old, new)`,
  which gives the new tensor a placed copy with the same `on_gpu` mask. A result that is not expert-major with the
  same number of experts fails loading with the method named.
- **Same-size repack with a different slab layout.** `finalize` → `rebind` recomputes the runs for the tensor's
  current slab size and re-binds the moved ranges (`mbind` with `MPOL_MF_MOVE`).

### 4.3 Finalize (`UVAOffloader.post_init`)
For every placed layer and weight, in this order:
1. **Still placed?** A kernel weight that is no longer in placed memory (the method allocated it anew) fails
   loading with the layer, the weight, the quant method and a hint (`--moe-backend`, or drop the counts).
2. `rebind`, then `register` (`cudaHostRegister`, §5.3).
3. `residency`: `move_pages` in query mode over every page. Any page off its intended node fails loading, with up
   to 8 samples (offset, expected node, actual node).
4. Count-file layers that were never placed (off-by-N layer numbering) fail loading.
5. Report: per layer, GPU experts and GiB on GPU/CPU; the weighted GPU hit rate of the counts; granularity; GPU
   bytes vs requested; runs re-bound; and "all expert memory verified".

## 5. Memory: `numa_memory.py` (pure Python, ctypes)

### 5.1 Requirements and node detection
GPU memory must be onlined as a NUMA node: GH200 with `NVreg_CoherentGPUMemoryMode=numa`, which is not CDMM.
`detect_numa_nodes` takes the GPU's node from NVML (`nvmlDeviceGetNumaNodeId`). That node must have memory and
no CPUs. The CPU node is the platform's nearest node with CPUs. Anything else fails at startup and names the
requirement. On gh1 the GPU node is 1 (HBM, 95 GiB, all ZONE_MOVABLE) and the CPU node is 0 (Grace).

### 5.2 Allocation (`alloc_placed`)
1. `runs = page_aligned_runs(on_gpu, slab, GRANULARITY)`. Consecutive experts with the same placement are merged.
   Each GPU/CPU boundary is rounded to `GRANULARITY`, and a block shared by a GPU and a CPU expert goes to the GPU,
   so every hot expert is served entirely from HBM.
2. `_mmap_aligned`: an anonymous mapping whose base is `GRANULARITY`-aligned. It over-maps by one block, then
   trims.
3. `madvise(MADV_NOHUGEPAGE)` before anything touches the range. THP is `always` with a 512 MiB PMD, and a huge
   page faulted in early would ignore the later `mbind`.
4. `mbind(MPOL_BIND, MPOL_MF_STRICT | MPOL_MF_MOVE)` per run, through a raw syscall (no libnuma).
5. `madvise(MADV_POPULATE_WRITE)`, so `ENOMEM` is reported at load and not as a later OOM kill.
6. The range is handed to torch as a legacy DLPack `kDLCUDA` capsule and viewed with the parameter's dtype,
   shape and stride. The DLPack deleter is the only release path.

### 5.3 Why `GRANULARITY` is 2 MiB, and why `cudaHostRegister`
- **UVM block consolidation (RT6e–RT8, D14).** With ATS and `uvm_disable_sam_migration=N`, the NVIDIA UVM driver
  manages pageable memory in 2 MiB va_blocks. When kernels read a block that holds pages on both nodes, it moves
  the block's GPU-node pages to the CPU node. This ignores `mbind`, `cudaHostRegister` and
  `cuMemAdvise(SET_PREFERRED_LOCATION)`.
  - Observed: 17–30 HBM pages of a hot expert moved to Grace on 8–10 of 10 repeated Triton reads. It was always
    the GPU pages of the block that straddled a GPU/CPU expert boundary.
  - Fix: boundaries fall on 2 MiB block boundaries, so no block is mixed. After that change, 0 pages were
    misplaced after serving in every e2e run (up to 1.77 M placed pages).
  - `mbind` and `move_pages` still work per 64 KiB system page.
- **`cudaHostRegister`.** On this ATS system it pins nothing (`VmPin` stays 0 kB) and moves no page. It is needed
  only because Triton's launcher validates every pointer with `cuPointerGetAttribute`, which rejects unregistered
  pageable memory ("Pointer argument cannot be accessed from Triton (cpu tensor?)"). It is applied after the last
  `rebind`; `rebind` asserts the mapping is not yet registered.
- **Rejected alternative, D13: a VMM allocator** (`cuMemCreate` DEVICE / HOST_NUMA + `cuMemMap`). It worked
  functionally but was rejected:
  - GPU reads of HOST_NUMA allocations ran at about 89 GB/s, against about 370 GB/s through ATS. BF16 decode on
    held-out docs was 113.0 / 302.5 tok/s, against 196.8 / 989.4 with mmap.
  - Its granularity is also 2 MiB, so experts smaller than 2 MiB could not be placed at all.

  The source is kept in [`gh200/numa_memory_vmm_D13.py.txt`](gh200/numa_memory_vmm_D13.py.txt).

### 5.4 Release
The deleter queues the mapping, synchronizes the device (queued kernels may still read it through ATS), runs
`cudaHostUnregister` if needed, then `munmap`. During CUDA-graph capture, synchronizing is illegal, so unmapping
is deferred to the next allocation. `live_bytes()` is checked to return to 0 by the GH200 unit test's
allocate/free loop.

## 6. Verification

- **CPU unit tests** ([`test_moe_placement.py`](../tests/model_executor/offloader/test_moe_placement.py), 25
  cases):
  - count parsing and rejection;
  - budget → count;
  - both policies, including tie-breaking and the restriction to this rank's experts;
  - `page_aligned_runs` for 4 KiB, 64 KiB and 2 MiB units, slabs that are not page multiples, and sub-unit runs.

  Selection matched the standalone oracle `plan_placement.py` on a 48×128 file (2 policies × 7 budgets,
  0 mismatches).
- **GH200 unit test** ([`gh200/step3_unit_test.py`](gh200/step3_unit_test.py)):
  - node detection;
  - residency after 10 Triton reads;
  - exact H2D, D2D and matmul data;
  - `rebind`, `place_like`;
  - kernel-read bandwidth by node;
  - leak loop.
- **End to end** ([`gh200/e2e_run.py`](gh200/e2e_run.py) + [`e2e_compare.py`](gh200/e2e_compare.py)). Each run
  checks:
  - greedy text and perplexity against `off`;
  - placement equal to the oracle in every layer;
  - the residency check at load, and again over every placed page **after serving**;
  - a shifted count file rejected.

| Model (format, MoE kernel) | Budget | Correctness | Placed pages misplaced after serving |
|---|---|---|---|
| Qwen3-30B-A3B BF16 (FlashInfer CuTe-DSL / Triton) | 27 GiB | texts identical, ppl 4.926954 = off, every logprob delta 0 | 0 / 884,736 |
| Qwen3-30B-A3B-Thinking-FP8 block (Triton) | 13 GiB | texts identical, ppl 4.137862 = off | 0 / 442,368 |
| Qwen3-30B-A3B-GPTQ-Int4 (Humming) | 6 GiB | texts identical; ppl varies run to run with offload off as well (Humming is nondeterministic) | 0 / 221,184 |
| Qwen3.5-122B-A10B-FP8 (Triton; does not fit in HBM) | 60 GiB | texts and ppl 2.678066 identical to whole-tensor UVA | 0 / 1,769,472 |
| gpt-oss-20b MXFP4 (triton_kernels `matmul_ogs`, triton_kernels v3.6.0) | 5 GiB (4.06 effective) | texts identical, ppl 4.911103 = off, every logprob delta 0 | 0 / 160,512 |

## 7. Performance (gh1, 1 × GH200 480GB, decode tok/s)

Counts come from `--enable-return-routed-experts` on a calibration half of the `docs/` chunks. Timing uses the
held-out half, which the counts never saw. The baseline, `uva`, is the existing whole-tensor UVA offload at the
same `--cpu-offload-gb`.

| Model, budget | off (all HBM) | uva whole-tensor | MoE offload | gain over uva |
|---|---|---|---|---|
| Qwen3-30B-A3B BF16, 27 GiB (half the experts), bs1 / bs32 | 241.2 / 1945.3 | 110.2 / 495.1 | 204.5 / 1080.8 | +86 % / +118 % |
| Qwen3.5-122B-A10B-FP8, 60 GiB, bs1 / bs32 | does not fit | 83.1 / 250.9 | 121.4 / 470.9 | +46 % / +88 % |
| Qwen3-30B-A3B FP8, 13 GiB requested (9.16 effective), bs1 / bs32 | 266.6 / 3650.6 | 167.0 / 1110.6 | 231.8 / 1904.1 | (smaller offload) |
| Qwen3-30B-A3B GPTQ, 6 GiB requested (2.03 effective), bs1 / bs32 | 235.4 / 4496 | 183.2 / 1929 | 233.0 / 4072.8 | (smaller offload) |

- **The counts must match the workload.**
  - BF16: the GPU hit rate at 50 % of experts in HBM is 0.909 on the calibration docs and 0.906 on held-out docs.
  - On four generic prompts from another domain it is 0.497, no better than random. Decode speed then falls to
    the whole-tensor level (126.1 / 680.1), but never below it.
  - An in-sample oracle reaches 171.2 / 1129.0 on those prompts.
- **KV cache.** BF16 grows from 20.2 to 47.1 GiB, and bs1 keeps 85 % of all-HBM speed with half the expert bytes
  in Grace.

## 8. Limitations and open issues

1. **2 MiB placement unit.** Experts smaller than 2 MiB share blocks, and mixed blocks go to the GPU, so less is
   offloaded than requested:
   - FP8 30B (`w2` 1.5 MiB): 9.16 of 13 GiB.
   - GPTQ 30B (0.75–1.5 MiB experts): 2.03 of 6 GiB.
   - 122B FP8 (`w2` 3 MiB): +3.05 GB more in HBM than requested, so its KV cache was 134,050 vs 154,530 tokens
     for `uva`.

   The budget is a lower bound on HBM use, not exact. Fix candidate (D15, not implemented): permute each layer's
   physical expert order through `expert_map` so GPU experts are contiguous, which makes the budget exact for any
   expert size.
2. **NUMA-mode GH200 only.** The driver must online GPU memory as a NUMA node with ATS. CDMM or non-coherent
   systems fail at startup. The VMM path that would cover them is too slow on the Grace side (§5.3).
3. **Depends on UVM behaviour.** Correct placement relies on UVM not consolidating unmixed 2 MiB blocks. This was
   verified on driver 620.70.10 with `uvm_disable_sam_migration=N` and `numa_balancing=0`. Other drivers or
   settings could migrate pages; the load-time residency check would catch that at startup, but not during
   serving. `e2e_run.py` checks after serving; vLLM itself does not re-check at runtime.
4. **Static placement.** No runtime re-placement, prefetch or online profiling. Counts from a different domain
   reduce the gain to whole-tensor level (§7).
5. **Formats.**
   - MXFP4 (gpt-oss) works with no offload-specific code (RT10): this vLLM stores the swizzled weights through
     `replace_parameter`, which `place_like` covers. It needs a `triton_kernels` matching this vLLM: the
     container's copy fails even with offload off; triton tag v3.6.0 installed with `pip --target` works. Its
     whole-tensor UVA baseline is a no-op (the swizzle moves the weights back to HBM), so there is no UVA
     comparison for MXFP4.
   - Kernel paths that allocate expert weights anew after loading (non-expert-major layouts such as MoonEP)
     are rejected at load by design.
   - FP8 block needs the Triton MoE backend or another kernel that accepts registered pageable memory. DeepGEMM
     is not built in this container.
6. **Features.**
   - PP > 1, EPLB, sleep mode and non-CUDA platforms are rejected at startup.
   - TP/EP/DP are designed per rank (local slots through `expert_map`, per-rank budget) but untested: gh1 has
     one GPU.
   - Fused shared-expert slots (always on the GPU) were never present in the tested models.
   - Online quantization (meta-device weights) is rejected.
   - Weight reload is untested.
7. **Every MoE layer must have the same expert weight layout.** Heterogeneous MoE layers are rejected.
8. **Not done.**
   - `pre-commit run` was not run.
   - The `tests/test_config.py` addition was not executed (no vLLM install on the development host). Ruff format
     and check passed on the changed files.
   - Benchmarks are from single runs, with no variance measured.

## 9. Comparison with `moe-offload-gh200-1015` (vllm1)

Two implementations of the same goal on the same machine (gh1). vllm1 is documented in its own
`moe_offload/IMPLEMENTATION.md`.

### 9.1 Design

| | vllm1 (`moe-offload-gh200-1015`) | vllm2 (this branch) |
|---|---|---|
| Base | `8f93c6486` | `b338d20` |
| Integration | New `MoEOffloadConfig` (`offload_config.moe`); hook in `RoutedExperts.__init__` after `create_weights`; context manager around each `process_weights_after_loading` in `model_loader/utils.py`; UVA skips placed params | Inside the existing `UVAOffloader`: `wrap_modules` hook, `post_init`, `replace_parameter` hook. No new offloader or config class |
| CLI | `--moe-offload-counts`, `--moe-offload-gpu-experts` / `-per-layer` / `-gpu-budget-gib` (exactly one), `--moe-offload-policy`, `--moe-offload-memory auto\|numa\|egm`, `--moe-offload-numa-rounding gpu-up\|gpu-down` | `--cpu-offload-moe-counts`, `--cpu-offload-moe-policy`; budget = existing `--cpu-offload-gb`; filter = existing `--cpu-offload-params` |
| Budget expressed as | GPU-side (experts or GiB kept in HBM) | CPU-side (GiB moved to Grace, as UVA offload) |
| Allocator | Native C++ op `csrc/placed_memory.cpp` (461 lines; ops.h, torch_bindings, CMake): requires a vLLM build | Pure Python ctypes (`numa_memory.py`, 433 lines): no build |
| Backends | `numa` (mmap + mbind, 64 KiB pages) and `egm` (CUDA VMM, 2 MiB) | `numa` only (mmap + mbind, 2 MiB placement unit); VMM tried and rejected (D13) |
| Placement unit (numa) | System page, 64 KiB | UVM block, 2 MiB (§5.3) |
| Rounding | Option: `gpu-up` or `gpu-down` | Fixed: shared block → GPU |
| Post-load repacks | Re-place any tensor whose storage is no longer placed; hidden-copy guard on `memory_allocated` growth | `place_like` in `replace_parameter` for grown results; `rebind` for same-size layout changes; "not placed after processing" is an error |
| Kernel-owned tensors | triton_kernels storage hook (gpt-oss MXFP4 Hopper layout) | None needed at this base: MXFP4 tensors share the parameter storage (`store_params_in_triton`) |
| Triton pointer check | `cudaHostRegisterPortable` after bind + populate | `cudaHostRegister` after the last `rebind`; on ATS it pins nothing |
| Residency check | At load (`move_pages`); e2e script after generation | At load (`move_pages`); e2e script after serving |
| Release | DLPack deleter → `shared_ptr` owner; per-backend counters | DLPack deleter → device sync, then unmap, deferred during graph capture; `live_bytes()` |
| Code footprint | 13 files, +1615 lines (incl. 461 C++) | 11 files, about +1030 lines Python (incl. tests) |

### 9.2 Results on gh1

The two benchmarks differ, so the numbers are indicative only:
- vllm1: `bench_offload.py`, alpaca prompts, 256 output tokens, batch 1 and 64, offload expressed as the fraction
  of experts kept in HBM.
- vllm2: held-out `docs/` chunks, batch 1 and 32, against whole-tensor UVA at the same budget.

| | vllm1 | vllm2 |
|---|---|---|
| Formats verified e2e | BF16, FP8 block, GPTQ int4 (Humming), MXFP4 gpt-oss-20b (with vendored triton_kernels) | BF16, FP8 block, GPTQ int4 (Humming), MXFP4 gpt-oss-20b (triton_kernels v3.6.0, no MXFP4-specific hook), **Qwen3.5-122B-A10B-FP8** (model larger than HBM) |
| BF16 Qwen3-30B-A3B, half the experts in Grace, bs1 | 4.94 ms TPOT ≈ 202 tok/s (off 4.03 ms ≈ 248) | 204.5 tok/s (off 241.2) |
| Same, large batch | b64: 1268 tok/s (off 3785) | b32: 1080.8 tok/s (off 1945.3) |
| All experts in HBM, mode on | 15 % slower than off at b64 for BF16 (numa); cause unexplained | Not measured (the mode needs `cpu_offload_gb > 0`) |
| Slow-path backend | egm (VMM): ~90 GB/s Grace reads; BF16 0.5 bs1 8.93 ms, b64 337 tok/s | VMM (D13) measured at 89 GB/s, rejected |
| Baseline comparison | Real counts vs random order at the same fraction (b1 4.94 vs 8.05 ms) | Against vLLM's existing whole-tensor UVA offload (+86 % / +118 % BF16) |

Both reached the same core findings independently:
- mmap + mbind memory read through ATS at about 360–370 GB/s;
- VMM HOST_NUMA allocations read at about 90 GB/s;
- Triton needs `cudaHostRegister`;
- `MADV_NOHUGEPAGE` is mandatory;
- placement follows a skewed routing distribution, so real counts beat random placement by a wide margin.

### 9.3 Differences that matter

- **UVM block consolidation.** vllm2 found that UVM moves HBM pages out of 2 MiB blocks that mix GPU and CPU pages
  when kernels read them (§5.3). vllm1 binds at 64 KiB pages, so its boundaries can fall inside a block.
  - vllm1 reported 0 misplaced pages after generation in its e2e runs.
  - vllm2's unit test reproduced the move with repeated Triton reads (8–10 of 10 iterations).
  - So vllm1's placement may drift during long serving. This is untested; a check would run vllm2's
    `gh200/step6e_probe.py` (or `e2e_run.py`'s after-serving check with longer serving) against vllm1's allocator.
  - The cost of vllm2's fix is limitation 1 (budget inexact for experts < 2 MiB). vllm1 is exact to 64 KiB.
- **Hypothesis, untested:** the same consolidation activity could explain vllm1's unexplained 15 % b64 cost with
  every expert in HBM, if some blocks stayed mixed.
- **Footprint.** vllm1 adds a native op and its own config namespace, so it needs a full vLLM build. vllm2 is pure
  Python inside the existing UVA offloader and reuses its options, so it is easier to keep current with upstream.
  vllm1's options are richer: a GPU-side budget in experts or GiB, a rounding choice, and a backend choice.
- **Coverage.** Both cover gpt-oss MXFP4: vllm1 with a triton_kernels storage hook, vllm2 through the generic
  `replace_parameter` hook (this vLLM base routes the swizzled weights through it). vllm1 also has a fallback
  backend for CDMM systems. vllm2 covers a model that does not fit in HBM (Qwen3.5-122B hybrid attention + Mamba) and compares
  against vLLM's own UVA offload, the configuration a user would otherwise run.
- **Guards.** vllm1 detects hidden kernel copies by allocator growth. vllm2 requires every kernel weight to still
  be in placed memory after processing. Both fail loading on a misplaced page.

### 9.4 Assessment: which is better

This assessment was written by the agent that built vllm2, so read it with that bias in mind.

**vllm2 is the better base to continue from, but it is not better on every axis. Two pieces of vllm1 should be
ported into it.**

Reasons for vllm2:
1. **Placement that holds during serving.** This decides the question. The feature's whole point is that hot
   experts stay in HBM. vllm2 found how the driver breaks that (UVM consolidating mixed 2 MiB blocks), fixed it,
   and showed 0 misplaced pages after serving on every model, up to 1.77 M pages. vllm1's 64 KiB boundaries are
   exposed to the same mechanism. Its after-generation checks passed, but they were short runs, and vllm2's probe
   moved pages in 8–10 of 10 repeated reads. A placement that silently drifts loses speed with no error. The
   load-time check cannot see it.
2. **Fit with vLLM.** vllm2 is a mode of the existing UVA offloader: same options, same hook, no new config class,
   no `csrc/` change, about 1000 lines of Python against 1600 lines including 461 of C++. It needs no build, and
   it is measured against the offload a user would otherwise run. That is the design vLLM's contribution rules
   ask for (extend an existing mechanism; minimal footprint), and it is cheaper to keep current with upstream.
3. **Evidence at the scale that matters.** Offload is needed when a model does not fit in HBM. vllm2 verified
   Qwen3.5-122B-A10B-FP8 (118 GiB), with identical outputs and +46 % / +88 % over whole-tensor offload. vllm1's
   models all fit in HBM.

Where vllm1 is better:
1. **Budget precision for small experts.** This is vllm2's largest weakness. For GPTQ int4 30B it offloads only
   2.03 of 6 GiB requested; vllm1 is exact to 64 KiB. Quantized models, where experts are small, are exactly
   where this matters.
2. **Coverage.** vllm1 has an egm fallback for non-NUMA-mode systems. That fallback is slow (about 90 GB/s),
   but it works. Both now run gpt-oss MXFP4; vllm1's storage hook would still matter at a vLLM base whose
   triton_kernels tensors do not share the parameter storage.
3. **Guards and options.** vllm1's hidden-copy guard (allocator growth during weight processing) catches a class
   of kernel that vllm2 would only catch if the kernel's weight is a parameter. vllm1 also offers a GPU-side
   budget and a rounding choice.

Recommended next steps on vllm2:
- D15: permute each layer's physical expert order through `expert_map`, so GPU experts are contiguous. This keeps
  the 2 MiB safety and removes the precision loss: one mixed block per tensor at most.
- Port vllm1's hidden-copy guard (and its triton_kernels storage hook, if a base stops routing MXFP4 weights
  through `replace_parameter`).
- Settle the open question by running vllm2's `step6e_probe.py` against vllm1's allocator. If vllm1's 64 KiB
  placement proves stable under sustained serving, the precision argument would favour vllm1's allocator, and
  only reason 2 would remain for vllm2.

## 10. File map

| Path | Contents |
|---|---|
| `vllm/model_executor/offloader/moe_placement.py` | Pure selection and run construction |
| `vllm/model_executor/offloader/numa_memory.py` | Placed allocator, release, rebind/register, residency |
| `vllm/model_executor/offloader/moe_expert_offload.py` | Planner, placer, verifier, report |
| `vllm/model_executor/offloader/uva.py`, `base.py` | Integration into UVA offload |
| `vllm/config/offload.py`, `vllm/config/vllm.py`, `vllm/engine/arg_utils.py` | Options and validation |
| `vllm/model_executor/utils.py` | `replace_parameter` → `place_like` |
| `tests/model_executor/offloader/test_moe_placement.py`, `tests/test_config.py` | Unit tests |
| `moe_offload/gh200/step*.sh` | GH200 rounds RT1–RT9; outputs in `results/` |
| `moe_offload/gh200/step3_unit_test.py` | GH200 allocator unit test |
| `moe_offload/gh200/e2e_run.py`, `e2e_compare.py` | End-to-end correctness, timing, after-serving residency |
| `moe_offload/gh200/collect_counts.py`, `make_synthetic_counts.py`, `plan_placement.py` | Count collection, synthetic counts, selection oracle |
| `moe_offload/gh200/step6*_probe.py`, `step7_vmm_probe.py`, `numa_memory_vmm_D13.py.txt` | UVM migration diagnosis and the rejected VMM allocator |
