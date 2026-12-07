# Count-based MoE expert offload for GH200 in vLLM: implementation

Branch `moe-offload-gh200-1015` of https://github.com/SuperHotDogCat/vllm. The base is vLLM `8f93c6486`;
the branch was rebased onto that commit to match the NGC PyTorch 2.14 container on gh1.
The verification history, round by round, is in [`MOE_OFFLOAD_PLAN.md`](../MOE_OFFLOAD_PLAN.md).

## 1. What it does

On a GH200, the GPU can read CPU (Grace LPDDR5X) memory in place over NVLink-C2C. This feature uses
that to keep only the *hot* experts of each MoE layer in HBM and leave the *cold* ones in Grace memory.
GPU kernels read those cold experts directly; nothing is copied or prefetched at runtime.

- **Placement is static.** It is decided once at load time from a routing-count file. Nothing moves
  at runtime.
- **The tensor layout is unchanged.** Every expert weight tensor `(E, ...)` stays a single
  contiguous CUDA tensor with the same shape, strides and dtype. Each expert's slab is simply backed
  by HBM pages or Grace pages. Kernels, CUDA graphs and torch.compile need no changes.
- **Freed HBM goes to the KV cache automatically.** vLLM sizes the KV cache from `cudaMemGetInfo`, and
  that only counts the HBM pages that were actually used.
- **The default launch is untouched.** Without `--moe-offload-counts`, every hook is a no-op.

## 2. Usage

```bash
# 1. collect routing counts (offload off); gpt-oss needs a non-monolithic MoE kernel for capture
python moe_offload/gh200/collect_counts.py MODEL counts.json [--moe-backend triton_unfused]

# 2. serve with offload
vllm serve MODEL --moe-offload-counts counts.json --moe-offload-gpu-budget-gib 12
```

| Option | Default | Meaning |
|---|---|---|
| `--moe-offload-counts PATH` | none | JSON `{layer_id: {expert_id: count}}`. Giving it turns the feature on. |
| `--moe-offload-gpu-experts N` | — | Keep the N hottest (layer, expert) pairs in HBM, per GPU. |
| `--moe-offload-gpu-experts-per-layer K` | — | Keep the K hottest experts of every layer. Implies `per-layer`. |
| `--moe-offload-gpu-budget-gib X` | — | Expert budget in GiB, per GPU. Converted to N using the real per-expert size. |
| `--moe-offload-policy global\|per-layer` | `global` | `global` ranks pairs across all layers; `per-layer` takes the same K from each layer. |
| `--moe-offload-memory auto\|numa\|egm` | `auto` | Memory backend (§5). `auto` means numa when available, otherwise egm. |
| `--moe-offload-numa-rounding gpu-up\|gpu-down` | `gpu-up` | Which side gets a page shared by a GPU expert and a CPU expert. |

Exactly one of the three budget options is required, and 0 is allowed. The options live in
`MoEOffloadConfig` ([`vllm/config/offload.py`](../vllm/config/offload.py)) as `offload_config.moe`. They
are registered in [`arg_utils.py`](../vllm/engine/arg_utils.py) through `get_kwargs` and reach every
worker inside `VllmConfig`.

**Count file convention.**
- `layer_id` is the absolute decoder block index, the N in `model.layers.N`.
- `expert_id` is the checkpoint's global logical expert id.

This is the same numbering that `--enable-return-routed-experts` reports. Ids may be ints or integer
strings. Every MoE layer must be listed; experts that are missing count as 0.

## 3. Architecture

```
config / CLI ─► MoEOffloadConfig
                    │
RoutedExperts.__init__ ── create_weights() ──► place_routed_experts(layer)   [allocation hook]
                                                     │
                     placed_experts._ExpertPlacer ◄──┘  (per process, lazily created)
                       ├─ expert_placement.py (pure: parse counts, select, align)
                       └─ torch.ops._C.placed_alloc (csrc/placed_memory.cpp: numa / egm)
checkpoint load ── weight_loader copies into the placed tensors (placement preserved)
process_weights_after_loading(module)
     └─ with expert_placement_context(module): re-place converted tensors + hidden-copy guard
finalize_expert_placement() ── validate counts vs model, page-residency check, startup report
```

Three layers, each with one job:

| Layer | File | Responsibility |
|---|---|---|
| Pure core (no torch, no I/O besides reading the count file) | [`vllm/model_executor/offloader/expert_placement.py`](../vllm/model_executor/offloader/expert_placement.py) | Count parsing and validation, expert selection, byte-run construction, page alignment |
| Integration shell | [`vllm/model_executor/offloader/placed_experts.py`](../vllm/model_executor/offloader/placed_experts.py) | System detection, backend choice, placing tensors, format hooks, guards, report |
| Native memory helper | [`csrc/placed_memory.cpp`](../csrc/placed_memory.cpp), plus `ops.h`, `torch_bindings.cpp`, `CMakeLists.txt` | Builds one virtual range with mixed HBM and Grace backing, and owns its lifetime |

There are four edits to existing vLLM files, each a few lines:
- `routed_experts.py`: one call after `create_weights`.
- `model_loader/utils.py`: the context manager around each `process_weights_after_loading`, plus
  `finalize_expert_placement()` at the end.
- `offloader/uva.py`: the UVA offloader skips params marked `_vllm_expert_placed`.
- `config/__init__.py`: an export.

Core runner, scheduler and engine files are unchanged.

## 4. Load-time flow

### 4.1 Allocation hook
`RoutedExperts` is the shared expert container for every MoE model, so one hook covers all of them
with no per-model work. Right after `quant_method.create_weights()` has allocated the expert params
with `torch.empty` on the GPU, `place_routed_experts(self)` runs:

1. **The first MoE layer builds the process-wide `_ExpertPlacer`.** It:
   - checks for conflicting features (§8);
   - loads and validates the counts;
   - works out this rank's pipeline-parallel layer range;
   - detects the system (§5.3).
2. **Map layers and experts.** The layer id comes from `extract_layer_index(layer.layer_name)`. Local
   expert slots map to global ids through `layer.expert_map`, which handles EP.
3. **Select the GPU experts.** This happens once, at the first layer, over every layer this rank owns:
   - `select_gpu_experts(counts, candidates, N, policy)`.
   - `global`: sort all (layer, expert) pairs by (−count, layer, expert) and take the first N.
   - `per-layer`: take the `N // layers` hottest in each layer. Ties break deterministically.
   - With a GiB budget, N is the budget divided by the real per-expert bytes: the sum over the layer's
     placeable E-leading params of `numel/E × element_size`, at the stored dtype and per-rank slice.
     A later layer with a different per-expert size raises an error.
4. **Mark slots.** `on_gpu[slot]` is set from the selection. Fused shared-expert slots (global id ≥
   the number of logical experts) always stay on the GPU.
5. **Place the tensors.** `place_params(layer)` replaces each placeable parameter `p` with
   `p.data = placed_copy`. The original GPU block goes back to the caching allocator and is reused
   by the next layer, so the extra HBM needed during loading is at most one layer's experts.

Checkpoint loading then copies the shards into the params through the normal `weight_loader`,
directly into the placed memory.

**Placeable** means all of the following:
- the tensor is CUDA and dense (`_is_dense`: its elements cover `[0, numel)` of the storage exactly
  once, in any stride order);
- experts are the outermost dimension of the memory layout (`stride(0) × E == numel`);
- one expert's slab is at least one granule.

Anything else stays in ordinary GPU memory and is counted as "unplaced per-expert tensors kept on GPU"
in the report. This applies, for example, to FP8 block scales and biases smaller than a 64 KiB page.

### 4.2 Building a placed tensor (`_place_tensor`)
1. `slab = numel / E × element_size`.
2. `expert_runs(on_gpu, slab)` merges consecutive experts with the same placement into byte runs
   `[begin, end)`.
3. `align_runs(runs, granularity, rounding)` snaps every GPU/CPU boundary to the backend granularity
   (64 KiB pages for numa on gh1, 2 MiB for egm):
   - `gpu-up` gives a straddling granule to the GPU, so every GPU expert is served entirely from HBM.
     The cost is at most one extra granule of HBM per boundary.
   - `gpu-down` gives it to the CPU, so the budget is a hard bound.
   - The output is contiguous, non-overlapping and granule-aligned. Runs shorter than a granule may
     disappear into a neighbour. Property tests cover this.
4. `alloc_placed_tensor` calls the native op. The result is a uint8 CUDA tensor of the aligned length.
5. View it as `buffer[:nbytes].view(dtype).as_strided(shape, stride)`, then `copy_(t)` from the
   original.
6. Record a `_PlacedTensor` holding:
   - a `StorageWeakRef` to the buffer, so liveness tracks the storage rather than a temporary view;
   - the ranges;
   - the requested and effective GPU bytes;
   - the number of rounded boundaries.

### 4.3 After loading: kernel-format conversions
Many quantization methods repack their weights in `process_weights_after_loading`. When the result
has a new shape or dtype, they rebind `.data` and the placement would be lost. The loader therefore
wraps each call in `expert_placement_context(module)`:

- **Re-placement.** After the call, `place_params(module)` runs again. Any expert tensor whose storage
  is not a live placed buffer gets placed again with the same `on_gpu` mask. This handles Marlin and
  Humming repacks and FP8 requantization. A single `info_once` line names the re-placed tensors and
  the quant method.
- **Kernel-owned tensors (triton_kernels hook).** gpt-oss MXFP4 on SM90 keeps its expert weights
  outside any `nn.Parameter`, inside triton_kernels `Tensor` objects (`obj.storage.data`) in the
  swizzled Hopper layout. `_expert_kernel_tensors` finds every attribute of the layer that has a
  `.storage.data` whose first dimension is E. Each one is placed, checked with
  `torch.equal(placed, original)`, and swapped in with `storage.data = placed`.
  - The Hopper MXFP4 value layout is dense and expert-major (a transposed view, e.g. w13
    `(32, 5760, 1440)` with strides `(8294400, 1, 5760)`), so the generic path applies.
  - A startup `info_once` names the hook, the layout class, the shape, strides and offset, and the
    storage bytes against the view bytes. This is the system log the user asked for.
- **Hidden-copy guard.** `torch.accelerator.memory_allocated()` is compared before and after the call.
  If allocator memory grew by more than max(64 MiB, 25% of the layer's placed bytes), the kernel has
  kept its own GPU copy of the experts that placement cannot see. Loading then fails, naming the quant
  method, the layer and the sizes, and saying "This kernel needs a placement hook."

### 4.4 Finalize (`finalize_expert_placement`, once at the end of `process_weights_after_loading`)
- **Validate counts against the model.** It fails if:
  - the model has no `RoutedExperts` layers;
  - the count file lists a layer in this rank's range that is not a MoE layer;
  - a layer id is ≥ the number of decoder layers (checked at startup);
  - an expert id is ≥ the number of logical experts (checked per layer);
  - a MoE layer is missing from the file (checked per layer).

  Layers outside the decoder stack, such as draft or MTP layers, stay on the GPU with a warning.
- **Page-residency check (numa).** For every live placed range it calls `move_pages(2)` in query mode,
  through a raw syscall with no libnuma, and counts pages that are not on the intended node: GPU
  ranges must be on the HBM node and CPU ranges on the Grace node. Any misplaced page **fails the
  load**; the error gives counts and up to 8 sample offsets.
- **Startup report** via `logger.info`:
  - per layer: experts on GPU out of E, GiB on GPU and on CPU, hit rate (the share of counted routings
    that land on GPU experts);
  - per backend: tensor count, granularity, effective vs requested GPU bytes, boundaries rounded;
  - totals: the weighted hit rate and the GiB of unplaced tensors kept on GPU.

`expert_placement_snapshot()` returns the same information as a dict for the verification scripts.

## 5. Memory backends (`csrc/placed_memory.cpp`)

The op is `placed_alloc(nbytes, device, range_ends, range_on_gpu, backend, cpu_node, gpu_node) -> int`.
- **Range checks.** It re-checks that the ranges are contiguous, non-empty, granule-aligned and cover
  `[0, nbytes)` before any syscall.
- **Return value.** It returns a pointer to a legacy DLPack `DLManagedTensor` (uint8, `kDLCUDA`).
  Python wraps it in a `"dltensor"` capsule and calls `torch.from_dlpack`.
- **Why DLPack.** `torch::stable::from_blob` resolves the device from the pointer with
  `cudaPointerGetAttributes`, which rejects pageable mmap memory. DLPack takes the device from the
  descriptor instead.
- **Release.** The DLPack deleter frees a `PlacedDLPack` that holds a `shared_ptr` owner. This is the
  only release path: memory is freed exactly when the last tensor referencing it dies.
- **Leak counters.** Per-backend mapped and released byte counters (`placed_memory_stats`) make leaks
  visible; the tests check that they return to zero.

Every syscall and driver call is checked. Error messages name the call, the address range, the length,
the node or device, and errno or the CUDA error string. `ENOMEM` from populate is flagged as "a bound
NUMA node is out of memory".

### 5.1 `numa` (default on GH200 in NUMA mode)
1. `mmap` an anonymous private mapping.
2. `madvise(MADV_NOHUGEPAGE)`. THP is `always` on gh1 with a 512 MiB PMD. A huge page faulted in before
   binding would keep its node while `mbind` still reports success.
3. `mincore`: assert that no page is resident yet.
4. For each range, `mbind(MPOL_BIND, MPOL_MF_STRICT | MPOL_MF_MOVE)` to the HBM node (GPU ranges) or
   the Grace node (CPU ranges).
5. `madvise(MADV_POPULATE_WRITE)` faults every page in under its policy before any data is written.
   Kernels older than 5.14 fall back to touching each page.
6. `cudaHostRegister(p, len, cudaHostRegisterPortable)`. ATS alone already lets kernels read the
   memory, but Triton's launcher validates every pointer with `cuPointerGetAttribute`, which fails for
   unregistered pageable memory. Registering after binding and populating keeps the pages on their
   nodes; measured read bandwidth is unchanged (≈2840 GB/s on HBM, ≈360 GB/s on Grace).
7. Teardown: `cudaHostUnregister`, then `munmap`.

The granularity is the system page size (64 KiB on gh1). HBM-node pages show up in `cudaMemGetInfo`,
which is how the KV-cache sizing sees the saving.

### 5.2 `egm` (fallback: CUDA VMM)
1. `cuMemAddressReserve` the whole range.
2. For each range, `cuMemCreate` with location `DEVICE` (GPU) or `HOST_NUMA` (Grace), then `cuMemMap`
   and `cuMemRelease` (the mapping keeps the memory alive).
3. `cuMemSetAccess` read/write for the device.

Driver entry points are resolved at runtime, with no link against libcuda. The granularity is the
larger of the two minimum granularities: 2 MiB on gh1. Teardown is `cuMemUnmap` per range, then
`cuMemAddressFree`. egm ranges are not page-checked, because the driver pins them.

### 5.3 Backend choice
`placed_device_numa(device)` returns the GPU's NUMA node (only in `NumaConfig == NumaNode` mode), the
host NUMA node, `pageableMemoryAccess` and `pageableMemoryAccessUsesHostPageTables`. numa is usable
only if all of these hold:
- the GPU has a NUMA node;
- that node has memory and no CPUs, according to `/sys/devices/system/node`;
- ATS is on.

`auto` picks numa when it is usable and egm otherwise. An explicit `numa` on a system that cannot
support it raises an error with the reason. The choice, the reason and the granularity are logged
once.

## 6. Format coverage (verified on gh1)

| Format | Test model | MoE kernel | Mechanism |
|---|---|---|---|
| BF16 | Qwen3-30B-A3B-Instruct | Triton fused_moe | params placed at creation |
| FP8 block | Qwen3-30B-A3B-Thinking-FP8 | Triton fused_moe | params placed at creation; small scales stay on GPU |
| int4 GPTQ | Qwen3-30B-A3B-GPTQ-Int4 | Humming WNA16 | repacked params re-placed after conversion |
| MXFP4 | gpt-oss-20b | triton_kernels matmul_ogs | triton_kernels storage hook; **numa only** |

Notes:
- **BF16 kernel switch not needed.** The automatic switch from FlashInfer CuTe-DSL to Triton (approved
  as Q2) was not implemented: at this base the SM90 default kernel for BF16 is already Triton.
- **gpt-oss on egm is refused at load.** With triton_kernels, egm memory produced garbage (ppl 2732)
  or illegal memory accesses even with every expert in HBM, while numa is exact. Loading therefore
  raises an error pointing to `--moe-offload-memory numa`.

## 7. Correctness and verification

- **Unit tests** in [`tests/model_executor/offloader/test_expert_placement.py`](../tests/model_executor/offloader/test_expert_placement.py),
  21 tests, run on CPU:
  - both selection policies, deterministic tie-breaking, restriction to this rank's candidates;
  - count-file parsing and rejection of malformed files;
  - `align_runs` with 4 KiB and 64 KiB pages under both rounding rules, sub-page runs and random
    invariants;
  - `_is_dense`.

  `moe_offload/gh200/compare_with_oracle.py` also checks selection against the standalone planner
  `plan_placement.py`.
- **Native helper** (`moe_offload/gh200/helper_test.py`, on gh1):
  - data is exact on both backends;
  - residency is exact;
  - mapped and released counters return to zero, and HBM drift is zero over load/free loops;
  - placed memory lives exactly as long as its storage.
- **End to end** (`e2e_check.py` + `compare_e2e.py`, run by step3): each of the four models was loaded
  with offload off and with offload on (numa). Every check passed:
  - greedy output identical (8/8) and perplexity identical;
  - effective placement equal to the oracle, 0 misplaced pages after generation;
  - all placed memory released when the engine is deleted;
  - the launch without offload options unchanged.

| Model | HBM at weights loaded, off → on | Grace-resident experts | KV-cache blocks, off → on |
|---|---|---|---|
| gpt-oss-20b | 14.95 → 10.71 GiB | 4.43 GiB | 176755 → 188310 |
| Qwen3-30B-A3B-GPTQ-Int4 | 17.55 → 10.79 GiB | 6.75 GiB | 42181 → 46754 |
| Qwen3-30B-A3B-Thinking-FP8 | 30.96 → 17.30 GiB | 13.50 GiB | 32768 → 42053 |
| Qwen3-30B-A3B-Instruct (BF16) | 58.51 → 31.47 GiB | 27.00 GiB | 13829 → 32264 |

## 8. Compatibility

| Feature | Status |
|---|---|
| KV-cache sizing, CUDA graphs, torch.compile (all on by default) | Compatible, verified e2e. Pointers are fixed before capture. |
| UVA offload (`--cpu-offload-gb`) | Compatible. UVA skips placed params. |
| Prefetch offload | Rejected at config time. |
| EPLB, elastic EP, sleep mode, pre-processed (IPC) weight loading | Rejected at startup with the reason. |
| TP / EP / PP / DP | Designed for: per-rank slices, local experts through `expert_map`, the PP layer range, and per-process state. **Untested** (gh1 has one GPU). |
| Weight reload (in-place copy) | Should keep the placement. Untested. |

## 9. Performance (Qwen3-30B-A3B BF16 / gpt-oss-20b, gh1)

Decode benchmark: `bench_offload.py`, with 256 output tokens on an alpaca slice disjoint from the
calibration slice. Counts come from 512 alpaca prompts. `fraction` is the share of (layer, expert)
pairs kept in HBM.

| Config | BF16 TPOT b1 (ms) | BF16 tok/s b64 | gpt-oss TPOT b1 (ms) | gpt-oss tok/s b64 |
|---|---|---|---|---|
| off | 4.03 | 3785 | 2.98 | 8861 |
| real counts 1.0 (numa) | 4.21 | 3227 | 2.95 | 8695 |
| real counts 1.0 (egm) | 4.06 | 3784 | — | — |
| real counts 0.75 | 4.30 | 2782 | 2.98 | 7580 |
| real counts 0.5 | 4.94 | 1268 | 3.19 | 4545 |
| random order 0.5 | 8.05 | 987 | 4.03 | 3998 |
| real counts 0.5 (egm) | 8.93 | 337 | — | — |
| real counts 0.25 | 7.23 | 739 | 3.85 | 3088 |
| real counts 0.0 | 12.75 | 516 | 5.46 | 2142 |

- **Counts matter.** At 0.5, BF16 has a hit rate of 0.846 with real counts against 0.490 with random
  placement.
- **Batch size matters.** Batch-1 decode tolerates offload well. Batch 64 touches many more experts per
  step and becomes bound by Grace bandwidth.
- **egm is a poor fallback once experts are offloaded.** It reads Grace memory about 4× slower (90 vs
  360 GB/s).

## 10. Known limitations and open issues

1. **numa costs up to 15% at batch 64 with every expert in HBM** (BF16 e2e: 3227 vs 3785 tok/s;
   gpt-oss: 2%). egm, which maps in 2 MiB pieces, has no such cost.
   - Kernel-level probes found no overhead at 4.7 GiB and about 5% at 16 layers, which is within run
     noise. The 32-layer probe was invalid because the HBM node was nearly full.
   - The leading hypothesis is translation cost from 64 KiB system pages over a large footprint. It
     is unconfirmed.
2. **Hybrid VMM + system-page mapping is not feasible on this driver.** The idea was HBM through VMM
   2 MiB pages and Grace through system pages, in one virtual range. Mapping system pages with
   `MAP_FIXED` inside a CUDA reservation gives "invalid argument" on use, and `cuMemAddressReserve`
   ignores a fixed address inside a hole.
3. **No large folios.** The RHEL 5.14 kernel has no per-size mTHP, and its PMD THP is 512 MiB.
4. **egm is refused for triton_kernels formats** (gpt-oss MXFP4).
5. **Environment notes.**
   - The NGC container's site-packages `triton_kernels` is incompatible with vLLM's vendored v3.5.1
     copy; the scripts alias the vendored copy (`vllm_triton_kernels_fix.py`).
   - Routed-expert capture for gpt-oss needs `--moe-backend triton_unfused`.
6. **Placement is static.** There is no runtime re-placement, no prefetch and no online profiling. A
   count file from a very different workload lowers the hit rate.
7. **Leftover markers.** `_vllm_host_resident` is set on placed params but nothing reads it at this
   base; it is informational.

## 11. File map

| Path | Contents |
|---|---|
| `csrc/placed_memory.cpp` | numa and egm allocators, DLPack hand-off, granularity, device NUMA query, counters |
| `vllm/model_executor/offloader/expert_placement.py` | Pure selection and alignment core |
| `vllm/model_executor/offloader/placed_experts.py` | Placer, hooks, guards, report, snapshot |
| `vllm/config/offload.py`, `vllm/engine/arg_utils.py` | `MoEOffloadConfig` and the CLI |
| `tests/model_executor/offloader/test_expert_placement.py` | Unit tests |
| `moe_offload/gh200/step*.sh` | GH200 verification rounds 1–10; results go to `results/` (gitignored) |
| `moe_offload/gh200/build.sh` | SM90-only build; refreshes `.deps` when dependency pins change |
| `moe_offload/gh200/collect_counts.py` | Builds a count file from `--enable-return-routed-experts` |
| `moe_offload/gh200/bench_offload.py`, `summarize_bench.py` | Decode benchmark and summary tables |
| `moe_offload/gh200/e2e_check.py`, `compare_e2e.py`, `helper_test.py` | Correctness checks |
| `moe_offload/gh200/probe_*.py` | Probes: environment, Triton/TMA access, hybrid mapping and page size |
| `moe_offload/gh200/make_synthetic_counts.py`, `plan_placement.py`, `compare_with_oracle.py` | Synthetic counts and the selection oracle |
