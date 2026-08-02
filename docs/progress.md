# Progress

## Current Status

The project has a working local open-source HDL flow, a verified
frozen-inference RTL primitive, reusable qlinear/RMSNorm engines, and generated
RTL/testbench flows for real SmolLM2 checkpoint tensor slices. Generated op IRs
include a default single-chip `device_topology` and `placement` scaffold so
one-chip and future multi-chip flows share the same contract. A first canonical
graph IR skeleton is emitted and validated for generated composition, including
block partition metadata and local edge transport fields. A two-block graph
partition example is also generated and validated, with a packetized
hidden-state edge from `chip0` to `chip1`. A plan-only SmolLM2
transformer-block graph is generated and validated before full-block RTL, and a
Python reference trace for that planned block is generated from real SmolLM2
layer-0 tensors. The attention-input side now has calibrated q_proj/k_proj/v_proj
projection slices, a composed scheduled QKV slice that reuses one
attn_norm/bridge stage, and a generated RoPE/KV-cache/single-token attention
boundary. The attention boundary now supports both the first 64-row head slice
and a 576-row attention-output shape target that repeats the generated value
head under the token-position-0 grouped-attention contract. A full-KV target now
generates 64 q rows plus all 192 k/v rows and routes all 3 value heads into the
576-row grouped-attention output. These generated targets pass validation,
simulation, lint, memory-preservation, and ECP5 block-RAM mapping. The first
64-row `o_proj` slice now consumes the calibrated attention vector and also
passes validation, simulation, lint, memory-preservation, and ECP5 block-RAM
mapping. The `o_proj` path now also has 128-row and full-576-row shape targets.
The full-width `o_proj` path now applies per-row output requantization, and the
attention residual add consumes it plus the original hidden input as a
trace-validated q8 residual handoff. The post-attention `mlp_norm` stage now
consumes that generated residual, runs the serialized RMSNorm engine, and emits
a calibrated q8 MLP input handoff. The scheduled MLP projection pair now
consumes that `mlp_norm` output and emits full 1536-row `gate_proj` and
1536-row `up_proj` trace-validated q8 outputs. A generated SwiGLU activation
now consumes those full gate/up vectors and emits a trace-validated 1536-row q8
MLP activation handoff. The full `down_proj` now consumes that generated SwiGLU
output and emits a trace-validated 576-row q8 MLP output handoff. The final
MLP residual add now consumes the generated attention residual and generated
`down_proj` output, producing a trace-validated `hidden_out` handoff for the
full 576-row block output. A block-level aggregate artifact now ties the staged
slice IRs together under one generated `hidden_in -> hidden_out` contract. M5
now has a tiny partition-aware autoregressive model that generates a checked
token sequence while preserving the multi-chip shape: local weights on two
logical chips and a packetized hidden-state edge between them.

Current runnable checks:

```bash
make sim
make lint
make synth
make all
make generated-all
make smollm2-linear-all
make rmsnorm-all
make rmsnorm-serial-all
make smollm2-rmsnorm-all
make smollm2-composed-all
make smollm2-partition-all
make smollm2-block-plan-all
make smollm2-block-trace-all
make smollm2-block-slice-all
make smollm2-block-full-row-all
make smollm2-block-calibration-all
make smollm2-block-k-calibration-all
make smollm2-block-v-calibration-all
make smollm2-block-calibrated-rows-all
make smollm2-block-calibrated-k-rows-all
make smollm2-block-calibrated-v-rows-all
make smollm2-block-qkv-all
make smollm2-block-qkv-kvfull-all
make smollm2-block-attention-input-all
make smollm2-block-attention-full-all
make smollm2-block-attention-kvfull-all
make smollm2-block-attention-calibration-all
make smollm2-block-o-proj-all
make smollm2-block-o-proj-rows128-all
make smollm2-block-o-proj-full-all
make smollm2-block-o-proj-calibration-all
make smollm2-block-o-proj-full-perrow-all
make smollm2-block-attention-residual-all
make smollm2-block-mlp-norm-all
make smollm2-block-mlp-proj-all
make smollm2-block-mlp-proj-full-all
make smollm2-block-swiglu-all
make smollm2-block-down-proj-all
make smollm2-block-mlp-residual-all
make smollm2-block-aggregate-all
make tiny-autoregressive-all
make tiny-autoregressive-serial-all
make tiny-autoregressive-serial-rom-all
```

Verified most recently:

```bash
make tiny-autoregressive-serial-rom-all
```

Result:

- Icarus simulation passed.
- Verilator lint passed.
- Yosys synthesis passed.
- Static hand-written qlinear block passed.
- Generated sample qlinear block passed.
- Generated SmolLM2 tensor-slice qlinear block passed.
- Linear IR validation passed for sample and SmolLM2 tensor-slice artifacts.
- Static RMSNorm approximation passed simulation, lint, and synthesis.
- Serialized static RMSNorm approximation passed simulation, lint, and
  synthesis.
- Generated serial SmolLM2 RMSNorm scale-slice path passed IR validation,
  simulation, lint, and `synth -noabc`.
- Generated composed SmolLM2 slice path passed IR validation, simulation, lint,
  and `synth -noabc`.
- Generated two-block graph partition example passed graph IR validation.
- Plan-only SmolLM2 transformer-block graph passed validation.
- SmolLM2 transformer-block Python reference trace passed validation.
- Generated dimension-sliced `attn_norm -> q_proj` block RTL slice passed IR
  validation, simulation, Verilator lint, and `synth -noabc`.
- Generated full-input single-row `attn_norm -> q_proj` path passed IR
  validation, simulation, Verilator lint, and `synth -noabc`.
- Full-row hardware-style output is `[-20]`; Python trace q8 checkpoint row 0
  is `[-58]`, so the current integer approximation is outside the q8 tolerance
  and needs calibration before expanding rows.
- q_proj/k_proj/v_proj calibration reports pass validation. Current
  hardware-feasible settings use RMSNorm bridge `mul=2, shift=0`; q_proj uses
  qlinear `mul=311, shift=17`, k_proj uses `mul=275, shift=17`, and v_proj uses
  `mul=677, shift=18`.
- Generated calibrated full-input row target passed validation, simulation, and
  Verilator lint. It emits `[-60]` for row 0 versus trace q8 `[-58]`.
- A combinational `memory_array` q_proj weight storage mode was added for the
  calibrated row. It works in Icarus and Verilator, but Yosys synthesis still
  did not complete in a practical time. The next backend needs a synchronous
  ROM/read-latency contract rather than another combinational wrapper storage
  form.
- A synchronous-read qlinear engine and `readmemh_sync` q_proj storage backend
  were added. The generated wrapper now serializes the RMSNorm-to-qlinear bridge
  so calibrated scaling uses one bridge multiplier across 576 elements instead
  of 576 parallel multipliers. This passes validation, simulation, and lint, but
  generic `synth -noabc` still does not complete in a practical time; the next
  synthesis step needs a memory-preserving Yosys flow or mapped memory primitive.
- A calibrated-row memory-preservation check was added. It runs Yosys through
  `memory -nomap`, emits JSON stats, and validates that the generated q_proj ROM
  remains as a `$mem_v2` cell in `block_slice_generated`.
- An ECP5 memory-mapping check was added. It runs `synth_ecp5` through
  `coarse:map_ffram`, emits JSON stats, and validates that the generated q_proj
  ROM maps to one `DP16KD` block RAM.
- Fixed-point Python reference requantization now matches RTL arithmetic-right
  shift semantics instead of using host `round()`. This matters for negative
  calibrated outputs when expanding past row 0.
- The calibrated q_proj row target is now parameterized by
  `SMOLLM2_BLOCK_CALIBRATED_ROWS`. The default target covers 64 full-input rows,
  passes validation, simulation, lint, generic memory preservation, and ECP5
  memory mapping, and maps q_proj weights to sixteen `DP16KD` block RAMs.
- The generated projection slice now accepts `--projection q_proj|k_proj|v_proj`.
  The 64-row q_proj/k_proj/v_proj targets all pass validation, simulation, lint,
  generic memory preservation, and ECP5 memory mapping with projection-specific
  qlinear requantizer settings.
- A scheduled QKV projection slice now reuses one attn_norm/bridge stage, then
  runs q_proj, k_proj, and v_proj sequentially with separate synchronous ROMs.
  It validates 192 concatenated q/k/v int8 outputs, passes simulation and
  Verilator lint, preserves three `$mem_v2` memories under Yosys
  `memory -nomap`, and maps to forty-eight ECP5 `DP16KD` block RAMs.
- A generated attention-input continuation now wraps QKV and makes the
  token-position-0 RoPE/KV-cache boundary explicit. It validates 256 concatenated
  q_rope/k_cache/v_cache/attention int8 outputs, checks the KV-cache write pulse
  and position, passes simulation and Verilator lint, preserves the inherited
  three `$mem_v2` memories, and maps the inherited QKV ROMs to forty-eight ECP5
  `DP16KD` block RAMs.
- The attention-input exporter now parameterizes `attention_rows`. The new
  full-shape attention target validates 768 concatenated
  q_rope/k_cache/v_cache/attention int8 outputs: 64 generated q rows, 64 k rows,
  64 v rows, and a 576-row single-token attention vector produced by repeating
  the generated value head. It passes simulation, lint, hierarchical
  memory-preservation, and ECP5 block-RAM mapping checks.
- The QKV exporter now supports heterogeneous projection row counts. The
  KV-full target generates q=64, k=192, and v=192 rows, validates 448
  concatenated q/k/v outputs, passes simulation and lint, preserves three
  `$mem_v2` memories, and maps to 112 ECP5 `DP16KD` block RAMs.
- The KV-full attention target consumes q=64/k=192/v=192 and emits a calibrated
  576-row grouped-attention output from all 3 value heads. It validates 1024
  concatenated q_rope/k_cache/v_cache/attention outputs, passes simulation and
  lint, preserves three `$mem_v2` memories hierarchically, and maps to 112 ECP5
  `DP16KD` block RAMs. With attention-output requantizer `mul=2, shift=0`, the
  generated attention output is much closer to the trace checkpoint: max q8
  delta is 5, mean abs delta is 1.5729166666666667, and 450/576 rows are within
  abs <= 2.
- The attention calibration report summarizes deltas by output head and KV head,
  and searches fixed-point attention-output requantizers. The first report found
  `mul=2, shift=0`; after that scale is applied in generated RTL, the report
  confirms identity is the best remaining global requantizer and the calibrated
  output stays at mean abs q8 error 1.5729166666666667, max abs error 5, and
  450/576 rows within tolerance.
- The first generated `o_proj` slice consumes the calibrated 576-row attention
  vector and emits 64 output rows. It calibrates qlinear output to
  `mul=291, shift=17`, validates generated accumulators and outputs, passes
  simulation and lint, preserves one `$mem_v2` memory, maps to 16 ECP5
  `DP16KD` block RAMs, and is trace-close with mean abs q8 error 0.515625,
  max abs error 2, and 64/64 rows within abs <= 2.
- The 128-row `o_proj` target keeps the same `mul=291, shift=17` calibration,
  passes sim/lint/memory checks, maps to 32 ECP5 `DP16KD` block RAMs, and stays
  trace-close with mean abs q8 error 0.546875, max abs error 2, and 128/128 rows
  within abs <= 2.
- The full 576-row `o_proj` shape target passes validation, simulation, lint,
  memory preservation, and ECP5 memory mapping with 144 `DP16KD` block RAMs.
  Its global calibration changes to `mul=1629, shift=18`; it is structurally
  correct but not trace-tight yet: mean abs q8 error 0.8715277777777778, max
  abs error 12, and 562/576 rows within abs <= 2.
- The full-width `o_proj` calibration report shows that per-row fixed-point
  requantization is enough to recover trace tolerance: mean abs q8 error
  improves to 0.08506944444444445, max abs error improves to 2, and 576/576
  rows are within abs <= 2 using 23 unique `(multiplier, shift)` pairs.
- The full-width per-row `o_proj` RTL target applies that table with
  `rtl/qlinear_sync_engine_row_requant.sv`. It passes validation, simulation,
  lint, memory preservation, and ECP5 memory mapping; the ECP5 target maps to
  146 `DP16KD` block RAMs, including the weight ROM plus small scale tables.
- The attention residual target adds the original hidden input and full-width
  per-row `o_proj` output with a calibrated two-input fixed-point residual
  requantizer. It uses `hidden_multiplier=1979`, `o_proj_multiplier=1304`, and
  `shift=11`; it passes validation, simulation, Verilator lint, and generic
  Yosys synthesis with mean abs q8 error 0.5260416666666666, max abs error 2,
  and 576/576 rows within abs <= 2.
- The post-attention `mlp_norm` target consumes the generated attention
  residual, runs `rtl/rmsnorm_serial_engine.sv` with the real
  `post_attention_layernorm.weight` vector, then applies a calibrated q8 output
  requantizer `mul=29, shift=5`. It passes validation, simulation, Verilator
  lint, and generic Yosys synthesis with mean abs q8 error 1.1822916666666667,
  max abs error 2, and 576/576 rows within abs <= 2.
- The first MLP projection target consumes the generated `mlp_norm` output and
  runs scheduled ROM-backed `gate_proj` then `up_proj` qlinear slices, 64 rows
  each. `gate_proj` uses output requantizer `mul=1009, shift=18`; `up_proj`
  uses `mul=1863, shift=19`; both use generated per-row accumulator bias
  calibration through the existing qlinear bias port. It passes validation,
  simulation, Verilator lint, generic memory preservation, and ECP5 memory
  mapping. The generated 128-output handoff exactly matches the trace q8
  checkpoints for the covered rows, and the two weight ROMs map to 32 ECP5
  `DP16KD` block RAMs.
- The full-shape MLP projection target expands that scheduled gate/up pair to
  1536 rows each. `gate_proj` uses output requantizer `mul=4089, shift=19`;
  `up_proj` uses `mul=2777, shift=19`; both retain per-row accumulator bias
  calibration through the existing qlinear bias port. It passes validation,
  simulation, Verilator lint, generic memory preservation, and ECP5 memory
  mapping. The generated 3072-output handoff exactly matches both full q8 trace
  checkpoints, preserves four `$mem_v2` memories under Yosys `memory -nomap`,
  and maps the two full projection ROMs to 768 ECP5 `DP16KD` block RAMs.
- The generated SwiGLU target consumes full generated gate/up q8 vectors and
  applies a 256-entry signed gate-SiLU lookup table followed by an integer
  multiply with `up_proj`. It passes validation, simulation, and Verilator lint
  with mean abs q8 error 0.49609375, max abs error 1, and 1536/1536 rows within
  abs <= 2. Generic Yosys synthesis of the current element-parallel wrapper was
  interrupted after several minutes; the next synthesis-oriented SwiGLU backend
  should serialize the LUT/multiply schedule.
- The generated `down_proj` target consumes the full generated SwiGLU q8 vector
  and runs a ROM-backed 1536-input x 576-output qlinear slice. It uses output
  requantizer `mul=1845, shift=19` plus per-row accumulator bias calibration
  through the existing qlinear bias port. It passes validation, simulation,
  Verilator lint, generic memory preservation, and ECP5 memory mapping. The
  generated 576-output handoff exactly matches the full q8 trace checkpoint,
  preserves two `$mem_v2` memories under Yosys `memory -nomap`, and maps the
  weight ROM to 384 ECP5 `DP16KD` block RAMs.
- The generated final MLP residual target consumes the generated attention
  residual and generated `down_proj` output, applies a calibrated two-input
  fixed-point residual requantizer with `hidden_multiplier=1755`,
  `o_proj_multiplier=15944`, and `shift=14`, and emits the final
  `hidden_out` handoff. It passes validation, simulation, Verilator lint, and
  generic Yosys synthesis with mean abs q8 error 0.5243055555555556, max abs
  error 1, and 576/576 rows within the final abs <= 4 tolerance.
- The generated block aggregate target records the 15-node planned block and
  the 9 generated stage IR/artifact sources from QKV through final MLP
  residual. It emits `smollm2_block_generated.sv` as a block-level
  reference-vector contract wrapper, validates the final hidden-state trace
  deltas, and passes simulation, Verilator lint, and generic Yosys synthesis.
- The first M5 tiny autoregressive target emits a two-layer deterministic
  decoder-style model with vocab size 16, hidden size 8, and four generated
  token steps. It keeps layer weights local to two logical chips and sends an
  8-byte signed hidden-state packet from `chip0` to `chip1` each token step.
  It passes artifact validation, Icarus simulation, Verilator lint, and generic
  Yosys synthesis, generating token sequence `[12, 9, 6, 6]` from seed token
  `3`.
- The tiny autoregressive target now also emits a serialized backend with a
  clocked `start`/`busy`/`done` interface. It reuses one MAC path across
  embedding-fed layer0, packet-fed layer1, and lm_head/argmax scheduling. It
  passes simulation, lint, and generic Yosys synthesis, producing the same
  `[12, 9, 6, 6]` token sequence in 1186 cycles while reducing generic
  synthesis size from 198381 cells to 19441 cells.
- The tiny serialized backend now has an explicit local ROM variant. The
  exporter emits `chip0_embedding.mem`, `chip0_block0_weight.mem`,
  `chip1_block1_weight.mem`, and `chip1_lm_head_weight.mem`, with ownership
  recorded in the artifact memory manifest. The ROM-backed serial target
  produces the same `[12, 9, 6, 6]` sequence in 1186 cycles, passes simulation,
  lint, memory preservation, ECP5 coarse memory checking, and generic
  synthesis, preserves 7 `$mem_v2` cells under Yosys `memory -nomap`, validates
  7 `$mem_v2` cells and 0 `DP16KD` cells at the ECP5 coarse memory boundary,
  and reduces generic synthesis size to 6550 cells after memory
  inference/optimization.
- The tiny artifact and IR schedule now record serial-ROM bandwidth explicitly:
  264 int8 reads per generated token, 1056 total int8 reads over four token
  steps, and 32 bytes of `chip0 -> chip1` hidden-state packet traffic.
- A scaled tiny local-memory probe was added. It keeps the same chip0/chip1
  ownership split, raises the default probe dimensions to vocab 512 and hidden
  128, stores 163840 int8 values across the four local memories, records 98432
  int8 reads per generated token and 393728 total int8 reads over four steps,
  passes validation/simulation/lint, and maps the synchronous ROMs to 74 ECP5
  `DP16KD` block RAMs.
- The scaled probe now records explicit banking metadata: one bank per logical
  memory, one read port per bank, two concurrent read ports per logical chip,
  four probe reads per enabled cycle, and a minimum read-cycle floor of 24608
  cycles per token at the declared ports.
- The scaled probe now records a serialized arbitration profile for one read
  issue port per logical chip. Under that constraint `chip1` is the bottleneck
  at 81920 cycles per token, `chip0` has 65408 idle cycles per token, and the
  four-step scaled schedule takes 327680 arbitration cycles. Memory-tier
  metadata marks local FPGA BRAM as the active tier and reserves board-memory
  and inter-chip-link tiers for later latency/bandwidth models.
- The scaled probe RTL now exposes the arbitration profile with
  `arb_start`/`arb_busy`/`arb_done`, `arbitration_cycles`, per-chip issue
  counters, and per-chip idle counters. The generated testbench validates the
  full sequencer run: 327680 cycles, 66048 `chip0` issues, 327680 `chip1`
  issues, 261632 `chip0` idle cycles, and zero `chip1` idle cycles.
- The scaled probe RTL now exposes memory-tier projections through
  `tier_select` and projected cycle outputs: local BRAM 327680 cycles, board
  memory 2621440 cycles, and inter-chip hidden-packet transport 8192 cycles.
- A larger-model capacity planner was added. `make capacity-planner-all`
  generates JSON and Markdown reports for 8B 4-bit, 27B 4-bit, and 27B 8-bit
  under 16 GiB board-memory partitions, 1024 KiB FPGA BRAM partitions, and 12%
  metadata/scale overhead. The estimates are 4.17 GiB, 14.08 GiB, and 28.16
  GiB respectively, with BRAM-only storage requiring 4273, 14420, and 28840
  partitions.
- The larger-model planner now includes explicit BRAM tile residency. With a
  1024 KiB tile and 16 GB/s board-memory bandwidth, one tile load is 66 us.
  The 27B 4-bit case needs 3605 tile loads per compute partition and amortizes
  to 14.76 ms/token at 16x tile reuse; the 27B 8-bit case needs 7210 tile
  loads and amortizes to 29.53 ms/token.
- The planner now includes concrete BRAM tile reuse schedules. The default
  `batch_4_sequence_4` schedule processes 16 token slots per tile sweep,
  counts whole-tile load padding, and estimates 14.87 ms/token for 27B 4-bit
  and 29.74 ms/token for 27B 8-bit.
- Alternate generated parallel RMSNorm schedule passed IR validation,
  simulation, and lint in `/tmp`.
- Generated linear and RMSNorm IR placement validation passed for default
  single-device placement.

## Implemented Files

- `rtl/qlinear_static.sv`
  Sequential frozen signed int8 linear layer with int32 accumulation and int16
  quantized output.

- `rtl/qlinear_engine.sv`
  Reusable qlinear datapath/control engine. It requests model-specific
  `weight_value` and `bias_value` through row/column query outputs; generated
  wrappers provide the frozen constants. Row and column address widths are now
  parameterized so full 576-wide projections are addressable. Output
  requantization now supports a fixed-point multiplier plus right shift, with
  multiplier `1` preserving the older arithmetic-shift behavior.

- `rtl/qlinear_sync_engine.sv`
  Synchronous-read variant of qlinear for ROM-backed weights. It separates
  weight address issue from MAC consumption and tolerates registered weight
  reads.

- `rtl/qlinear_sync_engine_row_requant.sv`
  Synchronous-read qlinear variant with per-row output requantizer inputs for
  calibrated full-width projections.

- `rtl/rmsnorm_static.sv`
  Static 4-wide fixed-point RMSNorm approximation. It uses frozen Q8 scale
  weights, computes mean square, approximates the RMS denominator as a
  power-of-two shift, and emits signed int16 outputs.

- `rtl/rmsnorm_serial_static.sv`
  Serialized 4-wide fixed-point RMSNorm approximation. It uses the same
  power-of-two denominator approximation as `rmsnorm_static`, but computes the
  reduction and output elements across cycles to reduce combinational area.

- `rtl/rmsnorm_engine.sv`
  Reusable RMSNorm approximation engine. Generated wrappers provide frozen
  packed Q8 scale weights.

- `rtl/rmsnorm_serial_engine.sv`
  Reusable serialized RMSNorm approximation engine. Generated wrappers provide
  frozen packed Q8 scale weights, and the engine exposes `start`, `busy`, and
  `done` for latency-visible composition.

- `sim/tb_qlinear_static.sv`
  Testbench with two checked input/output cases and waveform dump.

- `sim/tb_rmsnorm_static.sv`
  Testbench with two checked RMSNorm approximation cases.

- `sim/tb_rmsnorm_serial_static.sv`
  Testbench with the same two checked RMSNorm approximation cases for the
  serialized implementation.

- `Makefile`
  Provides static qlinear, generated sample, generated SmolLM2 tensor-slice,
  static RMSNorm, serialized RMSNorm, and generated SmolLM2 RMSNorm targets.

- `scripts/export_linear.py`
  Exports a frozen linear tensor into an artifact JSON file, a generated
  canonical linear IR JSON file, a generated constant wrapper, and a generated
  checked testbench. The backend renderer reads shape, numeric formats,
  quantization shift, and backend filenames from `linear_ir.json`, while
  artifact payload supplies constants and test vectors. Supports deterministic
  `sample` data and local Hugging Face safetensors checkpoints.

- `scripts/validate_linear_ir.py`
  Validates the first linear IR contract against `linear_artifact.json`.

- `scripts/export_rmsnorm.py`
  Exports a frozen RMSNorm scale vector from a SmolLM2 safetensors checkpoint
  into artifact/IR/generated RTL/generated testbench files. Supports
  `--schedule serial` and `--schedule parallel_static`.

- `scripts/validate_rmsnorm_ir.py`
  Validates the RMSNorm IR contract against `rmsnorm_artifact.json`, including
  schedule/backend consistency.

- `scripts/export_composed.py`
  Exports a tiny generated composition where the generated SmolLM2 RMSNorm slice
  feeds the generated SmolLM2 qlinear slice through an explicit signed
  saturating int16-to-int8 bridge.

- `scripts/validate_composed_ir.py`
  Validates the first composition IR contract against `composed_artifact.json`.

- `scripts/validate_graph_ir.py`
  Validates the first canonical graph IR skeleton against
  `composed_artifact.json`. It accepts both the one-chip degenerate graph and
  the two-block packetized graph.

- `scripts/export_partition_example.py`
  Exports a two-block graph partition example from the generated composition.
  It assigns `rms0` and `bridge0` to `chip0`, assigns `linear0` to `chip1`, and
  packetizes the bridge-to-linear edge.

- `scripts/export_block_plan.py`
  Exports a plan-only SmolLM2 transformer-block graph from the local model
  config. It does not generate RTL.

- `scripts/validate_block_plan.py`
  Validates SmolLM2 dimensions, planned transformer-block nodes, edge
  transports, and layer-block placement.

- `scripts/export_block_trace.py`
  Exports a Python reference trace for the planned SmolLM2 layer-0 transformer
  block. It loads real safetensors weights directly, runs the planned
  single-token node sequence, and writes q8 checkpoint vectors plus float
  summaries.

- `scripts/validate_block_trace.py`
  Validates the block trace against `block_graph_plan.json`, including
  checkpoint names, dimensions, q8 vector lengths, q8 ranges, and the tolerance
  contract.

- `scripts/export_block_slice.py`
  Exports the first plan-driven transformer-block RTL slice. It consumes the
  block plan and trace context, loads real SmolLM2 `attn_norm` and `q_proj`
  tensors, emits a generated `attn_norm -> q_proj` wrapper/testbench, and marks
  the artifact as dimension-sliced.

- `scripts/validate_block_slice.py`
  Validates the generated block-slice artifact/IR, including node identity,
  placement, dimensions, integer ranges, backend filenames, and trace context.

- `scripts/export_block_calibration.py`
  Exports a q_proj calibration report comparing simple activation bridge,
  weight scaling, and output shift candidates against `block_trace.json`.

- `scripts/validate_block_calibration.py`
  Validates the calibration report and selected best candidate ordering.

- `scripts/export_qkv_slice.py`
  Exports the scheduled shared-attn_norm q_proj/k_proj/v_proj slice with
  separate synchronous ROMs and projection-specific qlinear requantizers.

- `scripts/validate_qkv_slice.py`
  Validates the scheduled QKV artifact/IR, combined q/k/v ordering, backend
  contracts, weight dimensions, and emitted memory files.

- `scripts/export_attention_input_slice.py`
  Exports the first post-QKV attention-input boundary. For the current
  token-position-0 trace, RoPE is identity, KV-cache update is a single-token
  write, and single-token attention repeats the generated v_cache head across
  the requested attention output rows.

- `scripts/validate_attention_input_slice.py`
  Validates the attention-input artifact/IR, RoPE/KV-cache/attention contracts,
  concatenated output ordering, and single-token attention pass-through.

- `scripts/export_attention_calibration.py`
  Exports attention q8 delta diagnostics by output head/KV head and searches
  fixed-point output requantizers for the generated KV-full attention vector.

- `scripts/validate_attention_calibration.py`
  Validates the generated attention calibration report structure and checks that
  the best output requantizer improves the current attention error.

- `scripts/export_o_proj_slice.py`
  Exports a calibrated ROM-backed `o_proj` qlinear slice fed by the generated
  calibrated attention vector.

- `scripts/validate_o_proj_slice.py`
  Validates the generated `o_proj` artifact, accumulators, requantized outputs,
  trace context, and backend contract.

- `scripts/export_o_proj_calibration.py`
  Exports full-width `o_proj` calibration diagnostics and a per-row fixed-point
  requantizer table.

- `scripts/validate_o_proj_calibration.py`
  Validates the generated full-width `o_proj` calibration report and confirms
  per-row requantization improves the global scale.

- `scripts/export_attention_residual_slice.py`
  Exports a generated attention residual add wrapper and testbench from the
  per-row full-width `o_proj` artifact and SmolLM2 block trace.

- `scripts/validate_attention_residual_slice.py`
  Validates the generated residual artifact/IR, recomputes the q8 residual add,
  and checks trace deltas against the tolerance contract.

- `scripts/export_mlp_norm_slice.py`
  Exports a generated post-attention RMSNorm wrapper and testbench from the
  generated attention residual artifact and SmolLM2 block trace.

- `scripts/validate_mlp_norm_slice.py`
  Validates the generated `mlp_norm` artifact/IR, recomputes raw RMSNorm plus
  q8 requantization, and checks trace deltas against the tolerance contract.

- `scripts/export_mlp_proj_slice.py`
  Exports a scheduled generated MLP projection wrapper and testbench where
  `gate_proj` then `up_proj` consume the generated `mlp_norm` vector.

- `scripts/validate_mlp_proj_slice.py`
  Validates the generated MLP projection artifact/IR, recomputes accumulators,
  calibrated biases, q8 outputs, and trace deltas for gate/up projection rows.

- `scripts/export_swiglu_slice.py`
  Exports a generated SwiGLU activation wrapper and testbench from the full MLP
  projection artifact and SmolLM2 block trace.

- `scripts/validate_swiglu_slice.py`
  Validates the generated SwiGLU artifact/IR, recomputes LUT-based integer
  activation outputs, and checks trace deltas against the tolerance contract.

- `scripts/export_down_proj_slice.py`
  Exports a generated ROM-backed `down_proj` wrapper and testbench from the
  generated SwiGLU artifact and SmolLM2 block trace.

- `scripts/validate_down_proj_slice.py`
  Validates the generated `down_proj` artifact/IR, recomputes accumulators,
  calibrated biases, q8 outputs, and trace deltas.

- `scripts/export_mlp_residual_slice.py`
  Exports a generated final residual add wrapper and testbench from the
  generated attention residual, generated `down_proj`, and SmolLM2 block trace.

- `scripts/validate_mlp_residual_slice.py`
  Validates the generated MLP residual artifact/IR, recomputes the calibrated
  q8 residual add, and checks final `hidden_out` deltas against the final
  tolerance contract.

- `scripts/export_block_aggregate.py`
  Exports a block-level aggregate artifact/IR plus a generated
  `hidden_in -> hidden_out` contract wrapper from the staged SmolLM2 block
  artifacts.

- `scripts/validate_block_aggregate.py`
  Validates the aggregate artifact/IR, stage ordering, partition metadata,
  source artifact availability, and final `hidden_out` tolerance.

- `scripts/export_tiny_autoregressive.py`
  Exports a tiny deterministic two-partition autoregressive model artifact/IR,
  generated RTL wrapper, and checked testbench.

- `scripts/validate_tiny_autoregressive.py`
  Validates the tiny autoregressive artifact/IR, local weight ownership,
  packetized hidden-state edge, generated token sequence, and partition-aware
  schedule metadata.

- `scripts/export_tiny_memory_scale.py`
  Exports a scaled tiny local-memory probe with synchronous `$readmemh` ROM
  arrays for the chip0/chip1 memory ownership model.

- `scripts/validate_tiny_memory_scale.py`
  Validates scaled memory probe capacity, bandwidth, ownership, generated
  memory contents, and backend metadata.

- `scripts/export_capacity_planner.py`
  Exports larger-model capacity estimates for 8B/27B-class targets and emits
  JSON plus Markdown reports.

- `scripts/validate_capacity_planner.py`
  Validates default larger-model capacity assumptions, storage estimates, and
  partition counts.

- `scripts/validate_yosys_memory.py`
  Validates Yosys stat JSON memory-cell counts. It supports direct top-module
  checks and an explicit hierarchical mode for generated wrappers around
  parameterized submodules.

- `scripts/download_model.py`
  Downloads the minimal SmolLM2 safetensors/config files into the workspace.

- `requirements-export.txt`
  Python dependencies for the model-export path.

- `docs/inference_hardware_notes.md`
  Notes on the frozen quantized inference hardware direction.

- `docs/roadmap.md`
  Milestones and long-term plan.

- `docs/decisions.md`
  Durable architectural decisions.

- `docs/model_export.md`
  Notes and commands for the checkpoint tensor export path.

- `docs/graph_ir.md`
  Notes on the first graph IR skeleton and the upcoming partitioning checkpoint.

- `docs/transformer_block_plan.md`
  Notes on the plan-only SmolLM2 transformer-block graph and its validation
  contract.

## Latest Synthesis Snapshot

Yosys, generic synthesis of `qlinear_static`:

```text
ports: 7
port bits: 85
cells: 1101
state flops: 86 total SDFF/SDFFE cells
reported problems: 0
```

This is not a board-specific utilization estimate. It is only a generic
synthesis sanity check.

Yosys, generic synthesis of generated SmolLM2 tensor slice:

```text
tensor: model.layers.0.mlp.down_proj.weight
slice: 3 rows x 4 columns
ports: 7
port bits: 85
cells: 1268 including qlinear_engine submodule
state flops: 86 total SDFF/SDFFE cells
reported problems: 0
```

Generated test vector:

```text
input:    [-15, 2, -12, 5]
expected: [338, -256, 40]
```

Generated IR:

```text
path: generated/smollm2_linear/linear_ir.json
ir_version: 1
op: linear
source tensor: model.layers.0.mlp.down_proj.weight
shape: 3 outputs x 4 inputs
schedule: single_mac_serial
memory: generated_case_rom
```

Yosys, generic synthesis of `rmsnorm_static`:

```text
approximation: power-of-two RMS denominator shift
ports: 6
port bits: 132
cells: 5548
state flops: 45 total SDFF/SDFFE cells
reported problems: 0
```

Yosys, generic synthesis of `rmsnorm_serial_static`:

```text
approximation: same power-of-two RMS denominator shift
schedule: serialized reduction plus serialized output
ports: 7
port bits: 133
cells: 2360
state flops: 188 total DFF/SDFF/SDFFE cells
reported problems: 0
```

This is a useful FPGA tradeoff: about 57 percent fewer generic cells than the
parallel static RMSNorm baseline, at the cost of more registers and roughly
`2*DIM` active cycles for a vector after `start`.

Yosys, generated SmolLM2 RMSNorm scale slice:

```text
tensor: model.layers.0.input_layernorm.weight
slice: first 4 scale weights
schedule: serial
weights_q8: [5, 5, -9, -8]
test input: [120, -80, 40, -160]
expected: [4, -4, -3, 10]
synthesis check: synth -noabc
cells: 5077 before ABC mapping
reported problems: 0
```

Yosys, generated SmolLM2 RMSNorm -> qlinear composition:

```text
ops: serial RMSNorm slice -> signed saturating int16-to-int8 bridge -> qlinear slice
input: [120, -80, 40, -160]
rmsnorm expected: [4, -4, -3, 10]
bridge expected: [4, -4, -3, 10]
final expected: [-541, 38, -55]
synthesis check: synth -noabc
cells: 7176 before ABC mapping
reported problems: 0
```

Generated graph IR:

```text
path: generated/smollm2_composed/graph_ir.json
op: graph
nodes: rms0, bridge0, linear0
edges: graph.hidden_in -> rms0 -> bridge0 -> linear0 -> graph.linear_out
partitioning: single_device_full_graph, block0 on chip0
edge transport: local chip0 -> chip0
validation: scripts/validate_graph_ir.py
```

Generated two-block graph partition example:

```text
path: generated/smollm2_partitioned_graph/graph_ir.json
strategy: two_block_layer_pipeline
block0: chip0, nodes [rms0, bridge0]
block1: chip1, nodes [linear0]
inter_block_edge: e_bridge0_linear0
transport: hidden_state_packet, signed int8, dim 4
validation: scripts/validate_graph_ir.py
```

Generated SmolLM2 transformer-block graph plan:

```text
path: generated/smollm2_block_plan/block_graph_plan.json
nodes: 15
edges: 21
partitioning: block0_attention on chip0, block1_mlp on chip1
packet edges: e_attn_residual_mlp_norm, e_attn_residual_mlp_residual
packet format: hidden_state_packet, signed int8, dim 576
validation: scripts/validate_block_plan.py
```

Generated SmolLM2 transformer-block reference trace:

```text
path: generated/smollm2_block_trace/block_trace.json
source tensors: SmolLM2 layer 0 safetensors
sequence length: 1
token position: 0
checkpoints: 13
checkpoint format: per-vector signed q8 plus float32 summaries
tolerance: activation q8 abs <= 2, final q8 abs <= 4
validation: scripts/validate_block_trace.py
hidden_out scale: 0.074909706
```

Generated SmolLM2 transformer-block RTL slice:

```text
path: generated/smollm2_block_slice/block_slice_ir.json
nodes: attn_norm -> q_proj
slice: 4 inputs x 3 outputs
placement: block0_attention on chip0
input: [-116, -79, -42, -5]
expected: [-15, -46, -10]
validation: scripts/validate_block_slice.py
simulation: PASS
synthesis check: synth -noabc
cells: 4752 before ABC mapping
```

This is intentionally not a full 576-wide `q_proj` yet. It proves generated
plan/trace wiring, sequencing, placement metadata, and RTL checks for the first
block-named subgraph.

Generated SmolLM2 full-input q_proj row:

```text
path: generated/smollm2_block_full_row/block_slice_ir.json
nodes: attn_norm -> q_proj
slice: 576 inputs x 1 output
placement: block0_attention on chip0
hardware-style expected: [-20]
trace q_proj q8 row 0: [-58]
trace delta: [38]
trace tolerance: q8 abs <= 2
within tolerance: false
simulation: PASS
synthesis check: synth -noabc
top cells: 45795 before ABC mapping
hierarchy cells: 150915 before ABC mapping
```

This proves the scheduler/address path can handle a complete 576-input row. It
also shows the current RMSNorm approximation, activation bridge, qlinear weight
scale, and shift are not yet calibrated to the float-trace q8 checkpoint.

Generated q_proj calibration report:

```text
path: generated/smollm2_block_calibration/block_calibration.json
rows compared: 64
candidate grid: arithmetic shifts plus fixed-point multiplier/shift candidates
best ideal activation mode: trace_attn_norm_q8
best ideal output requantizer: mul=633, shift=18
best ideal mean abs q8 error: 0.515625
best ideal max abs q8 error: 2
best ideal within tolerance: 64/64
hardware-feasible RMS bridge: mul=2, shift=0
hardware-feasible qlinear output requantizer: mul=311, shift=17
hardware-feasible mean abs q8 error: 0.78125
hardware-feasible max abs q8 error: 3
hardware-feasible within tolerance: 61/64
validation: scripts/validate_block_calibration.py
```

Fixed-point requantization is now good enough to continue with calibrated row
expansion, but the generated full-row case-ROM synthesis cost is now the next
practical backend problem.

Generated calibrated SmolLM2 full-input q_proj row:

```text
path: generated/smollm2_block_calibrated_row/block_slice_ir.json
nodes: attn_norm -> q_proj
slice: 576 inputs x 1 output
weight scale rows: 64
RMSNorm bridge: mul=2, shift=0
qlinear output requantizer: mul=311, shift=17
hardware-style expected: [-60]
trace q_proj q8 row 0: [-58]
trace delta: [-2]
trace tolerance: q8 abs <= 2
weight storage: memory_array
sync storage: readmemh_sync
bridge schedule: serialized fixed-point requantizer
simulation: PASS
lint: PASS
memory-preserving Yosys check: PASS, top has 1 $mem_v2 cell
ECP5 memory mapping check: PASS, top has 1 DP16KD cell
synthesis: interrupted; current generic Yosys flow still flattens or overworks memory
```

Generated calibrated SmolLM2 64-row q_proj slice:

```text
path: generated/smollm2_block_calibrated_rows64/block_slice_ir.json
nodes: attn_norm -> q_proj
slice: 576 inputs x 64 outputs
hardware-style expected first 8: [-60, -77, -51, -27, 41, -55, 56, 50]
simulation: PASS
lint: PASS
memory-preserving Yosys check: PASS, top has 1 $mem_v2 cell
ECP5 memory mapping check: PASS, top has 16 DP16KD cells
```

Generated calibrated SmolLM2 64-row k_proj/v_proj slices:

```text
shared RMSNorm bridge: mul=2, shift=0
q_proj qlinear requantizer: mul=311, shift=17
k_proj qlinear requantizer: mul=275, shift=17
v_proj qlinear requantizer: mul=677, shift=18
q_proj first 8 hardware-style expected: [-60, -77, -51, -27, 41, -55, 56, 50]
k_proj first 8 hardware-style expected: [-52, -4, -9, -34, 36, -25, 0, 22]
v_proj first 8 hardware-style expected: [0, 3, -1, -7, -22, 20, -23, -7]
simulation: PASS
lint: PASS
memory-preserving Yosys check: PASS, top has 1 $mem_v2 cell
ECP5 memory mapping check: PASS, top has 16 DP16KD cells per projection
```

Generated final MLP residual:

```text
path: generated/smollm2_block_mlp_residual/mlp_residual_ir.json
nodes: attn_residual -> down_proj -> mlp_residual
slice: 576 inputs per residual leg x 576 outputs
residual requantizer: hidden_multiplier=1755, o_proj_multiplier=15944, shift=14
trace hidden_out mean abs q8 delta: 0.5243055555555556
trace hidden_out max q8 delta: 1
trace hidden_out within final abs <= 4: 576/576
simulation: PASS
lint: PASS
generic synthesis: PASS
```

Generated block aggregate:

```text
path: generated/smollm2_block_aggregate/block_aggregate_ir.json
nodes: 15 planned block nodes
stages: qkv, attention, o_proj, attn_residual, mlp_norm, mlp_proj, swiglu, down_proj, mlp_residual
wrapper: smollm2_block_generated.sv
contract: hidden_in -> hidden_out reference-vector block contract
trace hidden_out mean abs q8 delta: 0.5243055555555556
trace hidden_out max q8 delta: 1
trace hidden_out within final abs <= 4: 576/576
simulation: PASS
lint: PASS
generic synthesis: PASS
```

Tiny partition-aware autoregressive model:

```text
path: generated/tiny_autoregressive/tiny_autoregressive_ir.json
vocab size: 16
hidden size: 8
token steps: 4
partitions: chip0 owns embedding/layer0, chip1 owns layer1/lm_head
inter-chip edge: e_block0_hidden_packet, signed int8 dim 8
seed token: 3
generated tokens: [12, 9, 6, 6]
simulation: PASS
lint: PASS
generic synthesis: PASS
generic synthesis cells: 198381
```

Tiny autoregressive serialized backend:

```text
target: make tiny-autoregressive-serial-all
wrapper: tiny_autoregressive_serial_generated.sv
interface: clk/reset/start -> busy/done
generated tokens: [12, 9, 6, 6]
cycles: 1186
simulation: PASS
lint: PASS
generic synthesis: PASS
generic synthesis cells: 19441
unrolled baseline cells: 198381
```

Tiny autoregressive serialized local-ROM backend:

```text
target: make tiny-autoregressive-serial-rom-all
wrapper: tiny_autoregressive_serial_rom_generated.sv
memory files: chip0_embedding.mem, chip0_block0_weight.mem, chip1_block1_weight.mem, chip1_lm_head_weight.mem
memory ownership: chip0 owns embedding/layer0, chip1 owns layer1/lm_head
generated tokens: [12, 9, 6, 6]
cycles: 1186
simulation: PASS
lint: PASS
memory-preserving Yosys check: PASS, 7 $mem_v2 cells
ECP5 coarse memory check: PASS, 7 $mem_v2 cells, 0 DP16KD cells
bandwidth: 264 int8 reads/token, 1056 total int8 reads, 32 hidden-packet bytes
generic synthesis: PASS
generic synthesis cells: 6550
```

Tiny autoregressive scaled local-memory probe:

```text
target: make tiny-autoregressive-memory-scale-all
wrapper: tiny_autoregressive_memory_scale_generated.sv
vocab size: 512
hidden size: 128
memory ownership: chip0 owns embedding/layer0, chip1 owns layer1/lm_head
local memory capacity: 163840 int8 values
bandwidth: 98432 int8 reads/token, 393728 total int8 reads, 512 hidden-packet bytes
banking: 4 banks, 1 read port/bank, 2 read ports/chip, 4 reads/probe cycle
read-cycle floor: 24608 cycles/token, 98432 cycles/four-step schedule
serialized arbitration: 81920 cycles/token, 327680 cycles/four-step schedule
arbitration bottleneck: chip1; chip0 idle 65408 cycles/token
RTL-visible arbitration: PASS, 327680 cycles, exact issue/idle counters
tier projections: local BRAM 327680, board memory 2621440, inter-chip packets 8192 cycles
simulation: PASS
lint: PASS
ECP5 memory mapping check: PASS, 74 DP16KD cells
```

Larger-model capacity planner:

```text
target: make capacity-planner-all
assumptions: 16 GiB board memory/partition, 1024 KiB BRAM/partition, 12% overhead
8B 4-bit: 4.17 GiB, 1 board-memory partition, 4273 BRAM-only partitions
27B 4-bit: 14.08 GiB, 1 board-memory partition, 14420 BRAM-only partitions
27B 8-bit: 28.16 GiB, 2 board-memory partitions, 28840 BRAM-only partitions
27B partition profile: 4 compute partitions, 12 layers/partition
27B 4-bit per compute partition: 3.52 GiB
27B 8-bit per compute partition: 7.04 GiB
27B hidden packet traffic: 15360 bytes/token across 3 boundaries
timing assumptions: 16 GB/s board memory/partition, 1 GB/s inter-partition link
8B 4-bit naive weight stream: 280 ms/token
27B 4-bit naive weight stream: 236.25 ms/token
27B 8-bit naive weight stream: 472.5 ms/token
27B hidden packet transfer: about 16 us/token
27B 4-bit with 16x reuse or 16x bandwidth: 14.76 ms/token
27B 4-bit with 16x reuse and 16x bandwidth: 0.92 ms/token
27B 8-bit with 16x reuse and 16x bandwidth: 1.84 ms/token
BRAM tile model: 1024 KiB tile, 66 us tile load at 16 GB/s
27B 4-bit tile loads/compute partition: 3605, 16x tile reuse: 14.76 ms/token
27B 8-bit tile loads/compute partition: 7210, 16x tile reuse: 29.53 ms/token
default tile schedule: batch_4_sequence_4, 16 token slots/tile sweep
27B 4-bit padded tile schedule: 14.87 ms/token
27B 8-bit padded tile schedule: 29.74 ms/token
conclusion: BRAM is a hot tile/cache tier; weights require board/external memory
```

## Next Action

Model activation buffering and compute issue order for the default BRAM tile
schedule. Preserve the large-model direction: weights stay local to their
compute partition, hidden-state packets cross chip boundaries, and schedules
should be streaming/tiled rather than single-chip-only wide datapaths.

Target output:

```text
attn_residual checkpoint
    -> consume block_graph_plan.json and block_trace.json
    -> use generated q=64/k=192/v=192 KV-full attention artifact
    -> consume calibrated 576-row attention vector
    -> full o_proj shape target passes sim/lint/memory checks
    -> per-row o_proj target keeps max q8 error <= 2
    -> add attn_residual = hidden_in + o_proj with trace validation
    -> run post-attention RMSNorm (`mlp_norm`) from generated attn_residual
    -> generate scheduled `gate_proj` and `up_proj` slices from `mlp_norm`
    -> expand scheduled `gate_proj` and `up_proj` to 1536 rows each
    -> add SwiGLU from full gate/up q8 vectors
    -> run full hidden-size `down_proj` from SwiGLU
    -> add final MLP residual = attn_residual + down_proj
    -> consolidate the staged slices into one block-level artifact/wrapper
    -> choose monolithic block scheduling or M5 tiny autoregressive model
    -> generate tiny autoregressive token sequence with packetized hidden edge
    -> serialize tiny autoregressive compute schedule
    -> move tiny local weights into explicit ROM/memory artifacts
    -> map tiny local ROMs through an FPGA-oriented memory check
    -> make tiny serial-ROM bandwidth explicit in schedule metadata
    -> scale memory dimensions or organization until BRAM/external-memory pressure appears
    -> add scaled tiny memory probe with ECP5 DP16KD mapping
    -> record bank/read-port metadata and read-cycle floors
    -> add serialized arbitration and memory-tier schedule metadata
    -> expose serialized arbitration counters in generated RTL
    -> expose memory-tier projected cycle counters in generated RTL
    -> add larger-model capacity planner for 8B/27B targets
    -> refine planner with layer/block partition shape estimates
    -> estimate per-token board-memory timing and hidden-packet timing
    -> add reuse and board-bandwidth sensitivity table
    -> add BRAM tile residency model to capacity planner
    -> add concrete batch/sequence tile reuse schedules
```

Do not generate the full transformer block in one jump. Use the reference trace
to add one scheduled subgraph at a time.

Multi-chip note:

```text
Current generated ops use:
device_topology.devices = [chip0]
placement.partition_kind = full_op
placement.shard.count = 1
```

The block-level plan has now introduced real layer-block placement fields. Keep
that metadata in generated RTL-slice artifacts so the one-chip and multi-chip
paths remain the same shape.

## Resume Procedure

For a future session:

1. Read this file.
2. Read `docs/roadmap.md` and `docs/decisions.md`.
3. Run:

   ```bash
   bash -ic 'make clean all generated-all smollm2-linear-all rmsnorm-all rmsnorm-serial-all smollm2-rmsnorm-all smollm2-composed-all smollm2-partition-all smollm2-block-plan-all smollm2-block-trace-all smollm2-block-slice-all smollm2-block-full-row-all smollm2-block-calibration-all smollm2-block-k-calibration-all smollm2-block-v-calibration-all smollm2-block-calibrated-rows-all smollm2-block-calibrated-k-rows-all smollm2-block-calibrated-v-rows-all smollm2-block-qkv-all smollm2-block-qkv-kvfull-all smollm2-block-attention-input-all smollm2-block-attention-full-all smollm2-block-attention-kvfull-all smollm2-block-attention-calibration-all smollm2-block-o-proj-all smollm2-block-o-proj-rows128-all smollm2-block-o-proj-full-all smollm2-block-o-proj-calibration-all smollm2-block-o-proj-full-perrow-all smollm2-block-attention-residual-all smollm2-block-mlp-norm-all smollm2-block-mlp-proj-all smollm2-block-mlp-proj-full-all smollm2-block-swiglu-all smollm2-block-down-proj-all smollm2-block-mlp-residual-all smollm2-block-aggregate-all tiny-autoregressive-all tiny-autoregressive-serial-all tiny-autoregressive-serial-rom-all tiny-autoregressive-memory-scale-all capacity-planner-all'
   ```

4. Continue from the "Next Action" section above.
