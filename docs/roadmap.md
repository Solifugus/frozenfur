# Roadmap

## Goal

Build a repeatable process for turning a frozen open-weight LLM checkpoint into
a minimal quantized inference hardware implementation, first in simulation, then
on FPGA, and eventually as ASIC-target RTL.

This is not a GPU project. The intended artifact is a model-to-hardware flow:

```text
frozen model checkpoint
    -> model adapter
    -> canonical hardware IR
    -> quantized weights and constants
    -> generated RTL and memory images
    -> reference test vectors
    -> simulation/formal/synthesis checks
    -> FPGA prototype
    -> ASIC-target RTL
```

The long-term usefulness target is scaling beyond toy models: at least an
8B-class 4-bit model, and preferably toward 27B-class 4-bit or 8-bit models.
That implies local weight storage near compute, streaming/tiled schedules, and
packetized hidden-state links across multiple chips or FPGA boards. Milestones
should avoid single-chip-only assumptions that would make that path harder.

## Milestones

### M0: Local Toolchain

Status: complete.

- OSS CAD Suite is installed under `oss-cad-suite/`.
- `.bashrc` prepends `oss-cad-suite/bin` to `PATH` for interactive shells.
- Available tools include Icarus Verilog, Verilator, GTKWave, Yosys, nextpnr,
  openFPGALoader, and SymbiYosys.

### M1: First Frozen Inference Primitive

Status: complete.

- Implemented `rtl/qlinear_static.sv`.
- Implemented `sim/tb_qlinear_static.sv`.
- Added `make sim`, `make lint`, and `make synth`.
- The block models a frozen signed int8 linear layer with int32 accumulation and
  signed int16 output.

### M2: Generated Linear Layer From Real Checkpoint

Status: complete.

Use a real tensor from `HuggingFaceTB/SmolLM2-135M` and build a generator that
emits:

- quantized weight data
- generated SystemVerilog constants or ROM
- software reference outputs
- RTL test vectors

Initial target: one projection matrix only, not the full transformer.

Current result:

- downloaded `models/SmolLM2-135M/model.safetensors`
- exported a 3x4 slice of `model.layers.0.mlp.down_proj.weight`
- generated RTL and a checked testbench
- passed simulation, Verilator lint, and Yosys synthesis

### M2.5: Separate Generated Data From Reusable Engine

Status: complete.

The generated path now uses:

- `rtl/qlinear_engine.sv` for reusable datapath/control
- generated `qlinear_generated.sv` wrappers for model-specific constants
- generated testbenches for reference vectors

The generated wrapper supplies `weight_value` and `bias_value` to the reusable
engine based on row/column query outputs.

### M2.6: First Linear IR Artifact

Status: complete.

Emit a canonical JSON IR description for each exported linear layer. It should
record shape, signed widths, accumulator width, shift, quantization scale,
source tensor name, scheduling choice, and memory/constant layout.

Current result:

- generated `linear_ir.json` for sample and SmolLM2 tensor-slice exports
- added `scripts/validate_linear_ir.py`
- wired IR validation into `make generated-all` and `make smollm2-linear-all`

### M2.7: Generate Backend Outputs From IR

Status: complete.

Move RTL/testbench generation to consume the canonical IR plus artifact data
instead of directly consuming ad hoc artifact fields. This makes the model
frontend -> IR -> backend boundary explicit in code.

Current result:

- `render_model_data()` consumes IR for shape, numeric formats, shift, and
  backend contract
- `render_tb()` consumes IR for dimensions and numeric widths
- artifact payload supplies weights, biases, and test vectors
- `scripts/validate_linear_ir.py` now validates backend filenames and memory
  layout used by the renderer

### M2.8: RMSNorm Primitive

Status: complete.

Add a small fixed-point RMSNorm approximation and checked RTL simulation. Start
with a tiny vector and frozen scale weights before using a real SmolLM2
`input_layernorm.weight` tensor slice.

Current result:

- implemented `rtl/rmsnorm_static.sv`
- implemented `sim/tb_rmsnorm_static.sv`
- added `make rmsnorm-all`
- passed simulation, Verilator lint, and Yosys synthesis

The current approximation uses mean square but replaces exact reciprocal square
root with a power-of-two denominator shift. This avoids variable division and
keeps synthesis tractable, though the synthesized generic cell count is still
larger than qlinear.

### M2.9: Generated RMSNorm From Checkpoint

Status: complete.

Export a small slice of `model.layers.0.input_layernorm.weight`, generate an
RMSNorm artifact/IR, and produce a generated wrapper/testbench around a reusable
RMSNorm engine.

Current result:

- implemented `rtl/rmsnorm_engine.sv`
- implemented `scripts/export_rmsnorm.py`
- implemented `scripts/validate_rmsnorm_ir.py`
- added `make smollm2-rmsnorm-all`
- generated a 4-weight slice from `model.layers.0.input_layernorm.weight`
- passed IR validation, simulation, Verilator lint, and `synth -noabc`

### M2.10: RMSNorm Cost/Accuracy Decision

Status: complete.

Normalization is already much more expensive than qlinear in generic synthesis.
Before composing a transformer block, decide whether to:

- keep power-of-two RMS denominator approximation
- use a reciprocal lookup table
- add a Newton/refinement step
- serialize the multiply/square/reduction arithmetic

Current result:

- implemented `rtl/rmsnorm_serial_static.sv`
- implemented `sim/tb_rmsnorm_serial_static.sv`
- added `make rmsnorm-serial-all`
- passed simulation, Verilator lint, and Yosys synthesis
- reduced generic cell count from 5548 to 2360 versus the parallel static
  RMSNorm baseline

Decision: keep the power-of-two denominator approximation for now, and prefer a
serialized RMSNorm schedule for FPGA-oriented generated backends. Revisit
reciprocal lookup/Newton refinement after block-level reference traces expose
the actual accumulated error.

### M2.11: Schedule-Selectable Generated RMSNorm Backend

Status: complete.

Teach the RMSNorm exporter/IR/backend path to select a serialized schedule, so
the generated SmolLM2 RMSNorm slice can use the smaller implementation style
instead of only the wide static engine.

Expected output:

- RMSNorm IR records schedule choice
- generated wrapper can target the serialized engine
- generated testbench accounts for start/busy/done latency
- `make smollm2-rmsnorm-all` still passes

Current result:

- implemented `rtl/rmsnorm_serial_engine.sv`
- added `schedule` to `rmsnorm_ir.json`
- `--schedule serial` is the default RMSNorm export path
- `--schedule parallel_static` remains available for comparison
- validator enforces schedule/backend consistency
- generated serial SmolLM2 RMSNorm passed IR validation, simulation, lint, and
  `synth -noabc`
- alternate parallel generated schedule passed IR validation, simulation, and
  lint

### M2.12: First Composed Generated Trace

Status: complete.

Compose two generated operations before jumping to a full transformer block:
RMSNorm slice followed by a qlinear slice. The objective is to prove generated
latency handoff, intermediate vector reference data, and final output checking.

Expected output:

- Python reference emits RMSNorm intermediate vector and final qlinear output
- generated RTL composition sequences `start`/`busy`/`done`
- generated testbench checks the final output
- simulation/lint/synthesis pass for the tiny composition

Current result:

- implemented `scripts/export_composed.py`
- implemented `scripts/validate_composed_ir.py`
- added `make smollm2-composed-all`
- generated a composition from the current SmolLM2 RMSNorm and qlinear slices
- bridge is explicit signed saturating int16-to-int8 conversion
- expected intermediate vector is `[4, -4, -3, 10]`
- expected final vector is `[-541, 38, -55]`
- passed IR validation, simulation, Verilator lint, and `synth -noabc`

### M3: Canonical Hardware IR

Status: complete.

Define a small IR for the subset of decoder-only transformer inference needed by
the first model:

- embedding lookup
- linear projection
- RMSNorm
- RoPE
- grouped/self attention
- MLP/SwiGLU
- residual add
- logits projection

The IR must separate model-specific frontends from hardware backends.

First target: formalize the tiny generated composition as a graph/block IR that
can later scale to a transformer block.

Current result:

- `scripts/export_composed.py` emits `graph_ir.json`
- implemented `scripts/validate_graph_ir.py`
- added `docs/graph_ir.md`
- graph IR represents graph inputs/outputs, nodes, typed edges, schedules,
  backend hooks, verification checkpoints, and placement hooks
- current graph represents `rms0 -> bridge0 -> linear0`
- `make smollm2-composed-all` validates both `composed_ir.json` and
  `graph_ir.json`

### M3.5: Multi-Chip Partitioning Checkpoint

Status: complete.

Basic per-op `device_topology` and `placement` fields already exist in generated
linear and RMSNorm IRs. Before generating a full transformer block, make these
fields block-aware so larger models can later be split across chips on one
board. This is the point where the user asked to be explicitly notified.

Initial preferred strategy: layer-block partitioning with quantized hidden-state
packets between chips.

Current result:

- graph IR now carries a `partitioning` section
- current one-chip graph is represented as `block0` on `chip0`
- graph nodes carry `placement.block`
- graph edges carry local `transport` metadata
- `scripts/validate_graph_ir.py` validates block and edge transport fields
- implemented `scripts/export_partition_example.py`
- added `make smollm2-partition-all`
- generated a two-block graph example with `chip0` and `chip1`
- validated a `hidden_state_packet` edge crossing devices

Current status: the plan now includes block-aware placement, packetizable
hidden-state handoff edges, and a matching Python reference trace. Future work
should refine partitioning policy as the generated block grows, but the first
multi-chip design hook is in place.

### M3.6: Transformer Block Graph Plan

Status: complete.

Define the graph shape, node list, placement, and packetizable boundaries for one
SmolLM2 decoder block before generating full block RTL.

Current result:

- implemented `scripts/export_block_plan.py`
- implemented `scripts/validate_block_plan.py`
- added `make smollm2-block-plan-all`
- added `docs/transformer_block_plan.md`
- generated a 15-node, 21-edge block plan from `models/SmolLM2-135M/config.json`
- attention-side block is placed on `chip0`
- MLP-side block is placed on `chip1`
- residual handoff edges are `hidden_state_packet`, signed int8, dim 576
- no full block RTL is generated yet

### M3.7: Transformer Block Reference Trace

Status: complete.

Generate a Python reference trace for the planned SmolLM2 block before
generating full block RTL.

Current result:

- implemented `scripts/export_block_trace.py`
- implemented `scripts/validate_block_trace.py`
- added `make smollm2-block-trace-all`
- trace loads real layer-0 tensors directly from safetensors
- trace runs a deterministic single-token block pass at token position 0
- trace emits the 13 checkpoints named by `block_graph_plan.json`
- each checkpoint records a signed q8 vector, scale, checksum fields, and
  float32 diagnostic summaries
- tolerance contract starts at q8 abs <= 2 for intermediate activations and q8
  abs <= 4 for the final hidden-state checkpoint

### M4: One Real Transformer Block

Status: staged RTL checkpoint reached.

Generate and simulate the operations for one SmolLM2 block against a Python
reference trace. The expected output is a hidden-state vector matching the
reference within the chosen quantization tolerance.

Current result:

- implemented `scripts/export_block_slice.py`
- implemented `scripts/validate_block_slice.py`
- added `make smollm2-block-slice-all`
- generated a dimension-sliced `attn_norm -> q_proj` wrapper/testbench
- slice uses 4 hidden inputs and 3 q_proj output rows from real SmolLM2 tensors
- artifact keeps `block0_attention` on `chip0` placement metadata
- passed validation, simulation, Verilator lint, and `synth -noabc`
- parameterized qlinear row/column address widths beyond 8-bit addresses
- generated a full-input 576 x 1 `attn_norm -> q_proj` row
- full-input row passed validation, simulation, Verilator lint, and
  `synth -noabc`
- full-input row exposes the current quantization mismatch: hardware-style q8
  output `[-20]` versus trace q8 `[-58]`
- added `scripts/export_block_calibration.py`
- added `make smollm2-block-calibration-all`
- calibration over 64 q/k/v projection rows now emits projection-specific
  settings; all three use bridge `mul=2, shift=0`, with qlinear requantizers
  q=`311/17`, k=`275/17`, and v=`677/18`
- calibrated 576-input x 1-output q row simulates to `[-60]` against trace q8
  `[-58]`
- calibrated row passes validation, simulation, and lint
- calibrated row supports `memory_array` q_proj weight storage for
  simulation/lint
- added `rtl/qlinear_sync_engine.sv`
- calibrated row now supports `readmemh_sync` q_proj storage and registered
  weight reads
- generated block slice now serializes the RMSNorm-to-qlinear bridge
- calibrated row now has a fast Yosys `memory -nomap` check proving the q_proj
  ROM remains as a `$mem_v2` cell
- calibrated row now has a fast ECP5 memory-mapping check proving the q_proj ROM
  maps to one `DP16KD` block RAM
- fixed-point exporter references now use the same arithmetic-right-shift
  semantics as RTL
- calibrated q_proj row generation is now parameterized by
  `SMOLLM2_BLOCK_CALIBRATED_ROWS`
- calibrated 576-input x 64-output row group simulates successfully; the first
  8 q outputs are `[-60, -77, -51, -27, 41, -55, 56, 50]`
- calibrated 64-row q_proj weights map to sixteen ECP5 `DP16KD` block RAMs
- projection generation now accepts `q_proj`, `k_proj`, or `v_proj`
- 64-row q_proj, k_proj, and v_proj aggregates pass validation, simulation,
  lint, generic memory preservation, and ECP5 `DP16KD` mapping with
  projection-specific qlinear settings
- added `scripts/export_qkv_slice.py`
- added `scripts/validate_qkv_slice.py`
- added `make smollm2-block-qkv-all`
- scheduled QKV generation now reuses one attn_norm/bridge stage, runs q_proj,
  k_proj, and v_proj sequentially with separate synchronous ROMs, validates 192
  concatenated q/k/v outputs, preserves three `$mem_v2` memories, and maps to
  forty-eight ECP5 `DP16KD` block RAMs
- added `scripts/export_attention_input_slice.py`
- added `scripts/validate_attention_input_slice.py`
- added `make smollm2-block-attention-input-all`
- first attention-input continuation wraps QKV, applies the token-position-0
  identity RoPE contract, exposes a single-token KV-cache write pulse/position,
  forwards v_cache for the first-head single-token attention result, validates
  256 concatenated outputs, preserves three `$mem_v2` memories, and maps the
  inherited QKV ROMs to forty-eight ECP5 `DP16KD` block RAMs
- added `make smollm2-block-attention-full-all`
- attention-input generation now accepts `--attention-rows`; the full-shape
  target validates a 576-row attention output by repeating the generated
  64-row value head under the current token-position-0 grouped-attention
  contract, while keeping the inherited QKV memory mapping at forty-eight ECP5
  `DP16KD` block RAMs
- added `make smollm2-block-qkv-kvfull-all`
- added `make smollm2-block-attention-kvfull-all`
- QKV generation now supports heterogeneous projection row counts; the KV-full
  target generates q=64, k=192, and v=192 rows and maps to 112 ECP5 `DP16KD`
  block RAMs
- KV-full attention routes all 3 generated value heads into the 576-row
  grouped-attention output and validates 1024 concatenated outputs, but the
  output still misses the trace attention checkpoint with max q8 delta 62 and
  mean abs delta 7.015625
- added `scripts/export_attention_calibration.py`
- added `scripts/validate_attention_calibration.py`
- added `make smollm2-block-attention-calibration-all`
- applied global attention-output requantizer `mul=2, shift=0` in the generated
  KV-full attention RTL path; mean abs q8 error is now 1.5729166666666667, max
  abs error is 5, and within-tolerance rows are 450/576
- added `make smollm2-block-o-proj-all` for the first 64-row `o_proj` slice fed
  by the calibrated attention vector; it uses qlinear output requantizer
  `mul=291, shift=17`, passes sim/lint/memory checks, maps to 16 ECP5 `DP16KD`
  block RAMs, and reaches mean abs q8 error 0.515625 with max error 2
- added `make smollm2-block-o-proj-rows128-all`; it keeps `mul=291, shift=17`,
  maps to 32 ECP5 `DP16KD`, and remains trace-close with max q8 error 2
- added `make smollm2-block-o-proj-full-all`; the full 576-row shape passes
  sim/lint/memory checks and maps to 144 ECP5 `DP16KD`, but its global
  calibration `mul=1629, shift=18` leaves max q8 error 12
- added `make smollm2-block-o-proj-calibration-all`; per-row fixed-point
  requantization improves full-width `o_proj` to mean abs q8 error
  0.08506944444444445, max error 2, and 576/576 rows within tolerance using 23
  unique scale pairs
- added `make smollm2-block-o-proj-full-perrow-all`; the generated full-width
  `o_proj` RTL now applies the per-row scale table, passes sim/lint/memory
  checks, remains within max q8 error 2, and maps to 146 ECP5 `DP16KD`
- added `scripts/export_attention_residual_slice.py`
- added `scripts/validate_attention_residual_slice.py`
- added `make smollm2-block-attention-residual-all`; the generated residual
  target consumes the original hidden input and full-width per-row `o_proj`
  output, applies `hidden_multiplier=1979`, `o_proj_multiplier=1304`, and
  `shift=11`, passes validation/sim/lint/generic synthesis, and reaches mean
  abs q8 error 0.5260416666666666 with max error 2 and 576/576 rows within
  tolerance
- added `scripts/export_mlp_norm_slice.py`
- added `scripts/validate_mlp_norm_slice.py`
- added `make smollm2-block-mlp-norm-all`; the generated post-attention
  RMSNorm target consumes the generated attention residual, uses the real
  `post_attention_layernorm.weight` vector, applies output requantizer
  `mul=29, shift=5`, passes validation/sim/lint/generic synthesis, and reaches
  mean abs q8 error 1.1822916666666667 with max error 2 and 576/576 rows within
  tolerance
- added `scripts/export_mlp_proj_slice.py`
- added `scripts/validate_mlp_proj_slice.py`
- added `make smollm2-block-mlp-proj-all`; the first MLP projection target
  consumes generated `mlp_norm`, runs scheduled 64-row `gate_proj` and 64-row
  `up_proj` ROM-backed qlinear slices, applies per-row accumulator bias
  calibration with existing qlinear bias ports, passes validation/sim/lint and
  memory checks, exactly matches the trace q8 checkpoints for covered rows, and
  maps the two projection ROMs to 32 ECP5 `DP16KD` block RAMs
- added `make smollm2-block-mlp-proj-full-all`; the full-shape MLP projection
  target expands gate/up to 1536 rows each, keeps exact q8 agreement for both
  full trace checkpoints, preserves four `$mem_v2` memories, and maps the two
  full projection ROMs to 768 ECP5 `DP16KD` block RAMs
- added `scripts/export_swiglu_slice.py`
- added `scripts/validate_swiglu_slice.py`
- added `make smollm2-block-swiglu-all`; the generated SwiGLU target consumes
  full generated gate/up q8 vectors, uses a 256-entry signed gate-SiLU LUT plus
  integer multiply, passes validation/simulation/lint, and reaches mean abs q8
  error 0.49609375 with max error 1 and 1536/1536 rows within tolerance
- added `scripts/export_down_proj_slice.py`
- added `scripts/validate_down_proj_slice.py`
- added `make smollm2-block-down-proj-all`; the generated `down_proj` target
  consumes full generated SwiGLU, runs a ROM-backed 1536-input x 576-output
  qlinear slice, applies output requantizer `mul=1845, shift=19` plus per-row
  accumulator bias calibration, exactly matches the full q8 trace checkpoint,
  preserves two `$mem_v2` memories, and maps the weight ROM to 384 ECP5
  `DP16KD` block RAMs
- added `scripts/export_mlp_residual_slice.py`
- added `scripts/validate_mlp_residual_slice.py`
- added `make smollm2-block-mlp-residual-all`; the generated final residual
  target consumes the generated attention residual and generated `down_proj`
  output, applies `hidden_multiplier=1755`, `o_proj_multiplier=15944`, and
  `shift=14`, passes validation/sim/lint/generic synthesis, and reaches the
  final `hidden_out` checkpoint with mean abs q8 error 0.5243055555555556, max
  error 1, and 576/576 rows within the final abs <= 4 tolerance
- added `scripts/export_block_aggregate.py`
- added `scripts/validate_block_aggregate.py`
- added `make smollm2-block-aggregate-all`; the generated aggregate records the
  15 planned block nodes plus the 9 generated stage artifacts from QKV through
  final residual, emits `smollm2_block_generated.sv` as a block-level
  reference-vector `hidden_in -> hidden_out` contract wrapper, and passes
  validation/sim/lint/generic synthesis with the same final hidden_out delta
  metrics
- calibrated row synthesis was still interrupted after several minutes in the
  current generic Yosys flow
- current element-parallel SwiGLU generic synthesis was interrupted after
  several minutes; a serialized LUT/multiply schedule is the next
  synthesis-oriented backend improvement

Next, choose between building a true scheduled monolithic full-block wrapper for
the SmolLM2 trace or moving to M5's tiny autoregressive end-to-end model using
the aggregate contract as the M4 handoff.

### M5: Tiny End-to-End Transformer

Status: initial partition-aware autoregressive target complete.

Run a very small full autoregressive model end-to-end in RTL simulation:

- tiny vocab
- tiny hidden size
- one or two layers
- same execution structure as the real model

The goal is token generation from hardware simulation, not model quality.

Current result:

- added `scripts/export_tiny_autoregressive.py`
- added `scripts/validate_tiny_autoregressive.py`
- added `make tiny-autoregressive-all`
- generated a deterministic tiny decoder-style model with vocab size 16,
  hidden size 8, two logical layer partitions, and four autoregressive token
  steps
- `chip0` owns embedding/layer0 weights and `chip1` owns layer1/lm_head weights
- the generated IR exposes `e_block0_hidden_packet` as a signed int8 dim-8
  hidden-state packet from `chip0` to `chip1`
- seed token `3` generates `[12, 9, 6, 6]`
- artifact validation, simulation, Verilator lint, and generic Yosys synthesis
  pass
- current generated wrapper is combinational/unrolled and synthesizes to
  198381 generic cells, so the next M5 backend step is a serialized token-loop
  schedule that reuses small MAC/argmax datapaths
- added `make tiny-autoregressive-serial-all`; the serialized backend exposes a
  clocked `start`/`busy`/`done` interface, generates the same `[12, 9, 6, 6]`
  sequence in 1186 cycles, passes sim/lint/generic synthesis, and reduces
  generic cells to 19441
- added `make tiny-autoregressive-serial-rom-all`; the serialized backend now
  has explicit local memory files for chip0 embedding/layer0 and chip1
  layer1/lm_head weights, preserves 7 `$mem_v2` cells under Yosys
  `memory -nomap`, generates the same token sequence in 1186 cycles, and
  synthesizes to 6550 generic cells
- the tiny artifact and IR schedule now make memory traffic explicit: 264 int8
  reads per token, 1056 total int8 reads over four generated tokens, and 32
  bytes of `chip0 -> chip1` hidden-state packet traffic
- the local-ROM backend now has an ECP5 coarse memory check; because the toy
  memories are very small it asserts 7 `$mem_v2` cells and 0 `DP16KD` cells
  rather than forcing wasteful block-RAM mapping
- added `scripts/export_tiny_memory_scale.py`
- added `scripts/validate_tiny_memory_scale.py`
- added `make tiny-autoregressive-memory-scale-all`; the scaled probe keeps the
  same two-chip local memory ownership, raises the default dimensions to vocab
  512 and hidden 128, stores 163840 int8 values, records 98432 int8 reads per
  token, and maps the synchronous local ROMs to 74 ECP5 `DP16KD` block RAMs
- the scaled probe artifact/IR now declares one bank per logical memory, one
  read port per bank, two concurrent read ports per logical chip, four probe
  reads per enabled cycle, and a minimum read-cycle floor of 24608 cycles per
  token at those declared ports
- the scaled probe now includes a serialized arbitration profile for one read
  issue port per logical chip; `chip1` is the bottleneck at 81920 cycles per
  token, `chip0` has 65408 idle cycles per token, and the four-step schedule
  takes 327680 serialized arbitration cycles
- the memory-tier metadata now marks local FPGA BRAM as the active tier and
  reserves board-memory and inter-chip-link tiers for later bandwidth/latency
  modeling
- the generated RTL now exposes the serialized arbitration profile through
  `arb_start`/`arb_busy`/`arb_done`, cycle counters, per-chip issue counters,
  and per-chip idle counters; simulation validates 327680 cycles with exact
  issue/idle counts
- the generated RTL now exposes tier projections through `tier_select` and
  projected cycle outputs: local BRAM 327680 cycles, board memory 2621440
  cycles, and inter-chip hidden-packet transport 8192 cycles
- added `scripts/export_capacity_planner.py`
- added `scripts/validate_capacity_planner.py`
- added `make capacity-planner-all`; the generated capacity plan models 8B
  4-bit, 27B 4-bit, and 27B 8-bit under 16 GiB board-memory partitions, 1024
  KiB FPGA BRAM partitions, and 12% metadata/scale overhead
- current capacity estimates are 4.17 GiB for 8B 4-bit, 14.08 GiB for 27B
  4-bit, and 28.16 GiB for 27B 8-bit; BRAM-only storage would require 4273,
  14420, and 28840 partitions respectively
- the planner now includes rough layer/block partition profiles: 8B class is
  32 layers x hidden 4096, 27B class is 48 layers x hidden 5120, with int8
  hidden packets
- using an 8B-parameter compute-partition cap, the 27B cases map to four
  compute partitions of about 12 layers each; 27B 4-bit stores about 3.52 GiB
  per compute partition, 27B 8-bit stores about 7.04 GiB, and both generate
  about 15360 hidden-packet bytes per token across three partition boundaries

- the planner now estimates timing from 16 GB/s board memory per compute
  partition and 1 GB/s inter-partition links; naive full-weight streaming costs
  280 ms/token for 8B 4-bit, 236.25 ms/token for 27B 4-bit, and 472.5 ms/token
  for 27B 8-bit, while 27B hidden-packet transfer is only about 16 us/token
- the planner now includes reuse/bandwidth sensitivity. For 27B 4-bit, either
  16x reuse or 16x board-memory bandwidth reduces the memory-only estimate to
  14.76 ms/token, while combining both reaches 0.92 ms/token. For 27B 8-bit,
  16x reuse plus 16x bandwidth reaches 1.84 ms/token.
- the planner now includes an explicit BRAM tile residency model. With the
  default 1024 KiB BRAM tile, one tile load costs 66 us at 16 GB/s. The 27B
  4-bit case needs 3605 tile loads per compute partition and amortizes to
  14.76 ms/token at 16x tile reuse; the 27B 8-bit case needs 7210 tile loads
  and amortizes to 29.53 ms/token.
- the planner now includes concrete tile reuse schedules. The default
  `batch_4_sequence_4` schedule processes 16 token slots per tile sweep and
  counts whole-tile load padding, giving 14.87 ms/token for 27B 4-bit and
  29.74 ms/token for 27B 8-bit.

Next, model activation buffering and compute issue order for the default BRAM
tile schedule.

### M6: Scale Toward SmolLM2-135M

Status: initial capacity model started.

Increase dimensions and memory realism until simulation and synthesis limits are
clear. Use this to decide what maps to FPGA fabric, BRAM, external RAM, or an
ASIC memory/compiler strategy.

### M7: FPGA Backend

Status: pending.

Select a board once available. Preferred class: Lattice ECP5, ideally 85F. Use
iCE40 only as a learning target because it is likely too small for meaningful
LLM acceleration experiments.

### M8: ASIC-Oriented RTL

Status: pending.

After the FPGA prototype and verification approach are credible, remove
FPGA-specific assumptions and prepare ASIC-target RTL and physical-design
experiments.
