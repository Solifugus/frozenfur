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

Status: in progress.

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
- calibrated row synthesis was still interrupted after several minutes in the
  current generic Yosys flow

Next, wire `mlp_norm` from the generated attention residual.

### M5: Tiny End-to-End Transformer

Status: pending.

Run a very small full autoregressive model end-to-end in RTL simulation:

- tiny vocab
- tiny hidden size
- one or two layers
- same execution structure as the real model

The goal is token generation from hardware simulation, not model quality.

### M6: Scale Toward SmolLM2-135M

Status: pending.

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
