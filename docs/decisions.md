# Decisions

## 2026-07-28: Project Artifact Is a Compiler/Flow

The main deliverable is not one hand-written RTL implementation of one model.
The main deliverable is a repeatable process that can be rerun for another model
later.

Boundary:

```text
model-specific adapter
    -> canonical hardware IR
    -> quantizer/scheduler/memory compiler
    -> RTL and test-vector generator
```

## 2026-07-28: Start With Frozen Inference

The model is frozen before hardware generation:

- no FPGA-side fine-tuning
- no dynamic model modification
- fixed topology
- fixed quantization
- fixed weights/constants
- minimal control required for inference

This matches the long-term goal of eventually burning an LLM-like inference
engine into silicon.

## 2026-07-28: Do Not Replicate a GPU

The design should avoid GPU-style generality unless it is necessary for
correctness or model portability. The expected hardware style is a scheduled,
model-specific inference datapath with reusable primitives and compiled memory
layout.

## 2026-07-28: First Candidate Model

Use `HuggingFaceTB/SmolLM2-135M` as the first real model candidate.

Reasons:

- small enough to inspect and process locally
- real decoder-only transformer
- conventional enough to teach the compiler path
- Apache-2.0 license
- part of a family that scales to larger variants

Do not start with the instruct variant. Use the base model first to validate raw
inference.

## 2026-07-28: First Hardware Primitive

Start with a signed int8 frozen linear layer:

```text
int8 input vector
    -> int8 frozen weights
    -> int32 accumulation
    -> fixed right shift
    -> int16 output
```

The initial RTL reuses one multiply-accumulate datapath across rows and columns.
This is intentionally small and slow; it is a correctness and flow milestone.

## 2026-07-28: Preferred FPGA Class

Prefer Lattice ECP5 for serious FPGA experiments. ECP5-85F is the preferred
first serious target when available.

iCE40 is acceptable for learning the tool flow, but it is too small to be the
main target for the LLM-to-hardware direction.

## 2026-07-28: Avoid PyTorch for Initial Tensor Export

The first real checkpoint export path reads safetensors directly and converts
BF16 values to Python floats from raw bits. This keeps the exporter lightweight:
`numpy`, `safetensors`, and `huggingface_hub` are enough for the current slice
export path.

PyTorch may still be useful later for full-model reference traces, but it is not
required for the first real tensor-to-RTL milestone.

## 2026-07-28: Generated Linear Data Uses a Reusable Engine

The linear exporter no longer emits a full bespoke datapath for each tensor
slice. It emits a model-specific wrapper containing frozen constants and
instantiates `rtl/qlinear_engine.sv`.

This keeps datapath/control changes in source RTL while generated files carry
model-specific data and test vectors. That boundary is closer to the intended
model frontend -> IR -> backend architecture.

## 2026-07-28: Linear IR Version 1

The first canonical IR artifact is `linear_ir.json` with `ir_version: 1`.

It records:

- source tensor identity
- linear shape
- signed integer numeric formats
- symmetric per-tensor quantization
- arithmetic-right-shift requantization
- single-MAC serial schedule
- generated case-ROM storage layout
- generated backend file names
- verification vector count

Backend generation consumes this IR for shape, numeric formats, quantization
shift, memory layout, and backend filenames. Artifact payload still carries
large value arrays and test vectors.

## 2026-07-28: RMSNorm Starts With Power-of-Two Approximation

The first RMSNorm primitive computes mean square, but approximates the RMS
denominator as a power-of-two shift derived from the mean-square magnitude.

Reason:

- an exact integer square root plus variable division simulated correctly but
  took too long to synthesize for a first baseline
- the power-of-two approximation passes simulation, lint, and synthesis
- the approximation makes the resource/accuracy tradeoff explicit before
  optimizing or introducing a reciprocal lookup/Newton step later

## 2026-07-28: Multi-Chip Placement Uses One-Chip As Degenerate Case

The project should support splitting larger frozen models across multiple chips,
but early FPGA tests should still work on one device.

Decision:

- generated op IRs include `device_topology` and `placement`
- current generated ops use one logical device, `chip0`
- current partition kind is `full_op`
- one-chip execution is represented as `shard.count = 1`
- add block-aware placement/partition fields before full transformer-block IR
- start with layer-block partitioning and hidden-state packet interfaces

This checkpoint is now recorded as M3.5 so it is not missed.

## 2026-07-28: Prefer Serialized RMSNorm For FPGA Baseline

The first static RMSNorm and the serialized RMSNorm use the same intentionally
rough power-of-two denominator approximation. The serialized version is the
better FPGA baseline for now.

Reason:

- `rmsnorm_static` synthesized to 5548 generic cells
- `rmsnorm_serial_static` synthesized to 2360 generic cells
- the serialized design passed the same checked simulation cases
- extra cycles are acceptable at this stage because the project is optimizing
  for a minimal frozen inference datapath, not GPU-like throughput

Keep reciprocal lookup or Newton refinement as later accuracy options. Make that
decision after a block-level reference trace shows how much RMSNorm error the
rest of the quantized block can tolerate.

## 2026-07-29: RMSNorm IR Carries Backend Schedule

RMSNorm generation now records an explicit schedule in `rmsnorm_ir.json`.

Current schedule choices:

- `serial`: serialized reduction/output, `start`/`busy`/`done` handshake,
  implemented by `rtl/rmsnorm_serial_engine.sv`
- `parallel_static`: parallel reduction/output, `start`/`done` handshake,
  implemented by `rtl/rmsnorm_engine.sv`

Default generated RMSNorm exports use `serial`. This keeps the generated path
aligned with the FPGA baseline while preserving the wider engine as a comparison
backend.

## 2026-07-29: Composition Bridges Must Be Explicit

The first generated composition connects RMSNorm output to qlinear input through
an explicit signed saturating cast:

```text
RMSNorm int16 output
    -> signed saturating int16-to-int8 bridge
    -> qlinear int8 input
```

Reason:

- hidden activation width changes are part of the quantized hardware contract
- explicit bridge nodes can be tested against Python reference values
- future graph/block IR can decide whether a bridge is a cast, requantizer,
  packetizer, or chip-to-chip transfer

The current tiny composition keeps this as an in-wrapper adapter. Later block IR
should promote adapters to named graph edges when they affect partitioning or
accuracy.

## 2026-07-29: Graph IR Is The Block-Level Boundary

Generated compositions now emit `graph_ir.json` as the first canonical graph IR
skeleton.

Decision:

- graph inputs and outputs are named explicitly
- operation nodes carry shape, numeric format, schedule, backend, and placement
- adapter nodes are first-class graph nodes
- edges carry shape, numeric format, and stream names
- graph-level placement defaults to one logical device, `chip0`
- node placement also uses `chip0` with `partition_kind = full_op`

This is the boundary that should grow into transformer-block IR. Before adding
a full block, extend this graph IR with block-aware placement and chip-to-chip
edge semantics.

## 2026-07-29: One-Chip Graph Is A Partitioned Graph

The graph IR now treats the current one-chip generated composition as a real
partitioned graph:

```text
partitioning.strategy = single_device_full_graph
block0.device = chip0
block0.node_ids = [rms0, bridge0, linear0]
inter_block_edges = []
```

Every graph node has `placement.block`, and every graph edge has `transport`.
For the current graph, all transports are local `chip0 -> chip0`.

Decision:

- keep one-chip execution as the degenerate partition plan
- use `layer_block` as the default block kind
- represent future inter-chip hidden states as `hidden_state_packet` edges
- place adapters in the producer block by default until a link endpoint backend
  exists

## 2026-07-29: First Multi-Chip Graph Uses Layer Blocks

The first generated multi-chip graph example uses two layer blocks:

```text
block0 on chip0: rms0, bridge0
block1 on chip1: linear0
inter_block_edges = [e_bridge0_linear0]
```

The crossing edge is represented as:

```text
transport.kind = hidden_state_packet
source_device = chip0
dest_device = chip1
packet_format = signed int8, dim 4
```

Decision:

- use layer-block partitioning as the first multi-chip strategy
- keep tensor sharding out of scope for now
- keep adapters in the producer block for the initial graph examples
- validate multi-chip placement at the IR level before generating multi-chip RTL

## 2026-07-29: Plan Transformer Block Before RTL

The project now exports a plan-only graph for one SmolLM2 decoder block.

Decision:

- do not generate full transformer-block RTL directly from the model yet
- first validate the block node order, dimensions, placement, and packet
  boundaries
- split the first planned block into an attention-side block on `chip0` and an
  MLP-side block on `chip1`
- packetize the attention residual handoff to the MLP block as signed int8,
  dim 576
- require a Python reference trace for named checkpoints before RTL generation

This keeps the flow compiler-oriented: model config -> graph plan -> reference
trace -> generated RTL.

## 2026-07-29: Trace The Planned Block Before RTL

The first SmolLM2 transformer-block implementation should be driven by a Python
reference trace, not by direct RTL generation from the plan alone.

Decision:

- `block_graph_plan.json` names the required checkpoints and partition metadata
- `block_trace.json` provides q8 checkpoint vectors for those names
- float32 values in the trace are diagnostic, while q8 values are the RTL
  comparison contract
- initial tolerance is q8 absolute error <= 2 for intermediate activations and
  <= 4 for `hidden_out`
- first RTL generation should cover a small subgraph, starting with
  `attn_norm -> q_proj`, before expanding to the full block

## 2026-07-29: First Block RTL Is Dimension-Sliced

The first generated transformer-block RTL slice is intentionally smaller than a
real SmolLM2 projection.

Decision:

- generate `attn_norm -> q_proj` first, because it is the first real planned
  block subgraph
- keep it at 4 inputs x 3 outputs for the initial HDL smoke test
- mark the artifact as `dimension_slice = true`
- keep `block0_attention` on `chip0` placement metadata in the artifact/IR
- do not claim this as a full `q_proj` checkpoint match
- next step is a full-row q_proj path, which requires widening the qlinear
  row/column address interface beyond the current 8-bit fields

## 2026-07-29: Full-Row q_proj Exposes Calibration Work

The qlinear engine now has parameterized row/column address widths, and the
first 576-input x 1-output `attn_norm -> q_proj` generated path passes HDL
checks.

Decision:

- keep the full-row target even though it does not match the trace q8 checkpoint
  yet
- treat the current result, hardware-style `[-20]` versus trace q8 `[-58]`, as
  a calibration signal rather than a failed infrastructure milestone
- next decide the activation-scale contract between RMSNorm and qlinear
- qlinear output shift/scale should be derived from the trace/IR quantization
  contract, not only from `ceil(log2(in_dim))`

## 2026-07-29: Simple q_proj Shift Calibration Is Insufficient

The first calibration report compares simple activation modes, weight-scale
modes, and arithmetic shifts for q_proj against the Python trace q8 checkpoint.

Decision:

- keep the report as a generated artifact and validation target
- best simple 64-row candidate is raw RMSNorm saturating cast, selected-row
  symmetric q_proj weights, and shift `8`
- that candidate has mean abs q8 error `4.562`, max error `14`, and only
  `22/64` rows within q8 abs tolerance `2`
- do not expand output rows as if the block is calibrated
- next introduce scale-aware requantization for the RMSNorm-to-qlinear bridge
  and/or qlinear output rather than trying more fixed shifts

## 2026-07-30: Calibrated Row Needs Synchronous ROM Backend

Scale-aware fixed-point requantization gets the first calibrated 576-input q_proj
row inside q8 tolerance.

Decision:

- add fixed-point multiplier/shift output requantization to `qlinear_engine`
- keep multiplier `1` as the default so existing arithmetic-shift generated
  paths remain stable
- current hardware-feasible q_proj settings use RMSNorm bridge `mul=2, shift=0`
  and qlinear output requantizer `mul=311, shift=17`
- calibrated row 0 emits `[-60]` versus trace q8 `[-58]`
- `memory_array` storage works for simulation/lint but still does not synthesize
  quickly enough for the calibrated full-row target
- `readmemh_sync` plus `qlinear_sync_engine` provides the correct synchronous
  ROM timing contract for simulation/lint
- generated bridge scaling is serialized to avoid 576 parallel bridge
  multipliers
- the calibrated-row aggregate now includes a Yosys `memory -nomap` check that
  validates the q_proj ROM remains as a `$mem_v2` cell
- the calibrated-row aggregate now includes an ECP5 `coarse:map_ffram` check
  that validates the q_proj ROM maps to one `DP16KD` block RAM
- fixed-point exporter references must use RTL-style arithmetic right shifts,
  not host floating-point rounding
- calibrated output expansion is parameterized by
  `SMOLLM2_BLOCK_CALIBRATED_ROWS`, with the default 64-row q_proj target mapping
  to sixteen ECP5 `DP16KD` block RAMs
- generated projection slices now accept q_proj, k_proj, and v_proj with
  projection-specific qlinear requantizer settings
- do not make calibrated full-row synthesis a normal aggregate target yet

## 2026-07-30: QKV Projection Is A Scheduled Shared-Norm Slice

The first attention-input composition runs q_proj, k_proj, and v_proj behind one
shared attn_norm/bridge stage instead of generating three independent
normalization passes.

Decision:

- represent QKV as one scheduled generated slice, not as one monolithic parallel
  datapath
- keep q_proj, k_proj, and v_proj as separate synchronous ROM-backed projection
  schedules with projection-specific qlinear requantizer settings
- concatenate q/k/v outputs in the generated verification contract
- preserve the one-chip placement metadata now so a later scheduler can place
  the QKV producer and attention consumer on one chip or across chips
- validate memory structure with both generic `$mem_v2` preservation and ECP5
  `DP16KD` mapping checks
- next backend issue is the RoPE/KV-cache boundary and minimal attention-side
  continuation after QKV

## 2026-07-30: First RoPE/KV-Cache Boundary Uses Position-Zero Identity

The first post-QKV generated slice uses the current reference trace contract:
one token at position 0. Under that contract, RoPE is identity and
single-token grouped attention forwards the current value head.

Decision:

- make RoPE and KV-cache explicit generated nodes even while RoPE is identity
- expose a KV-cache write-valid pulse and position field in RTL
- verify q_rope, k_cache, v_cache, and first-head attention as one concatenated
  output contract
- keep QKV as an instantiated producer instead of duplicating projection RTL in
  the attention-input wrapper
- use hierarchical Yosys memory validation for generated wrappers around
  parameterized submodules
- next backend issue is expanding from the first 64-row head slice to the full
  grouped-attention shape before generating o_proj

## 2026-07-30: Full Attention Shape Can Precede Full KV Coverage

The first 576-row attention-output target deliberately keeps the QKV producer at
one 64-row head slice. It repeats that generated value head across the full
attention output shape under the current single-token grouped-attention
contract.

Decision:

- separate "full output shape" from "full KV-head coverage"
- use `attention_rows` as an explicit generated artifact/IR field
- keep the first full-shape target memory-equivalent to the 64-row QKV producer
- do not claim trace attention checkpoint parity until k_proj/v_proj cover all
  192 KV rows
- next backend issue is generating all 3 KV heads and routing them through the
  grouped-attention repeat pattern

## 2026-07-30: Full KV-Head Routing Precedes o_proj

The attention path now has all 3 KV heads generated for k_proj/v_proj while
keeping q_proj at the first 64-row query head slice.

Decision:

- allow heterogeneous QKV row counts in the generated QKV artifact/IR
- use q=64, k=192, v=192 as the first full-KV attention routing target
- keep the grouped-attention output at 576 rows so o_proj sees the right shape
  later
- record trace attention deltas in the generated attention artifact
- do not generate o_proj until the generated attention vector is calibrated
  against the trace checkpoint

## 2026-07-31: Attention Mismatch Is Primarily Output Scale

The first attention calibration report compares the generated KV-full attention
vector against the trace checkpoint by output head and KV head.

Decision:

- keep the report as a generated artifact before changing RTL
- treat the current mismatch as mostly attention/v output scale: global
  requantizer `mul=2, shift=0` improves mean abs q8 error from 7.015625 to
  1.5729166666666667
- apply the global output requantizer first because every KV-head group picks
  the same simple scale
- defer per-head/per-channel calibration until after the global correction is
  simulated and checked

## 2026-07-31: Apply Global Attention Output Requantizer

The KV-full attention target now emits a requantized attention vector instead of
raw repeated `v_cache` lanes.

Decision:

- make attention-output requantization explicit in the generated artifact,
  graph IR numeric metadata, and attention contract
- keep identity requantization as the exporter default for smaller attention
  smoke targets
- pass `mul=2, shift=0` only for the KV-full attention target
- use the calibrated trace deltas as the next o_proj input decision point:
  max q8 delta 5, mean abs delta 1.5729166666666667, and 450/576 rows within
  abs <= 2

## 2026-07-31: Start o_proj From Calibrated Attention

The first `o_proj` target consumes the generated calibrated 576-row attention
vector rather than stopping for finer attention-output calibration.

Decision:

- export `o_proj` as a ROM-backed `qlinear_sync_engine` slice
- start with 64 output rows to validate the attention-to-output-projection
  boundary before scaling to the full hidden width
- calibrate the `o_proj` qlinear output scale from accumulators against the
  trace checkpoint; the first slice uses `mul=291, shift=17`
- treat the 64-row result as good enough to extend: mean abs q8 error 0.515625,
  max q8 error 2, and 64/64 rows within abs <= 2

## 2026-07-31: Keep Full o_proj as Shape Target Until Calibrated

The generated `o_proj` path now reaches full hidden width.

Decision:

- keep 64-row and 128-row targets as trace-tight calibration checkpoints
- add a full 576-row target to prove shape, scheduling, simulation, lint, and
  memory mapping
- do not treat the full target as ready for attention residual yet: its global
  output requantizer `mul=1629, shift=18` leaves max q8 error 12
- next improve full-width `o_proj` calibration, likely with grouped or per-row
  calibration metadata, before adding `attn_residual`

## 2026-07-31: Full o_proj Needs Per-Row Requantization

The full-width `o_proj` calibration report shows that a single global output
scale is the remaining problem.

Decision:

- keep the global full-width target as a shape/scheduling/memory check
- apply per-row fixed-point output requantization next, because the report
  improves max q8 error from 12 to 2 and brings all 576 rows within abs <= 2
- store the per-row scale table as generated calibration metadata first; then
  decide whether RTL should implement it as small ROMs or grouped scale tables
- track scale-table size explicitly because this is a real hardware cost, even
  though the current table has only 23 unique `(multiplier, shift)` pairs

## 2026-07-31: Apply Full o_proj Per-Row Requantization

The generated full-width `o_proj` RTL now consumes the calibration table through
a row-requantized qlinear engine.

Decision:

- add `rtl/qlinear_sync_engine_row_requant.sv` instead of changing existing
  global-scale qlinear users
- keep the per-row scale table generated in the wrapper for now; later passes
  can compact the 23 unique scale pairs into grouped table storage
- accept the ECP5 memory increase from 144 to 146 `DP16KD` because the full
  output is now trace-tight enough for the residual experiment
- next wire `attn_residual`

## 2026-07-31: Add Calibrated Attention Residual

The generated attention-side block now reaches the `attn_residual` checkpoint.

Decision:

- consume the original q8 hidden input and the full-width per-row `o_proj`
  output as two explicit generated inputs
- calibrate the residual add with one fixed-point pair per input:
  `hidden_multiplier=1979`, `o_proj_multiplier=1304`, `shift=11`
- keep the residual wrapper combinational and element-parallel for this first
  target; later scheduling can serialize it if area pressure requires that
- treat the result as trace-tight enough for the MLP boundary: mean abs q8
  error 0.5260416666666666, max q8 error 2, and 576/576 rows within abs <= 2
- next wire `mlp_norm` from the generated attention residual
