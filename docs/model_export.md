# Model Export

The first exporter lives at `scripts/export_linear.py`.

It currently supports two sources:

- `sample`: deterministic built-in floating-point weights, quantized to int8
  and emitted as generated RTL/testbench artifacts.
- `hf`: a local Hugging Face safetensors checkpoint directory.

The generated artifact directory contains:

- `linear_artifact.json`
- `linear_ir.json`
- `qlinear_generated.sv`, a model-specific constant wrapper
- `tb_qlinear_generated.sv`

The backend renderer uses `linear_ir.json` as the contract for shape, numeric
formats, quantization shift, memory layout, and backend file names. The artifact
JSON carries the actual constants and reference vectors.

The reusable datapath/control engine is source RTL:

- `rtl/qlinear_engine.sv`

Run the offline sample path:

```bash
make generated-all
```

This now validates `linear_ir.json` before simulation/lint/synthesis.

Run the real SmolLM2 tensor-slice path after downloading the model:

```bash
make smollm2-linear-all
```

This path also validates the IR.

Run the real SmolLM2 RMSNorm scale-slice path:

```bash
make smollm2-rmsnorm-all
```

This exports `model.layers.0.input_layernorm.weight`, validates
`rmsnorm_ir.json`, simulates the generated wrapper, runs Verilator lint, and
runs a `synth -noabc` synthesis check.

The generated RMSNorm path is schedule-selectable. The default is the serialized
backend:

```bash
python3 scripts/export_rmsnorm.py \
  --model-dir models/SmolLM2-135M \
  --tensor model.layers.0.input_layernorm.weight \
  --dim 4 \
  --out-dir generated/smollm2_rmsnorm \
  --schedule serial
```

The wider one-cycle-style backend remains available for comparison:

```bash
python3 scripts/export_rmsnorm.py \
  --model-dir models/SmolLM2-135M \
  --tensor model.layers.0.input_layernorm.weight \
  --dim 4 \
  --out-dir generated/smollm2_rmsnorm \
  --schedule parallel_static
```

Run the first tiny generated composition:

```bash
make smollm2-composed-all
```

This composes the generated SmolLM2 RMSNorm slice with the generated SmolLM2
qlinear slice:

```text
rmsnorm input:      [120, -80, 40, -160]
rmsnorm output:     [4, -4, -3, 10]
bridge to int8:     [4, -4, -3, 10]
qlinear output:     [-541, 38, -55]
```

The composition emits `composed_artifact.json`, `composed_ir.json`,
`graph_ir.json`, `composed_generated.sv`, and `tb_composed_generated.sv`.

`graph_ir.json` is the first canonical graph IR skeleton. It names graph
inputs/outputs, nodes, typed edges, schedules, backend hooks, verification
checkpoints, and one-chip placement hooks.

Run the first two-block graph partition example:

```bash
make smollm2-partition-all
```

This emits `generated/smollm2_partitioned_graph/graph_ir.json` with `rms0` and
`bridge0` placed on `chip0`, `linear0` placed on `chip1`, and
`e_bridge0_linear0` represented as a `hidden_state_packet` edge.

Run the plan-only SmolLM2 transformer-block graph:

```bash
make smollm2-block-plan-all
```

This emits `generated/smollm2_block_plan/block_graph_plan.json`. It validates
the block node list, SmolLM2 dimensions, attention/MLP layer-block placement,
and packetized residual handoff edges. It does not generate full block RTL.

Run the SmolLM2 transformer-block Python reference trace:

```bash
make smollm2-block-trace-all
```

This emits `generated/smollm2_block_trace/block_trace.json`. The trace loads
real SmolLM2 layer-0 tensors from safetensors, runs the planned single-token
node sequence, and records the q8 checkpoint vectors named by
`block_graph_plan.json`. It is the reference contract for the next generated RTL
slice.

Run the first generated transformer-block RTL slice:

```bash
make smollm2-block-slice-all
```

This emits `generated/smollm2_block_slice/block_slice_ir.json`,
`block_slice_artifact.json`, `block_slice_generated.sv`, and
`tb_block_slice_generated.sv`. The current slice covers `attn_norm -> q_proj`
for 4 inputs x 3 outputs, using real layer-0 weights and block placement
metadata. It is a generated RTL smoke test, not a full 576-wide q_proj
checkpoint match yet.

Run the first full-input q_proj row:

```bash
make smollm2-block-full-row-all
```

This emits `generated/smollm2_block_full_row/block_slice_ir.json` and generated
RTL/testbench files for 576 inputs x 1 q_proj output row. It passes the HDL
checks, but the current hardware-style q8 output is `[-20]` versus trace q8
`[-58]`, so the next task is quantization calibration.

Run the q_proj calibration report:

```bash
make smollm2-block-calibration-all
```

This emits `generated/smollm2_block_calibration/block_calibration.json`. It
compares simple activation bridge, weight scale, output shift, and fixed-point
requantization candidates against the selected projection q8 trace checkpoint.
Current hardware-feasible settings use bridge `mul=2, shift=0`; q_proj uses
qlinear `mul=311, shift=17`, k_proj uses `mul=275, shift=17`, and v_proj uses
`mul=677, shift=18`.

Run the calibrated full-input q_proj row:

```bash
make smollm2-block-calibrated-row-all
```

This emits `generated/smollm2_block_calibrated_row/block_slice_ir.json` and
generated RTL/testbench files. It checks 576 inputs x 1 q_proj row and currently
simulates to `[-60]` against trace q8 `[-58]`. This target intentionally stops
at simulation/lint; the current combinational `memory_array` storage still needs
to become a mapped or memory-preserved ROM backend before synthesis is
practical. The current `readmemh_sync` target is correct for simulation/lint,
and the calibrated-row aggregate validates that Yosys preserves the q_proj ROM
as a `$mem_v2` cell under `memory -nomap`, but generic Yosys synthesis still
does not complete in a practical time. The same aggregate also runs an ECP5
mapping check through `coarse:map_ffram` and validates one `DP16KD` block RAM.
The parameterized calibrated target defaults to 64 q_proj rows; its first eight
hardware-style expected outputs are `[-60, -77, -51, -27, 41, -55, 56, 50]`,
and it validates sixteen ECP5 `DP16KD` block RAMs. Smaller smoke runs can set
`SMOLLM2_BLOCK_CALIBRATED_ROWS`, `SMOLLM2_BLOCK_CALIBRATED_ROWS_GEN`, and
`SMOLLM2_BLOCK_CALIBRATED_ROWS_BUILD`. The exporter also accepts
`--projection q_proj|k_proj|v_proj`.

Run the scheduled QKV projection slice:

```bash
make smollm2-block-qkv-all
```

This emits `generated/smollm2_block_qkv/qkv_slice_ir.json`,
`qkv_slice_artifact.json`, `qkv_slice_generated.sv`, and
`tb_qkv_slice_generated.sv`. It reuses one `attn_norm` and bridge stage, then
runs q_proj, k_proj, and v_proj sequentially with separate synchronous ROMs and
projection-specific qlinear requantizer settings. The target validates 192
concatenated q/k/v int8 outputs, passes simulation and lint, preserves three
Yosys `$mem_v2` memories, and maps to forty-eight ECP5 `DP16KD` block RAMs.

Run the first post-QKV attention-input boundary:

```bash
make smollm2-block-attention-input-all
```

This emits `generated/smollm2_block_attention_input/attention_input_slice_ir.json`,
`attention_input_slice_artifact.json`, `attention_input_slice_generated.sv`, and
`tb_attention_input_slice_generated.sv`. For the current one-token,
position-zero trace, RoPE is identity and the first-head attention output
forwards v_cache. The target validates 256 concatenated
q_rope/k_cache/v_cache/attention int8 outputs, checks the KV-cache write pulse,
passes simulation and lint, preserves the inherited three `$mem_v2` memories,
and maps the inherited QKV ROMs to forty-eight ECP5 `DP16KD` block RAMs.

Run the first full attention-output shape target:

```bash
make smollm2-block-attention-full-all
```

This uses the same generated 64-row QKV producer, but exports
`attention_rows=576`. For the current one-token trace, it repeats the generated
value head across the 9 attention heads and validates 768 concatenated int8
outputs: q_rope, k_cache, v_cache, and the 576-row attention vector. This proves
the full attention-output shape and wrapper checks before expanding k_proj/v_proj
to all 192 KV rows.

Run the KV-full attention target:

```bash
make smollm2-block-attention-kvfull-all
```

This exports q=64, k=192, and v=192 QKV rows, then routes all 3 generated value
heads into the 576-row grouped-attention output. It validates 1024 concatenated
q_rope/k_cache/v_cache/attention int8 outputs and maps the inherited QKV ROMs to
112 ECP5 `DP16KD` block RAMs. The generated artifact applies attention-output
requantizer `mul=2, shift=0` and records the trace attention delta; the current
max q8 delta is 5 and mean abs delta is 1.5729166666666667.

Run the attention calibration report:

```bash
make smollm2-block-attention-calibration-all
```

This emits `generated/smollm2_block_attention_calibration/attention_calibration.json`.
After the generated RTL applies `mul=2, shift=0`, the report confirms identity
is the best remaining global scale and the calibrated attention q8 comparison is
max delta 5, mean abs delta 1.5729166666666667, and 450/576 rows within
abs <= 2.

Run the first `o_proj` slice fed by calibrated attention:

```bash
make smollm2-block-o-proj-all
```

This emits `generated/smollm2_block_o_proj/o_proj_slice_ir.json` and generated
RTL/testbench files. The 64-row slice uses qlinear output requantizer
`mul=291, shift=17`, reaches max q8 delta 2 and mean abs delta 0.515625 against
the trace `o_proj` checkpoint, and maps its ROM to 16 ECP5 `DP16KD` block RAMs.

Run larger `o_proj` shape targets:

```bash
make smollm2-block-o-proj-rows128-all
make smollm2-block-o-proj-full-all
```

The 128-row target keeps `mul=291, shift=17`, stays within max q8 delta 2, and
maps to 32 ECP5 `DP16KD` block RAMs. The full 576-row target maps to 144
`DP16KD` block RAMs and passes sim/lint/memory checks, but its global
requantizer `mul=1629, shift=18` leaves max q8 delta 12, so full-width
calibration should be improved before the attention residual add.

Run the full-width `o_proj` calibration report:

```bash
make smollm2-block-o-proj-calibration-all
```

This emits `generated/smollm2_block_o_proj_calibration/o_proj_calibration.json`.
Per-row fixed-point requantization improves the full-width comparison to max q8
delta 2, mean abs delta 0.08506944444444445, and 576/576 rows within abs <= 2.

Run the full-width per-row `o_proj` RTL target:

```bash
make smollm2-block-o-proj-full-perrow-all
```

This applies the generated per-row scale table in
`rtl/qlinear_sync_engine_row_requant.sv`, keeps max q8 delta 2, and maps to 146
ECP5 `DP16KD` block RAMs.

Run the attention residual add target:

```bash
make smollm2-block-attention-residual-all
```

This emits `generated/smollm2_block_attention_residual/attention_residual_ir.json`
and generated RTL/testbench files. The residual target consumes the original q8
hidden input plus the full-width per-row `o_proj` output, applies
`hidden_multiplier=1979`, `o_proj_multiplier=1304`, and `shift=11`, and reaches
max q8 delta 2 with mean abs delta 0.5260416666666666 against the trace
`attn_residual` checkpoint.

Run the post-attention RMSNorm target:

```bash
make smollm2-block-mlp-norm-all
```

This emits `generated/smollm2_block_mlp_norm/mlp_norm_ir.json` and generated
RTL/testbench files. The target consumes the generated attention residual, uses
the real `model.layers.0.post_attention_layernorm.weight` vector through the
serialized RMSNorm engine, applies output requantizer `mul=29, shift=5`, and
reaches max q8 delta 2 with mean abs delta 1.1822916666666667 against the trace
`mlp_norm` checkpoint.

Run the first MLP projection pair target:

```bash
make smollm2-block-mlp-proj-all
```

This emits `generated/smollm2_block_mlp_proj/mlp_proj_slice_ir.json` and
generated RTL/testbench files. The target consumes generated `mlp_norm`, runs
64 `gate_proj` rows and 64 `up_proj` rows sequentially with separate
ROM-backed qlinear engines, applies per-row accumulator bias calibration through
the qlinear bias port, and exactly matches the covered trace q8 rows. The two
projection ROMs map to 32 ECP5 `DP16KD` block RAMs.

Run the full MLP projection pair target:

```bash
make smollm2-block-mlp-proj-full-all
```

This emits `generated/smollm2_block_mlp_proj_full/mlp_proj_slice_ir.json` and
full generated RTL/testbench files. It expands both `gate_proj` and `up_proj`
to 1536 rows, exactly matches both full trace q8 checkpoints after calibrated
per-row accumulator bias, preserves four `$mem_v2` memories, and maps the two
full projection ROMs to 768 ECP5 `DP16KD` block RAMs.

Run the generated SwiGLU activation target:

```bash
make smollm2-block-swiglu-all
```

This emits `generated/smollm2_block_swiglu/swiglu_ir.json` and generated
RTL/testbench files. The target consumes the full generated gate/up projection
vectors, applies a 256-entry signed gate-SiLU lookup table followed by integer
multiplication with `up_proj`, and reaches max q8 delta 1 with mean abs delta
0.49609375 against the full trace `swiglu` checkpoint. The current wrapper is
element-parallel and passes simulation/lint; generic synthesis should use a
serialized activation schedule before full mapping.

Run the generated down projection target:

```bash
make smollm2-block-down-proj-all
```

This emits `generated/smollm2_block_down_proj/down_proj_ir.json` and generated
RTL/testbench files. The target consumes generated SwiGLU, runs the full
1536-input x 576-output `down_proj` through a ROM-backed qlinear engine, applies
output requantizer `mul=1845, shift=19` plus per-row accumulator bias
calibration, exactly matches the full trace `down_proj` q8 checkpoint, and maps
the weight ROM to 384 ECP5 `DP16KD` block RAMs.

Run the final MLP residual target:

```bash
make smollm2-block-mlp-residual-all
```

This emits `generated/smollm2_block_mlp_residual/mlp_residual_ir.json` and
generated RTL/testbench files. The target consumes the generated attention
residual and generated `down_proj` outputs, applies
`hidden_multiplier=1755`, `o_proj_multiplier=15944`, and `shift=14`, and
reaches the final trace `hidden_out` checkpoint with max q8 delta 1, mean abs
delta 0.5243055555555556, and 576/576 rows within the final abs <= 4
tolerance. The generated wrapper passes simulation, lint, and generic Yosys
synthesis.

Run the block aggregate target:

```bash
make smollm2-block-aggregate-all
```

This emits `generated/smollm2_block_aggregate/block_aggregate_ir.json`,
`block_aggregate_artifact.json`, `smollm2_block_generated.sv`, and
`tb_smollm2_block_generated.sv`. The aggregate records the 15 planned block
nodes and the 9 generated stage artifacts from QKV through final residual. The
current RTL wrapper is a reference-vector contract for `hidden_in -> hidden_out`
at the M4 boundary; it passes validation, simulation, lint, and generic Yosys
synthesis with the final `hidden_out` max q8 delta 1.

Run the tiny partition-aware autoregressive target:

```bash
make tiny-autoregressive-all
```

This emits `generated/tiny_autoregressive/tiny_autoregressive_ir.json`,
`tiny_autoregressive_artifact.json`, `tiny_autoregressive_generated.sv`, and
`tb_tiny_autoregressive_generated.sv`. It is not a quality model; it is a small
end-to-end token-generation contract with vocab size 16, hidden size 8, two
logical chip partitions, local weights per partition, and a signed int8 dim-8
hidden-state packet from `chip0` to `chip1`. Seed token `3` currently generates
`[12, 9, 6, 6]` and passes validation, simulation, lint, and generic synthesis.

Run the serialized tiny autoregressive backend:

```bash
make tiny-autoregressive-serial-all
```

This checks `tiny_autoregressive_serial_generated.sv` and
`tb_tiny_autoregressive_serial_generated.sv`. The serial wrapper uses
`clk/reset/start` and `busy/done`, generates the same token sequence in 1186
cycles, and reduces generic synthesis from 198381 cells for the unrolled
wrapper to 19441 cells.

Run the serialized tiny autoregressive local-ROM backend:

```bash
make tiny-autoregressive-serial-rom-all
```

This checks `tiny_autoregressive_serial_rom_generated.sv`,
`tb_tiny_autoregressive_serial_rom_generated.sv`, and the generated memory
files `chip0_embedding.mem`, `chip0_block0_weight.mem`,
`chip1_block1_weight.mem`, and `chip1_lm_head_weight.mem`. It preserves the
same packetized two-chip schedule, generates `[12, 9, 6, 6]` in 1186 cycles,
validates 7 `$mem_v2` cells under Yosys `memory -nomap`, validates the ECP5
coarse memory boundary with 7 `$mem_v2` cells and 0 `DP16KD` cells, and
synthesizes to 6550 generic cells. The artifact and IR schedule also record the
serial-ROM bandwidth contract: 264 int8 reads per generated token, 1056 total
int8 reads for four steps, and 32 bytes of hidden-state packet traffic from
`chip0` to `chip1`.

Run the scaled tiny autoregressive memory probe:

```bash
make tiny-autoregressive-memory-scale-all
```

This emits `tiny_autoregressive_memory_scale_generated.sv` and four larger
local memory files using the same chip0/chip1 ownership split. The default probe
uses vocab size 512 and hidden size 128, stores 163840 int8 values, records
98432 int8 reads per generated token and 393728 total int8 reads over four
steps, passes validation/simulation/lint, and maps the synchronous local ROMs to
74 ECP5 `DP16KD` block RAMs. Its artifact and IR declare one bank per logical
memory, one read port per bank, two concurrent read ports per logical chip, four
probe reads per enabled cycle, and a minimum read-cycle floor of 24608 cycles
per token at those declared ports. It also emits a serialized arbitration
profile for one read issue port per logical chip: `chip1` bottlenecks at 81920
cycles per token, `chip0` has 65408 idle cycles per token, and the four-step
schedule takes 327680 arbitration cycles. The generated RTL exposes that
profile through `arb_start`/`arb_busy`/`arb_done`, `arbitration_cycles`,
per-chip issue counters, and per-chip idle counters; the testbench validates the
full 327680-cycle run. The RTL also exposes `tier_select` and projected cycle
outputs for memory-tier modeling: local BRAM `327680`, board memory `2621440`,
and inter-chip hidden-packet transport `8192` cycles.

Run the larger-model capacity planner:

```bash
make capacity-planner-all
```

This emits `generated/capacity_planner/capacity_plan.json` and
`capacity_plan.md`. The default planner assumes 16 GiB board-memory partitions,
1024 KiB FPGA BRAM partitions, and 12% metadata/scale overhead. It estimates
8B 4-bit at 4.17 GiB, 27B 4-bit at 14.08 GiB, and 27B 8-bit at 28.16 GiB. The
same scenarios would require 4273, 14420, and 28840 BRAM-only partitions, so
BRAM is treated as a hot tile/cache tier rather than full weight storage. The
planner also emits rough layer/block partition shapes: 27B-class scenarios use
four compute partitions of about 12 layers each, with 3.52 GiB per partition
for 4-bit weights, 7.04 GiB per partition for 8-bit weights, and 15360
hidden-packet bytes per token across three boundaries. With the default 16 GB/s
board-memory and 1 GB/s inter-partition-link assumptions, naive full local
weight streaming costs 280 ms/token for 8B 4-bit, 236.25 ms/token for 27B
4-bit, and 472.5 ms/token for 27B 8-bit; the 27B hidden-packet transfer is only
about 16 us/token. The planner also includes reuse/bandwidth sensitivity:
for 27B 4-bit, either 16x reuse or 16x board-memory bandwidth reaches about
14.76 ms/token, and combining both reaches about 0.92 ms/token. The report also
includes a BRAM tile residency table: the default 1024 KiB tile takes 66 us to
load at 16 GB/s, 27B 4-bit needs 3605 tile loads per compute partition and
amortizes to 14.76 ms/token at 16x tile reuse, and 27B 8-bit needs 7210 tile
loads and amortizes to 29.53 ms/token. The report also emits concrete tile
reuse schedules; the default `batch_4_sequence_4` schedule processes 16 token
slots per tile sweep and counts whole-tile load padding, giving 14.87 ms/token
for 27B 4-bit and 29.74 ms/token for 27B 8-bit.

The Hugging Face path is intended to start with a small slice of one real tensor:

```bash
python3 scripts/export_linear.py \
  --source hf \
  --model-dir models/SmolLM2-135M \
  --tensor model.layers.0.mlp.down_proj.weight \
  --row-limit 3 \
  --col-limit 4 \
  --out-dir generated/linear
```

The goal is not to compile the whole model yet. The goal is to prove this
sequence:

```text
real checkpoint tensor
    -> quantized artifact
    -> canonical linear IR
    -> generated RTL
    -> generated testbench
    -> passing simulation
```

Python dependencies for the real checkpoint path are listed in
`requirements-export.txt`.

Create the local exporter environment:

```bash
python3 -m venv .venv-export
. .venv-export/bin/activate
pip install -r requirements-export.txt
```

Download the minimal checkpoint files:

```bash
. .venv-export/bin/activate
python scripts/download_model.py
```
