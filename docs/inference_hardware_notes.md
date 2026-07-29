# Frozen Quantized Inference Hardware Notes

The target is not a GPU. The target is a frozen inference circuit: model structure,
weights, quantization format, and memory layout are fixed before synthesis.

This first simulation models one small building block:

```text
signed int8 input vector
    -> signed int8 frozen weight matrix
    -> int32 accumulation
    -> fixed right shift
    -> signed int16 output vector
```

The current RTL intentionally uses one multiply-accumulate datapath reused across
all rows and columns. That is slow but small, which matches the first useful
question for this project: what is the minimal datapath needed to execute a
frozen quantized layer correctly?

Later steps should add:

- generated weight ROMs instead of hand-written constants
- activation and normalization approximations
- token embedding lookup
- attention/key-value memory strategy
- host-visible command/status interface
- resource estimates for iCE40, ECP5, and ASIC-style synthesis

Current RMSNorm note:

- `rtl/rmsnorm_static.sv` uses a power-of-two denominator shift rather than an
  exact reciprocal square root.
- This is intentionally approximate. It is a synthesizable baseline for studying
  normalization hardware cost before adding a better reciprocal approximation.
- `rtl/rmsnorm_serial_static.sv` uses the same approximation but serializes the
  reduction/output work across cycles. It is the preferred FPGA baseline for now
  because it synthesized to fewer generic cells than the wider static version.
- Generated RMSNorm now records this choice in IR. `--schedule serial` uses
  `rtl/rmsnorm_serial_engine.sv` with `start`/`busy`/`done`; `--schedule
  parallel_static` keeps the wider `rtl/rmsnorm_engine.sv` path available for
  comparison.
