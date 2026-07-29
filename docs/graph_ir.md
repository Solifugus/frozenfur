# Graph IR

The first canonical graph IR skeleton is emitted as `graph_ir.json` by
`scripts/export_composed.py`.

It represents generated hardware as a typed graph:

```text
graph inputs
    -> op/adapter nodes
    -> typed edges
    -> graph outputs
```

The current generated graph is intentionally tiny:

```text
graph.hidden_in
    -> rms0: rmsnorm
    -> bridge0: signed saturating int16-to-int8 adapter
    -> linear0: qlinear
    -> graph.linear_out
```

## Required Fields

- `ir_version`: graph IR version. Current value is `1`.
- `op`: must be `graph`.
- `graph.inputs`: externally supplied graph input tensors.
- `graph.outputs`: externally observed graph output tensors.
- `nodes`: operation and adapter nodes.
- `edges`: typed connections between graph endpoints and node ports.
- `device_topology`: available logical devices and links.
- `placement`: graph-level default placement strategy.
- `backend`: generated wrapper/testbench files.
- `verification`: reference artifact and named checkpoints.

## Nodes

Each node has:

- `id`: stable graph-local identifier.
- `op`: operation kind, such as `rmsnorm`, `linear`, or `adapter`.
- `shape`: node-local dimensions.
- `numeric`: input/output/weight/accumulator formats as applicable.
- `schedule`: hardware schedule choice.
- `backend`: reusable RTL engine, generated wrapper, or inline adapter.
- `placement`: device and partition metadata.

The first graph uses one-chip placement for every node:

```text
device = chip0
partition_kind = full_op
shard.kind = none
shard.count = 1
```

## Edges

Each edge has:

- `id`: stable graph-local identifier.
- `from`: graph or node output endpoint.
- `to`: graph or node input endpoint.
- `shape`: tensor dimensions carried by the edge.
- `numeric`: edge numeric format.
- `stream`: local stream name used by the backend.

Adapters are explicit nodes rather than hidden conversions. This matters because
future graph edges may become requantizers, packetizers, or chip-to-chip links.

## Validation

Run:

```bash
make smollm2-composed-all
```

This regenerates the current graph and runs:

```bash
python3 scripts/validate_graph_ir.py generated/smollm2_composed
```

## Partitioning Checkpoint

Before generating a full transformer block, this graph IR needs block-aware
placement fields. That is the M3.5 checkpoint:

- decide how layer blocks are assigned to chips
- define hidden-state packet edges between chips
- define whether adapters live inside producer chips, consumer chips, or link
  endpoints
- preserve the one-chip graph as the degenerate case
