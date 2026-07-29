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
- `partitioning`: block-level placement plan.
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
block = block0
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
- `transport`: local or packetized edge movement.

Adapters are explicit nodes rather than hidden conversions. This matters because
future graph edges may become requantizers, packetizers, or chip-to-chip links.

## Partitioning

The current graph includes a block partition plan:

```text
partitioning.strategy = single_device_full_graph
partitioning.blocks = [block0]
block0.device = chip0
block0.node_ids = [rms0, bridge0, linear0]
partitioning.inter_block_edges = []
```

This is the one-chip degenerate case of the future multi-chip representation.
Edges also carry transport metadata:

```text
transport.kind = local
transport.source_device = chip0
transport.dest_device = chip0
transport.packet_format = null
```

When an edge crosses chips, `transport.kind` becomes `hidden_state_packet`, and
`packet_format` defines the quantized packet layout used on the board link.
The first generated partition example uses:

```text
edge = e_bridge0_linear0
transport.kind = hidden_state_packet
transport.source_device = chip0
transport.dest_device = chip1
packet_format = signed int8, dim 4
```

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

Before generating a full transformer block, this graph IR needs a
transformer-block graph plan. That is the remaining pre-M4 work:

- list the nodes and edges needed for one SmolLM2 block
- identify legal hidden-state packet boundaries
- define whether future adapters live inside producer chips, consumer chips, or
  link endpoints
- preserve the one-chip graph as the degenerate case
