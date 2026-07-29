# Partitioning And Multi-Chip Placement

The compiler should treat one chip as a special case of the same partitioning
system used for many chips.

Every operation IR should carry:

- `device_topology`: logical devices and inter-device links available to the
  backend.
- `placement`: where this operation lives and how it is partitioned.

Current generated IR uses a single logical device:

```json
{
  "device_topology": {
    "version": 1,
    "devices": [
      {
        "id": "chip0",
        "kind": "logical_single_device",
        "role": "compute_and_weight_owner"
      }
    ],
    "links": []
  },
  "placement": {
    "device": "chip0",
    "partition_kind": "full_op",
    "shard": {
      "kind": "none",
      "index": 0,
      "count": 1
    },
    "input_stream": "local_input_vec",
    "output_stream": "local_output_vec",
    "activation_format": "signed_int"
  }
}
```

Future partition modes:

- `full_op`: the whole operation is on one device. This is the current mode.
- `layer_block`: whole layers or layer ranges are assigned to devices.
- `tensor_shard`: a large operation is split across devices and needs
  gather/reduce behavior.

The first multi-chip implementation should use layer-block partitioning. Tensor
sharding should wait until hidden-state packet formats, reduction/gather
protocols, and interconnect bandwidth are better understood.

The current generated linear and RMSNorm IRs already include the single-device
version of these fields. The user asked to be notified before real block-level
partitioning becomes concrete. The checkpoint is recorded in `docs/roadmap.md`
as M3.5, before full transformer-block IR.
