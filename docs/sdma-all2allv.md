# SDMA all-to-allv (`SdmaAll2allvOp`)

`mori.ops.sdma_all2allv.SdmaAll2allvOp` is an all-to-all over the SDMA copy engines in
which each peer gets its own list of copies, linear or 2D, and the exchange is split
into a `send` and a `wait` on numbered channels. It moves the data with the copy
engines only, so the compute units stay free for work that does not need it, and both
calls are single kernels on the stream: a CUDA graph that captured them replays them.

Next to MPI: `alltoallv` sends one block per peer at a per-peer count and displacement.
Here a *route* gives each peer any number of copies, each linear (`Copy`) or a rectangle
with its own row pitches (`Copy2D`), which is closer to `alltoallw`. The op is
one-sided: the sender's route says where the bytes land in the receiver's buffer, and
the receiver only waits.

## Requirements

- MORI built with `BUILD_CCO_SDMA=ON` (the default) and FlyDSL
  (`pip install 'amd_mori[flydsl]'`);
- `MORI_ENABLE_SDMA=1` when the communicator is created;
- one node, 2 to 64 ranks, one GPU per rank.

## Usage

```python
import torch
from mori.cco import Communicator, UniqueId
from mori.ops.sdma_all2allv import Copy, Copy2D, SdmaAll2allvOp

comm = Communicator.init(world, rank, uid, per_rank_vmm=SdmaAll2allvOp.per_rank_vmm(capacity))
op = SdmaAll2allvOp(comm, capacity, channels=4)  # collective
op.self_test()                                     # optional, collective

# Once: rank p gets 1 MiB from src[p MiB] at my slot of its buffer.
route = op.route(
    [[] if p == rank else [Copy(p << 20, rank << 20, 1 << 20)] for p in range(world)],
    channel=0,
)

# Per exchange, on the current stream:
op.send(route, src)   # src: a device tensor (or address) of this rank
op.wait(0)            # every peer's latest send on channel 0 has landed in op.buffer
...                   # read op.buffer
op.quiet()            # the engines have read every source this rank sent
```

`route(per_peer, channel)` validates the copies on the host and uploads them once; make
routes up front and reuse them. Source offsets are relative to the `src` given to
`send`, destination offsets to `op.buffer`, the op's symmetric buffer of `capacity`
bytes. A `Copy2D(src_off, src_pitch, dst_off, dst_pitch, width, height)` copies `height`
rows of `width` bytes in one SDMA packet, for example a block of rows into its columns
of a wider row-major tensor.

## Contract

- Construction is collective, and so is `self_test`.
- Every rank calls `send` with the same sequence of channels (routes may differ per
  rank). Each route sends at least one copy to every other rank and none to itself, so
  each send signals every peer exactly once: the op counts one signal per send per
  (sender, SDMA queue), and a wait on a channel waits for the count this rank reached
  with its own latest send on that channel.
- One SDMA queue per peer runs in order, so a channel's signal lands after every copy
  sent to that peer before it.
- `send` and `wait` of a channel run on one stream, or on streams ordered after each
  other.
- A source must not change until the copies that read it are done: `quiet`, or an
  ordering the caller's protocol proves. Who writes which part of the buffer when, and
  when it is read, is the caller's protocol: the op does not reuse or reset anything.
- SDMA queues are process-global: nothing else in the process may use SDMA queue
  `queue` (default 2) between these GPUs. EP v1 and ccl use queues from 0 up.

## Faults

A wait polls a peer's signal at most `spin_limit` times (by default about 4 minutes on
MI355X). One that gives up records a fault and lets the stream go on: that channel's
data is incomplete. The fault is sticky and local: sends then post nothing and waits
return at once on this rank, and its peers fault in turn when their waits for it give
up. `op.faulted` reads it from host memory without a device sync, so a watchdog thread
can poll it; stop using the op on every rank once it is set.

## Performance

8x MI355X, one exchange of the Ulysses attention of a video model (bf16, head dim 128,
4 heads, 4032 rows per rank), the median of 20 runs, the slowest rank:

| Exchange | `SdmaAll2allvOp` | RCCL `all_to_all_single` |
| --- | --- | --- |
| Input: two sends (Q and K, then V), three 4 MiB copies per peer, two waits | 0.246 ms | 0.281 ms |
| Output: one `Copy2D` per peer of 4032 rows x 1 KiB into a 7 KiB-pitch result | 0.110 ms | 0.126 ms (contiguous) |

Each call is one kernel launch, about 7 µs of host time; a CUDA graph replay runs the
same exchanges in the same time without it.

## Tests

`tests/python/cco/test_sdma_all2allv_op.py` (2, 4 and 8 ranks): uneven linear and 2D
routes, channels in flight, ordering across channels, CUDA graph capture and replay,
host-side validation, a second op on one communicator, and a missing peer.
