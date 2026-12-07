# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""``SdmaAll2allvOp``: an all-to-all over cco SDMA where each peer gets its own list of
linear and 2D copies, split into ``send`` and ``wait`` on numbered channels.

What it is, next to MPI: ``alltoallv`` sends one block per peer at a per-peer count and
displacement. Here a *route* gives each peer any number of copies, each linear
(:class:`Copy`) or a rectangle with its own row pitches (:class:`Copy2D`), closer to
``alltoallw``. It is one-sided: the sender's route says where the bytes land in the
receiver's buffer, and the receiver only waits. The source is any device memory of this
rank (a framework's tensor); the destination is the op's symmetric buffer. ``send`` posts
a route on a channel; ``wait`` returns (on the stream) once every peer's latest send on
that channel has landed, together with everything that peer sent before it.

Contract: construction is collective. Every rank calls ``send`` with the same sequence of
channels (routes may differ per rank); each route sends at least one copy to every other
rank and none to itself, so that every send signals every peer exactly once. One send
queue per peer runs in order, so a channel's signal lands after every copy sent to that
peer before it. A source must not change until the copies that read it are done:
:meth:`quiet` (or an ordering the caller's protocol proves). Who writes which part of the
buffer when, and when it is read, is the caller's protocol: the op does not reuse or
reset anything. ``send`` and ``wait`` of a channel run on one stream (or streams ordered
after each other). One host (SDMA reaches only same-host GPUs), at most ``MAX_PEERS``
ranks. SDMA queues are process-global (anvil shares them across every comm and shmem):
nothing else in the process may use SDMA queue ``queue`` between these GPUs; EP v1 and
ccl use queues from 0 up, so ``queue >= 2`` keeps clear of EP v1 with two QPs per PE.
Counters advance on the device, so ``send`` / ``wait`` can be captured in a graph.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple, Union

import torch

from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
from mori.tensor_utils import from_gpu_ptr

#: Polls of a peer's signal before a wait gives up, about 120 ns each on MI355X:
#: the Int32 maximum is about 4 minutes, the self-test's about 1 second.
WAIT_SPIN_LIMIT = (1 << 31) - 1
SELF_TEST_SPIN_LIMIT = 1 << 23
#: Control area at the head of the window, private to this rank. SENT: u32, signalled
#: sends so far. FAULT: u32, sticky. EXPECT: u32 per channel, SENT after the channel's
#: latest send.
SENT_OFF, FAULT_OFF, EXPECT_OFF, CTRL_BYTES = 0, 4, 64, 1024
MAX_CHANNELS = (CTRL_BYTES - EXPECT_OFF) // 4
MAX_PEERS = 64
#: anvil's kMaxSdmaChannelsPerPair: SDMA queues a comm can have per GPU pair.
MAX_SDMA_QUEUES = 8
#: One route record: kind (0 linear, 1 2D), src_off, dst_off, bytes or width, height,
#: src_pitch, dst_pitch, as int64. A peer's block is [count, records...].
RECORD_WORDS = 7
_I32_MAX = (1 << 31) - 1


class Copy(NamedTuple):
    """``nbytes`` from ``src + src_off`` to the peer's buffer at ``dst_off``."""

    src_off: int
    dst_off: int
    nbytes: int


class Copy2D(NamedTuple):
    """``height`` rows of ``width`` bytes, from ``src + src_off`` with row pitch
    ``src_pitch`` to the peer's buffer at ``dst_off`` with row pitch ``dst_pitch``."""

    src_off: int
    src_pitch: int
    dst_off: int
    dst_pitch: int
    width: int
    height: int


@dataclass(frozen=True)
class Route:
    """An uploaded route (:meth:`SdmaAll2allvOp.route`); valid for the op that made it."""

    table: torch.Tensor
    stride: int
    channel: int
    src_bytes: int
    op_id: int


def _extent(off: int, pitch: int, width: int, height: int) -> int:
    return off + (height - 1) * pitch + width


class SdmaAll2allvOp:
    """Owns one window ``[ctrl | capacity]`` on ``comm``; the dev-comm is left to it.

    ``agree``, when given, is a collective vote (e.g. a MIN all-reduce over a CPU group)
    called after each setup step with whether it succeeded here; it returns whether it
    succeeded on every rank, so a failure that returns on one rank makes every rank
    raise at the same step. A failure inside a collective step still hangs the peers.

    A wait that gives up records the fault and lets the stream go on; the received data
    of that channel is then incomplete. The fault is sticky and local: once set, sends
    post nothing and waits return at once on this rank, and its peers fault in turn when
    their waits for it give up. :attr:`faulted` reads it without a device sync (a
    watchdog thread can poll it); stop using the op on every rank once it is set.
    """

    def __init__(
        self,
        comm,
        capacity: int,
        *,
        channels: int = 16,
        queue: int = 2,
        agree: Callable[[bool], bool] | None = None,
    ):
        self.comm = comm
        self.rank, self.world_size = comm.rank, comm.nranks
        # Checked before any collective: with the same arguments on every rank (the
        # contract), every rank raises here and none waits on a peer.
        if not 2 <= self.world_size <= MAX_PEERS:
            raise ValueError(f"world_size={self.world_size} not in [2, {MAX_PEERS}]")
        if not 0 <= queue < MAX_SDMA_QUEUES:
            raise ValueError(f"queue={queue} not in [0, {MAX_SDMA_QUEUES})")
        if not 1 <= channels <= MAX_CHANNELS:
            raise ValueError(f"channels={channels} not in [1, {MAX_CHANNELS}]")
        if capacity <= 0:
            raise ValueError(f"capacity={capacity} must be positive")
        self.queue, self.channels, self.capacity = queue, channels, capacity
        self.mem = self.win = self.dev_comm = None
        self._closed = False
        self._agree = agree
        try:
            # One collective a step, so a rank failing after it returns meets the vote.
            for step in (
                self._alloc,
                self._register_window,
                self._create_dev_comm,
                self._load_kernels,
            ):
                self._step(step)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def per_rank_vmm(capacity: int) -> int:
        """A ``per_rank_vmm`` for ``Communicator.init`` that fits this op's window."""
        need = 2 * (CTRL_BYTES + capacity) + (64 << 20)  # as SdmaAllGatherOp's
        return -(-need // (2 << 20)) * (2 << 20)

    def _step(self, fn) -> None:
        err = None
        try:
            fn()
        except Exception as e:
            if self._agree is None:
                raise
            err = e
        if self._agree is not None and not self._agree(err is None):
            raise err or RuntimeError("SdmaAll2allvOp setup failed on another rank")

    def _alloc(self) -> None:
        self.mem = self.comm.alloc_mem(CTRL_BYTES + self.capacity)
        from_gpu_ptr(self.mem.ptr, (CTRL_BYTES,), torch.uint8).zero_()
        self.buffer = from_gpu_ptr(
            self.mem.ptr + CTRL_BYTES, (self.capacity,), torch.uint8
        )
        # The wait kernel sets this host word too when it gives up: `faulted` polls it.
        self._fault_host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        torch.cuda.synchronize()

    def _register_window(self) -> None:
        self.win = self.comm.register_window(self.mem.ptr, self.mem.size)

    def _create_dev_comm(self) -> None:
        reqs = CCODevCommRequirements()
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        reqs.gda_signal_count = 0
        reqs.gda_counter_count = 0
        reqs.sdma_queue_count = self.queue + 1
        self.dev_comm = self.comm.create_dev_comm(reqs)

    def _load_kernels(self) -> None:
        import flydsl.compiler as flyc
        import flydsl.expr as fx

        from .kernels import build_kernels

        # The comm's first dev-comm that asks for SDMA queues fixes their count.
        if self.dev_comm.sdma_num_queue <= self.queue:
            raise RuntimeError(
                f"SdmaAll2allvOp needs SDMA queue {self.queue}, the comm has "
                f"{self.dev_comm.sdma_num_queue}: build mori with BUILD_CCO_SDMA=ON, set "
                "MORI_ENABLE_SDMA=1, and create this op before other dev-comms on the comm "
                "that ask for SDMA queues"
            )
        if self.dev_comm.lsa_size != self.world_size:
            raise RuntimeError(
                f"SdmaAll2allvOp needs one host; lsa_size={self.dev_comm.lsa_size}, "
                f"world_size={self.world_size}"
            )
        send, wait, quiet = build_kernels(self.rank, self.world_size, self.queue)
        stream = fx.Stream(torch.cuda.current_stream())
        a = (self.dev_comm.ptr, self.win.handle)
        # flyc.compile specializations skip the @jit dispatch (a few µs host per call).
        self._send = flyc.compile(send, *a, 0, 0, 0, 0, 0, stream)
        self._wait = flyc.compile(wait, *a, 0, 0, 0, 0, stream)
        self._quiet = flyc.compile(quiet, *a, 0, stream)
        # live=0: launches that touch no peer, so a load failure surfaces here.
        self._send(*a, 0, 0, 0, 0, 0, stream)
        self._wait(*a, self._fault_host.data_ptr(), 0, 0, 0, stream)
        self._quiet(*a, 0, stream)
        torch.cuda.synchronize()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("SdmaAll2allvOp is closed")

    def route(
        self, per_peer: Sequence[Sequence[Union[Copy, Copy2D]]], channel: int
    ) -> Route:
        """Validates ``per_peer[p]``, the copies to rank ``p``, and uploads them for
        :meth:`send` on ``channel``. Host-side and synchronous: make routes once, reuse
        them. Source offsets are relative to the ``src`` given to :meth:`send`,
        destination offsets to :attr:`buffer`."""
        self._check_open()
        if not 0 <= channel < self.channels:
            raise ValueError(f"channel={channel} not in [0, {self.channels})")
        if len(per_peer) != self.world_size:
            raise ValueError(
                f"per_peer has {len(per_peer)} entries, world_size={self.world_size}"
            )
        src_bytes, most = 0, 0
        for p, copies in enumerate(per_peer):
            if (p == self.rank) != (len(copies) == 0):
                raise ValueError(
                    f"rank {p}: a route sends at least one copy to every other rank and "
                    "none to itself (got "
                    f"{len(copies)})"
                )
            most = max(most, len(copies))
            for c in copies:
                src_bytes = max(src_bytes, self._check_copy(p, c))
        stride = 1 + most * RECORD_WORDS
        rows = torch.zeros(self.world_size, stride, dtype=torch.int64)
        for p, copies in enumerate(per_peer):
            rows[p, 0] = len(copies)
            for i, c in enumerate(copies):
                if isinstance(c, Copy2D):
                    rec = (
                        1,
                        c.src_off,
                        c.dst_off,
                        c.width,
                        c.height,
                        c.src_pitch,
                        c.dst_pitch,
                    )
                else:
                    rec = (0, c.src_off, c.dst_off, c.nbytes, 0, 0, 0)
                rows[p, 1 + i * RECORD_WORDS : 1 + (i + 1) * RECORD_WORDS] = (
                    torch.tensor(rec)
                )
        table = rows.to(f"cuda:{torch.cuda.current_device()}")
        return Route(table, stride * 8, channel, src_bytes, id(self))

    def _check_copy(self, p: int, c) -> int:
        """Raises unless copy ``c`` to rank ``p`` fits; returns its source extent."""
        if isinstance(c, Copy2D):
            dims = (c.src_pitch, c.dst_pitch, c.width, c.height)
            if (
                min(c.src_off, c.dst_off) < 0
                or min(c.width, c.height) <= 0
                or max(dims) > _I32_MAX
                or c.src_pitch < c.width
                or c.dst_pitch < c.width
            ):
                raise ValueError(f"rank {p}: bad {c}")
            src_end = _extent(c.src_off, c.src_pitch, c.width, c.height)
            dst_end = _extent(c.dst_off, c.dst_pitch, c.width, c.height)
        elif isinstance(c, Copy):
            if min(c.src_off, c.dst_off) < 0 or c.nbytes <= 0:
                raise ValueError(f"rank {p}: bad {c}")
            src_end, dst_end = c.src_off + c.nbytes, c.dst_off + c.nbytes
        else:
            raise TypeError(f"rank {p}: {c!r} is not a Copy or Copy2D")
        if dst_end > self.capacity:
            raise ValueError(
                f"rank {p}: {c} ends at {dst_end} > capacity {self.capacity}"
            )
        return src_end

    def send(self, route: Route, src: Union[torch.Tensor, int], stream=None) -> None:
        """Posts ``route``'s copies from ``src`` (a tensor on this device, or a device
        address) and its channel's signal to every peer; one kernel. Asynchronous: the
        copies run on the copy engines after the kernel returns."""
        import flydsl.expr as fx

        self._check_open()
        if route.op_id != id(self):
            raise ValueError("route was made by another SdmaAll2allvOp")
        if isinstance(src, torch.Tensor):
            if src.device.type != "cuda":
                raise ValueError("src must be a device tensor")
            have = (
                src.untyped_storage().nbytes()
                - src.storage_offset() * src.element_size()
            )
            if have < route.src_bytes:
                raise ValueError(
                    f"src has {have} bytes, the route reads {route.src_bytes}"
                )
            src = src.data_ptr()
        stream = fx.Stream(stream or torch.cuda.current_stream())
        self._send(
            self.dev_comm.ptr,
            self.win.handle,
            route.table.data_ptr(),
            route.stride,
            src,
            route.channel,
            1,
            stream,
        )

    def wait(
        self, channel: int, spin_limit: int = WAIT_SPIN_LIMIT, stream=None
    ) -> None:
        """Holds the stream until every peer's latest send on ``channel`` has landed, or
        gives up after ``spin_limit`` polls of a peer and sets :attr:`faulted`."""
        import flydsl.expr as fx

        self._check_open()
        if not 0 <= channel < self.channels:
            raise ValueError(f"channel={channel} not in [0, {self.channels})")
        if not 0 <= spin_limit <= WAIT_SPIN_LIMIT:
            raise ValueError(f"spin_limit={spin_limit} not in [0, {WAIT_SPIN_LIMIT}]")
        stream = fx.Stream(stream or torch.cuda.current_stream())
        self._wait(
            self.dev_comm.ptr,
            self.win.handle,
            self._fault_host.data_ptr(),
            channel,
            1,
            spin_limit,
            stream,
        )

    def quiet(self, stream=None) -> None:
        """Holds the stream until the copy engines have finished every copy this rank
        posted so far, so their sources may change."""
        import flydsl.expr as fx

        self._check_open()
        stream = fx.Stream(stream or torch.cuda.current_stream())
        self._quiet(self.dev_comm.ptr, self.win.handle, 1, stream)

    @property
    def faulted(self) -> bool:
        """Whether a wait has given up on a peer; sticky. Reads a host word without a
        device sync: it is set once the wait that gave up has run, so after a sync it
        covers every wait enqueued before it."""
        self._check_open()
        return bool(self._fault_host[0])

    def self_test(self, spin_limit: int = SELF_TEST_SPIN_LIMIT) -> None:
        """Collective: every rank sends its id to every peer's slot through a linear and
        a 2D copy on channel 0, with a bounded wait; raises unless every copy arrived.
        """
        n, me = self.world_size, self.rank
        if self.capacity < 2 * n * 16:
            raise ValueError(f"self_test needs capacity >= {2 * n * 16}")
        src = torch.full((4,), me + 1, dtype=torch.int32, device="cuda")
        route = self.route(
            [
                (
                    []
                    if p == me
                    else [Copy(0, me * 16, 16), Copy2D(0, 8, n * 16 + me * 16, 8, 8, 2)]
                )
                for p in range(n)
            ],
            0,
        )
        view = self.buffer[: 2 * n * 16].view(torch.int32).view(2, n, 4)
        view.zero_()
        torch.cuda.synchronize()
        self.comm.barrier()
        self.send(route, src)
        self.wait(0, spin_limit=spin_limit)
        self.quiet()
        want = torch.arange(1, n + 1, dtype=torch.int32, device="cuda")
        want[me] = 0
        torch.cuda.synchronize()
        faulted = self.faulted
        self.comm.barrier()
        if faulted or not bool((view == want[None, :, None]).all()):
            raise RuntimeError(
                f"SdmaAll2allvOp self-test failed (faulted={faulted}): "
                f"{view[:, :, 0].tolist()}"
            )

    def close(self) -> None:
        """Waits for this rank's copies (unless faulted) and frees the window. Idempotent."""
        if self._closed:
            return
        self._closed = True
        if (
            self.win is not None
            and self.dev_comm is not None
            and hasattr(self, "_quiet")
        ):
            with contextlib.suppress(Exception):  # best effort; still free below
                if not bool(self._fault_host[0]):
                    import flydsl.expr as fx

                    stream = fx.Stream(torch.cuda.current_stream())
                    self._quiet(self.dev_comm.ptr, self.win.handle, 1, stream)
        if self.mem is not None:
            torch.cuda.synchronize()  # queued copies still address the window
        # The dev-comm is left to the communicator, as in the other ops: its destroy is
        # local and frees the signal buffer a late peer may still signal into.
        for handle in (self.win, self.mem):
            if handle is not None:
                handle.close()
        self.win = self.mem = self.buffer = None

    def __enter__(self) -> SdmaAll2allvOp:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
