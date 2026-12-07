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
"""Ranks for ``test_sdma_all2allv_op.py``: rank 0 prints one ``RESULT_JSON`` line per
case. ``fault`` runs last: it leaves the op unusable."""

import json
import os
import random
import time

import torch
import torch.distributed as dist
from mori.cco import Communicator, UniqueId
from mori.ops.sdma_all2allv import Copy, Copy2D, SdmaAll2allvOp

CAPACITY = 16 << 20
SRC_BYTES = 4 << 20


def _src(rank, salt):
    """Sender ``rank``'s source bytes for case ``salt``, the same on every rank."""
    g = torch.Generator().manual_seed(rank * 1000 + salt)
    return torch.randint(0, 256, (SRC_BYTES,), generator=g, dtype=torch.uint8)


def _copies(sender, receiver, world, salt):
    """The copies ``sender`` sends ``receiver`` in case ``salt``: 1-4 linear or 2D, odd
    sizes and offsets, packed into the receiver's slot for ``sender``."""
    rng = random.Random(f"{sender}-{receiver}-{salt}")
    slot = CAPACITY // world
    at, out = sender * slot, []
    for _ in range(rng.randint(1, 4)):
        if rng.random() < 0.5:
            n = rng.randint(1, 200_000)
            out.append(Copy(rng.randint(0, SRC_BYTES - n), at, n))
            at += n + rng.randint(0, 64)
        else:
            w, h = rng.randint(1, 3000), rng.randint(1, 64)
            sp, dp = w + rng.randint(0, 500), w + rng.randint(0, 500)
            out.append(
                Copy2D(rng.randint(0, SRC_BYTES - (h - 1) * sp - w), sp, at, dp, w, h)
            )
            at += (h - 1) * dp + w + rng.randint(0, 64)
    assert at <= (sender + 1) * slot
    return out


def _route(op, salt):
    n = op.world_size
    return [[] if p == op.rank else _copies(op.rank, p, n, salt) for p in range(n)]


def _expected(op, salt, base=None, layout=None):
    """The receive buffer once every peer's route ``layout`` (default ``salt``), with
    case ``salt``'s source bytes, has landed on ``base`` (default zeros)."""
    want = (
        base.clone() if base is not None else torch.zeros(CAPACITY, dtype=torch.uint8)
    )
    for s in range(op.world_size):
        if s == op.rank:
            continue
        src = _src(s, salt)
        for c in _copies(s, op.rank, op.world_size, salt if layout is None else layout):
            if isinstance(c, Copy):
                want[c.dst_off : c.dst_off + c.nbytes] = src[
                    c.src_off : c.src_off + c.nbytes
                ]
            else:
                for y in range(c.height):
                    d, s0 = c.dst_off + y * c.dst_pitch, c.src_off + y * c.src_pitch
                    want[d : d + c.width] = src[s0 : s0 + c.width]
    return want


def _fresh(op):
    op.buffer.zero_()
    torch.cuda.synchronize()
    dist.barrier()


def case_random(op):
    """Uneven random routes of linear and 2D copies, three rounds on one channel."""
    ok = True
    for salt in range(3):
        _fresh(op)
        src = _src(op.rank, salt).cuda()
        op.send(op.route(_route(op, salt), 0), src)
        op.wait(0)
        op.quiet()
        ok &= torch.equal(op.buffer.cpu(), _expected(op, salt))
    return {"ok": ok, "faulted": op.faulted}


def case_channels(op):
    """Two channels in flight, waited in reverse order: A on channel 1, then B on
    channel 2 into overlapping places; B lands after A, so B wins where they overlap."""
    _fresh(op)
    a, b = _src(op.rank, 10).cuda(), _src(op.rank, 11).cuda()
    op.send(op.route(_route(op, 10), 1), a)
    op.send(op.route(_route(op, 11), 2), b)
    op.wait(2)
    op.wait(1)
    op.quiet()
    ok = torch.equal(op.buffer.cpu(), _expected(op, 11, base=_expected(op, 10)))
    return {"ok": ok, "faulted": op.faulted}


def case_ordering(op):
    """Waiting on a later channel covers every earlier send from that peer: a big send
    on channel 3, a small one on channel 4, wait only on 4."""
    n, me = op.world_size, op.rank
    _fresh(op)
    slot = CAPACITY // n
    big = torch.full((slot // 2,), me + 1, dtype=torch.uint8, device="cuda")
    small = torch.full((16,), me + 101, dtype=torch.uint8, device="cuda")
    r_big = op.route(
        [[] if p == me else [Copy(0, me * slot, slot // 2)] for p in range(n)], 3
    )
    r_small = op.route(
        [[] if p == me else [Copy(0, me * slot + slot // 2, 16)] for p in range(n)], 4
    )
    op.send(r_big, big)
    op.send(r_small, small)
    op.wait(4)
    view = op.buffer.view(n, slot)
    ok = True
    for s in range(n):
        if s != me:
            ok &= bool((view[s, : slot // 2] == s + 1).all())
            ok &= bool((view[s, slot // 2 : slot // 2 + 16] == s + 101).all())
    op.quiet()
    return {"ok": ok, "faulted": op.faulted}


def case_graph(op):
    """send / wait captured once, replayed on new source bytes."""
    src = torch.zeros(SRC_BYTES, dtype=torch.uint8, device="cuda")
    route = op.route(_route(op, 20), 5)
    out = torch.empty_like(op.buffer)
    _fresh(op)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.send(route, src)
        op.wait(5)
        op.quiet()
        out.copy_(op.buffer)
    ok = True
    for salt in (20, 21):
        src.copy_(_src(op.rank, salt).cuda())
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        ok &= torch.equal(out.cpu(), _expected(op, salt, layout=20))
    return {"ok": ok, "faulted": op.faulted}


def case_validation(op):
    """Bad routes raise on the host, before anything is posted."""
    n, me = op.world_size, op.rank

    def each(c):
        return [[] if p == me else [c] for p in range(n)]

    bad = {
        "to_self": [[Copy(0, 0, 16)] for _ in range(n)],
        "empty_peer": [[] for _ in range(n)],
        "short": each(Copy(0, 0, 16))[:-1],
        "past_capacity": each(Copy(0, CAPACITY - 8, 16)),
        "pitch_below_width": each(Copy2D(0, 8, 0, 64, 16, 2)),
    }
    raised = {}
    for name, route in bad.items():
        try:
            op.route(route, 0)
            raised[name] = False
        except ValueError:
            raised[name] = True
    try:
        op.route(each(Copy(0, 0, 16)), op.channels)
        raised["channel"] = False
    except ValueError:
        raised["channel"] = True
    try:
        op.send(
            op.route(_route(op, 0), 0),
            torch.zeros(16, dtype=torch.uint8, device="cuda"),
        )
        raised["small_src"] = False
    except ValueError:
        raised["small_src"] = True
    return {"raised": raised}


def case_fault(op):
    """The last rank never sends: the others give up after a bounded wait, the fault
    sticks, and their devices keep working."""
    n, me = op.world_size, op.rank
    missing = me == n - 1
    res = {"missing": missing}
    route = op.route([[] if p == me else [Copy(0, me * 16, 16)] for p in range(n)], 6)
    src = torch.ones(16, dtype=torch.uint8, device="cuda")
    if not missing:
        t0 = time.monotonic()
        op.send(route, src)
        op.wait(6, spin_limit=1 << 20)
        # Seen without a device sync, as a watchdog thread polls it: the device is
        # still busy behind the wait.
        busy = torch.cuda.Event()
        torch.cuda._sleep(1 << 32)  # about 2 s
        busy.record()
        while not op.faulted and time.monotonic() - t0 < 30:
            time.sleep(0.01)
        res["seen_while_busy"] = op.faulted and not busy.query()
        torch.cuda.synchronize()
        res["faulted"] = op.faulted
        res["give_up_s"] = time.monotonic() - t0
        t0 = time.monotonic()
        op.send(route, src)
        op.wait(6)
        torch.cuda.synchronize()
        res["sticky_s"] = time.monotonic() - t0
        x = torch.randn(1 << 20, device="cuda")
        res["device_ok"] = bool(torch.equal(x.cpu().cuda(), x))
    dist.barrier()
    return res


def print_case(name, result):
    per_rank = [None] * dist.get_world_size()
    dist.all_gather_object(per_rank, result)
    if dist.get_rank() == 0:
        print(
            "RESULT_JSON " + json.dumps({"case": name, "ranks": per_rank}), flush=True
        )


def main():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    comm = Communicator.init(
        world,
        rank,
        UniqueId.from_bytes(uid[0]),
        per_rank_vmm=2 * SdmaAll2allvOp.per_rank_vmm(CAPACITY),
    )

    def agree(ok):
        flag = torch.tensor([int(ok)])
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item())

    op = SdmaAll2allvOp(comm, CAPACITY, agree=agree)
    op.self_test()
    for name, case in [
        ("random", case_random),
        ("channels", case_channels),
        ("ordering", case_ordering),
        ("graph", case_graph),
        ("validation", case_validation),
    ]:
        print_case(name, case(op))
    op.close()
    # A second op on the same comm: a new window, counters from zero.
    op = SdmaAll2allvOp(comm, CAPACITY, agree=agree)
    op.self_test()
    print_case("recreate", {"ok": True})
    print_case("fault", case_fault(op))
    op.close()
    dist.barrier()
    comm.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
