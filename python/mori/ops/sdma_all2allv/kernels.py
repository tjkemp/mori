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
"""Send / wait / quiet kernels of :class:`SdmaAll2allvOp`. One block of ``world`` threads
rounded up to whole waves; thread ``p`` serves peer ``p`` on SDMA queue ``(p, queue)``.
"""

# No `from __future__ import annotations`: FlyDSL resolves the kernel parameter
# annotations at trace time, and string annotations pass 64-bit pointers truncated.
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf
from flydsl.expr import gpu as fgpu
from flydsl.expr.typing import Int32, Int64

import mori.cco.device.flydsl as cco
from mori.cco.device.flydsl.signals import (
    i32_type,
    local_load_u32,
    local_store_u32,
    signal_ptr,
)
from mori.jit.config import detect_wave_size

from .op import CTRL_BYTES, EXPECT_OFF, FAULT_OFF, RECORD_WORDS, SENT_OFF


def _ir(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _load_u32_system(ptr):
    """System scope, as ``waitSignal`` reads the engine-written counter."""
    return llvm.load(
        i32_type(),
        ptr,
        alignment=4,
        ordering=llvm.AtomicOrdering.monotonic,
        syncscope="",
    )


def _store_u32_system(ptr, value):
    """System scope, so the host sees it (the fault word in pinned memory)."""
    llvm.store(
        _ir(value),
        ptr,
        alignment=4,
        ordering=llvm.AtomicOrdering.monotonic,
        syncscope="",
    )


def _load_i64(addr):
    """A plain load of the int64 at device address ``addr`` (the route table)."""
    return fx.Int64(
        llvm.load(ir.IntegerType.get_signless(64), signal_ptr(addr), alignment=8)
    )


def _load_i32(addr):
    """The low half of the int64 at ``addr``: route fields that fit 32 bits."""
    return fx.Int32(local_load_u32(signal_ptr(addr)))


def _spin_until(ptr, flag, limit):
    """Spins until the u32 at ``ptr`` reaches ``flag`` (wrap-safe signed difference) or
    for ``limit`` polls; returns the last value read."""
    i32 = i32_type()
    loop = scf.WhileOp([i32, i32], [_ir(_load_u32_system(ptr)), _ir(fx.Int32(0))])
    cond = ir.Block.create_at_start(loop.before, [i32, i32])
    body = ir.Block.create_at_start(loop.after, [i32, i32])
    with ir.InsertionPoint(cond):
        cur, polls = fx.Int32(cond.arguments[0]), fx.Int32(cond.arguments[1])
        behind = _ir((cur - fx.Int32(flag)) < fx.Int32(0))
        more = arith.AndIOp(behind, _ir(polls < fx.Int32(limit))).result
        scf.ConditionOp(more, [cond.arguments[0], cond.arguments[1]])
    with ir.InsertionPoint(body):
        polls = _ir(fx.Int32(body.arguments[1]) + fx.Int32(1))
        scf.YieldOp([_ir(_load_u32_system(ptr)), polls])
    return fx.Int32(loop.results[0])


def build_kernels(rank: int, world: int, queue: int):
    """``(send, wait, quiet)`` launchers for ``rank``. ``live == 0`` makes each a no-op
    (a load check that touches no peer and no counter)."""
    wave = detect_wave_size()
    block = -(-world // wave) * wave
    rec_bytes = RECORD_WORDS * 8
    # The FlyDSL disk cache does not hash kernel bodies: everything baked in is named.
    tag = f"r{rank}_w{world}_q{queue}_b{block}"

    @flyc.kernel(name=f"mori_sdma_a2av_send_{tag}", known_block_size=[block, 1, 1])
    def send_kernel(
        dev_comm: Int64,
        win: Int64,
        table: Int64,
        stride: Int64,
        src: Int64,
        channel: Int32,
        live: Int32,
    ):
        tid = fx.thread_idx.x
        w = cco.CachedWindow(win)
        sdma = cco.DevComm(dev_comm).sdma()
        # Built before the branches: a CachedWindow cannot be captured into an `if`.
        dst_base = fx.Int64(w.lsa_ptr(tid, CTRL_BYTES))
        mine = fx.Int64(w.lsa_ptr(rank, 0))
        sent_ptr = signal_ptr(mine + fx.Int64(SENT_OFF))
        expect_ptr = signal_ptr(
            mine + fx.Int64(EXPECT_OFF) + fx.Int64(channel) * fx.Int64(4)
        )
        fault = fx.Int32(local_load_u32(signal_ptr(mine + fx.Int64(FAULT_OFF))))
        peer_rows = table + stride * fx.Int64(tid)
        # Once faulted, post nothing: the counters still advance, so they stay aligned.
        post_now = live * (fx.Int32(1) - fault)
        if post_now == 1:
            if tid < world:
                if tid != rank:
                    # Every record unrung; the last one also bumps the peer's signal,
                    # which the engine runs after every copy before it on the queue.
                    count = _load_i32(peer_rows)
                    first = peer_rows + fx.Int64(8)
                    for i in range(count - fx.Int32(1)):
                        rec = first + fx.Int64(i) * fx.Int64(rec_bytes)
                        kind = _load_i32(rec)
                        s_ptr = src + _load_i64(rec + fx.Int64(8))
                        d_ptr = dst_base + _load_i64(rec + fx.Int64(16))
                        if kind == 1:
                            sdma.put2d_ptr(
                                tid,
                                d_ptr,
                                _load_i32(rec + fx.Int64(48)),
                                s_ptr,
                                _load_i32(rec + fx.Int64(40)),
                                _load_i32(rec + fx.Int64(24)),
                                _load_i32(rec + fx.Int64(32)),
                                queue,
                                aggregate=True,
                            )
                        if kind != 1:
                            sdma.put_ptr(
                                tid,
                                d_ptr,
                                s_ptr,
                                _load_i64(rec + fx.Int64(24)),
                                queue,
                                aggregate=True,
                            )
                    rec_l = first + fx.Int64(count - fx.Int32(1)) * fx.Int64(rec_bytes)
                    kind_l = _load_i32(rec_l)
                    s_last = src + _load_i64(rec_l + fx.Int64(8))
                    d_last = dst_base + _load_i64(rec_l + fx.Int64(16))
                    if kind_l == 1:
                        sdma.put2d_ptr(
                            tid,
                            d_last,
                            _load_i32(rec_l + fx.Int64(48)),
                            s_last,
                            _load_i32(rec_l + fx.Int64(40)),
                            _load_i32(rec_l + fx.Int64(24)),
                            _load_i32(rec_l + fx.Int64(32)),
                            queue,
                            remote_signal=True,
                            aggregate=True,
                        )
                    if kind_l != 1:
                        sdma.put_ptr(
                            tid,
                            d_last,
                            s_last,
                            _load_i64(rec_l + fx.Int64(24)),
                            queue,
                            remote_signal=True,
                            aggregate=True,
                        )
                    sdma.commit(tid, queue)
        fgpu.barrier()
        if live == 1:
            if tid == 0:
                sent = fx.Int32(local_load_u32(sent_ptr)) + fx.Int32(1)
                local_store_u32(sent_ptr, sent)
                local_store_u32(expect_ptr, sent)

    @flyc.jit
    def send(
        dev_comm: Int64,
        win: Int64,
        table: Int64,
        stride: Int64,
        src: Int64,
        channel: Int32,
        live: Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        send_kernel(dev_comm, win, table, stride, src, channel, live).launch(
            grid=(1, 1, 1), block=[block, 1, 1], stream=stream
        )

    @flyc.kernel(name=f"mori_sdma_a2av_wait_{tag}", known_block_size=[block, 1, 1])
    def wait_kernel(
        dev_comm: Int64,
        win: Int64,
        fault_host: Int64,
        channel: Int32,
        live: Int32,
        spin_limit: Int32,
    ):
        tid = fx.thread_idx.x
        w = cco.CachedWindow(win)
        sdma = cco.DevComm(dev_comm).sdma()
        mine = fx.Int64(w.lsa_ptr(rank, 0))
        fault_ptr = signal_ptr(mine + fx.Int64(FAULT_OFF))
        expect = fx.Int32(
            local_load_u32(
                signal_ptr(
                    mine + fx.Int64(EXPECT_OFF) + fx.Int64(channel) * fx.Int64(4)
                )
            )
        )
        slot = signal_ptr(fx.Int64(sdma.signal_slot(tid, queue)))
        limit = spin_limit * (fx.Int32(1) - fx.Int32(local_load_u32(fault_ptr)))
        if live == 1:
            if tid < world:
                if tid != rank:
                    last = _spin_until(slot, expect, limit)
                    if (last - expect) < fx.Int32(0):
                        local_store_u32(fault_ptr, fx.Int32(1))
                        _store_u32_system(signal_ptr(fault_host), fx.Int32(1))

    @flyc.jit
    def wait(
        dev_comm: Int64,
        win: Int64,
        fault_host: Int64,
        channel: Int32,
        live: Int32,
        spin_limit: Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        wait_kernel(dev_comm, win, fault_host, channel, live, spin_limit).launch(
            grid=(1, 1, 1), block=[block, 1, 1], stream=stream
        )

    @flyc.kernel(name=f"mori_sdma_a2av_quiet_{tag}", known_block_size=[block, 1, 1])
    def quiet_kernel(dev_comm: Int64, win: Int64, live: Int32):
        tid = fx.thread_idx.x
        sdma = cco.DevComm(dev_comm).sdma()
        if live == 1:
            if tid < world:
                if tid != rank:
                    sdma.quiet_queue(tid, queue)

    @flyc.jit
    def quiet(
        dev_comm: Int64, win: Int64, live: Int32, stream: fx.Stream = fx.Stream(None)
    ):
        quiet_kernel(dev_comm, win, live).launch(
            grid=(1, 1, 1), block=[block, 1, 1], stream=stream
        )

    return send, wait, quiet
