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
"""``SdmaAll2allvOp`` on 2, 4 and 8 ranks, one torchrun spawn of
``sdma_all2allv_op_worker.py`` per world size."""

import json
import os
import sys
import time
from pathlib import Path

import pytest
import torch

from . import kfd_settle

WORKER = Path(__file__).with_name("sdma_all2allv_op_worker.py")
#: Back-off before the one retry when anvil still finds the SDMA engines full.
_SETTLE_SECONDS = 15
#: Marker of anvil's SDMA queue-creation failure while those queues come back.
_QUEUE_EXHAUSTED = "anvil.cpp"


def _spawn(world, last=False):
    env = os.environ.copy()
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    result = kfd_settle.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world}",
            str(WORKER),
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = result.stdout + result.stderr
    if result.returncode != 0 and _QUEUE_EXHAUSTED in out and not last:
        time.sleep(_SETTLE_SECONDS * 3)
        return _spawn(world, last=True)
    assert result.returncode == 0, out[-8000:]
    return {
        r["case"]: r["ranks"]
        for r in (
            json.loads(ln.removeprefix("RESULT_JSON "))
            for ln in out.splitlines()
            if ln.startswith("RESULT_JSON ")
        )
    }


@pytest.fixture(scope="module", params=[2, 4, 8])
def cases(request):
    world = request.param
    if torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} GPUs")
    pytest.importorskip("flydsl")
    return _spawn(world)


def test_uneven_linear_and_2d_routes_land_exactly(cases):
    assert all(r["ok"] and not r["faulted"] for r in cases["random"]), cases["random"]


def test_channels_in_flight_land_in_send_order(cases):
    assert all(r["ok"] and not r["faulted"] for r in cases["channels"]), cases[
        "channels"
    ]


def test_a_later_channel_covers_earlier_sends(cases):
    assert all(r["ok"] and not r["faulted"] for r in cases["ordering"]), cases[
        "ordering"
    ]


def test_a_captured_send_and_wait_replay_on_new_data(cases):
    assert all(r["ok"] and not r["faulted"] for r in cases["graph"]), cases["graph"]


def test_bad_routes_raise_on_the_host(cases):
    for r in cases["validation"]:
        assert all(r["raised"].values()), r


def test_a_second_op_on_the_same_comm_works(cases):
    assert all(r["ok"] for r in cases["recreate"]), cases["recreate"]


def test_a_missing_peer_is_a_bounded_sticky_fault(cases):
    for r in cases["fault"]:
        if not r["missing"]:
            assert r["faulted"] and r["seen_while_busy"] and r["device_ok"], r
            assert r["give_up_s"] < 12 and r["sticky_s"] < 1, r
