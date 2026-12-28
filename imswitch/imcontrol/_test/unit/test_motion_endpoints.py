"""What the web app gets from the stage endpoints when the stage or its board refuses, and jogs
of single axes. Through the server's own routes and error handlers, on uc2rest's simulated board."""
import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import APIRouter, FastAPI
from uc2rest import NoAnswer

from imswitch.imcommon.model import APIExport, initLogger
from imswitch.imcontrol.controller.controllers.PositionerController import PositionerController
from imswitch.imcontrol.controller.server.ImSwitchServer import app, includeAPIRoute

from .simulated_stage import make_stage


class Stages(dict):
    def getAllDeviceNames(self):
        return list(self)


class Other:
    @APIExport()
    def readFan(self):
        raise NoAnswer("the board on /dev/ttyUSB0 did not answer")


@pytest.fixture
def rig():
    """(call, board): call(endpoint, **query) returns the status and the body."""
    stage, board = make_stage()
    ctrl = PositionerController.__new__(PositionerController)
    ctrl._PositionerController__logger = initLogger(ctrl)
    ctrl._master = SimpleNamespace(positionersManager=Stages(Stage=stage))
    router = APIRouter()
    for owner, names in ((ctrl, ("movePositionerForever", "movePositionerXYZ", "stopAxis", "stopAllAxes")),
                         (Other(), ("readFan",))):
        for name in names:
            includeAPIRoute(router, f"/{name}", getattr(owner, name))
    api = FastAPI(exception_handlers=app.exception_handlers)
    api.include_router(router)

    def call(endpoint, **query):
        async def get():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
                return await client.get(f"/{endpoint}", params=query)
        answer = asyncio.run(get())
        return answer.status_code, answer.json()
    return call, board


def moving(board):
    return [axis for axis, state in board.axes.items() if state.motion]


def test_a_jog_of_one_axis_leaves_the_others_alone(rig):
    call, board = rig
    assert call("movePositionerForever", axis="X", speed=3000)[0] == 200
    call("movePositionerForever", axis="Y", speed=1000)
    assert moving(board) == [1, 2]
    call("movePositionerForever", axis="X", speed=0)
    assert moving(board) == [2]
    call("movePositionerForever", axis="Y", is_stop="true")
    assert moving(board) == []


def test_a_stop_that_was_not_confirmed_is_an_error(rig):
    call, board = rig
    board.nodes[11] = 0             # the motor board of X is gone
    for endpoint in ("stopAxis", "stopAllAxes"):
        status, body = call(endpoint)
        assert (status, body["detail"]["reason"]) == (409, "unreachable"), body
        assert "not confirmed" in body["detail"]["message"]
    assert call("stopAxis", axis="Y")[0] == 200


def test_a_move_that_was_waited_for_says_how_it_ended(rig):
    call, board = rig
    status, body = call("movePositionerXYZ", x=100, z=50, isBlocking="true")
    assert (status, body["end"], body["movedAxes"]) == (200, "reached", ["X", "Z"])
    board.axes[1].switches[1] = 4000
    status, body = call("movePositionerXYZ", x=9000, z=500, isBlocking="true")
    assert (status, body["end"], body["movedAxes"], body["position"]["X"]) == (200, "limit", ["X"], 4000)
    assert board.at("Z") == 50          # not without X
    assert call("movePositionerXYZ", x=100)[1]["end"] is None


def test_a_board_that_does_not_answer_is_a_503_with_the_reason(rig):
    assert rig[0]("readFan") == (503, {"detail": "the board on /dev/ttyUSB0 did not answer"})
