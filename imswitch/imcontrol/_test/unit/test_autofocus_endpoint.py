"""The autofocus endpoint takes the steps the focus map panel sends."""
import inspect

import pytest
from pydantic import TypeAdapter

from imswitch.imcontrol.controller.controllers.AutofocusController import AutofocusController


@pytest.mark.parametrize("name", ["rangez", "resolutionz", "defocusz"])
def test_autofocus_accepts_fractions_of_a_micrometre(name):
    """A 20x is searched in 0.5 um steps; whole-number parameters answered HTTP 422."""
    annotation = inspect.signature(AutofocusController.autoFocus).parameters[name].annotation
    assert TypeAdapter(annotation).validate_python("0.5") == 0.5  # as FastAPI reads the query
