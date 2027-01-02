"""Tests get a config and data folder of their own, never the user's ~/ImSwitchConfig.

Here and not further down: the folders are worked out when imswitch.imcommon is imported.
"""
import atexit
import os
import shutil
import tempfile

from serial.tools import list_ports

from imswitch.config import get_config

_folder = tempfile.mkdtemp(prefix="imswitch_test_")
atexit.register(shutil.rmtree, _folder, ignore_errors=True)
get_config().config_folder = _folder
get_config().data_folder = os.path.join(_folder, "data")
os.mkdir(get_config().data_folder)     # a folder that is missing is passed over for the default

# A board is looked for on every port: no test may find the microscope of the computer it runs on.
list_ports.comports = lambda include_links=False: []
