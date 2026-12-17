"""Tests get a config and data folder of their own, never the user's ~/ImSwitchConfig.

Here and not further down: the folders are worked out when imswitch.imcommon is imported.
"""
import atexit
import shutil
import tempfile

from imswitch.config import get_config

_folder = tempfile.mkdtemp(prefix="imswitch_test_")
atexit.register(shutil.rmtree, _folder, ignore_errors=True)
get_config().config_folder = _folder
