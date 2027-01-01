"""What the computer of the microscope runs: the version of the openUC2 OS (os-rpi), its containers.

Two web pages that are part of the OS show it, so neither ImSwitch nor os-rpi has to pass it on:

    http://<computer>/admin/panel/    machine-admin, the settings page: the version of the pallet
    http://<computer>/admin/dozzle/   Dozzle, the log viewer: every container and its image

Another system has neither page.
Both are made for people, so a new version of them can look different.
Then the report says that it could not be read, and the tests go on.
"""
import html
import json
import re
import time
from urllib.parse import urlsplit

import requests

import hil_client as client

TIMEOUT = (3, 10)      # seconds to connect, and to wait for the next data
VERSION_TIMEOUT = 60   # seconds the version may be "unknown"
IMAGES_TIMEOUT = 15    # seconds Dozzle may take to send its list
# The row of the version: its title, then the version in the next <td>.
VERSION = re.compile(r'title="the currently \w+ operating system version"(?:(?!<td>).)*<td>'
                     r"\s*([^<]+?)\s*</td>", re.DOTALL)


def page(path):
    """The address of a page of the OS."""
    computer = urlsplit(client.IMSWITCH_URL).hostname
    if computer in ("localhost", "127.0.0.1", "::1"):
        # The tests run next to ImSwitch in its container, and there localhost is the container.
        computer = "host.docker.internal"
    return f"http://{computer}{path}"


def pallet_version():
    """E.g. "github.com/openUC2/os-rpi@v26.1.0". "" when it is unknown, None on another system."""
    deadline = time.monotonic() + VERSION_TIMEOUT
    while True:
        try:
            answer = requests.get(page("/admin/panel/"), timeout=TIMEOUT)
        except requests.RequestException:
            return None
        if answer.status_code != 200 or "Forklift" not in answer.text:
            return None
        version = VERSION.search(answer.text)
        if version:
            return html.unescape(version[1])
        # The OS looks its version up anew every minute, and for some seconds it is unknown.
        if time.monotonic() >= deadline:
            return ""
        time.sleep(2)


def container_images():
    """The image of every container, also of stopped ones; [] when Dozzle does not tell."""
    deadline = time.monotonic() + IMAGES_TIMEOUT
    event = None
    try:
        # A stream without an end: lines "event: <name>" and "data: <JSON>", first the whole list.
        with requests.get(page("/admin/dozzle/api/events/stream"), stream=True, timeout=TIMEOUT,
                          headers={"Accept-Encoding": "identity"}) as stream:
            for line in stream.iter_lines(chunk_size=65536):  # the list is one long line
                name, _, value = line.partition(b": ")
                if name == b"event":
                    event = value
                elif name == b"data" and event == b"containers-changed":
                    return sorted({container["image"] for container in json.loads(value)})
                if time.monotonic() >= deadline:
                    break
    except (requests.RequestException, ValueError, LookupError, TypeError):
        pass  # not there, or its list looks different now
    return []
