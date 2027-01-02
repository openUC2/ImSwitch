from typing import List

from imswitch.imcommon.framework import Signal, SignalInterface
from imswitch.imcommon.model import initLogger
from imswitch.imcontrol.model.SetupInfo import ObjectiveInfo
from imswitch.imcontrol.model.stage_limits import Objective


class ObjectiveManager(SignalInterface):
    """The objective block of the setup (SetupInfo.ObjectiveInfo): one record per turret slot.

    Everything that needs a value of a lens reads its record here, ``update`` changes one and writes
    the setup file. Which lens is in the beam is the ObjectiveController's.
    """

    sigObjectiveParametersChanged = Signal(int)     # slot whose record was changed

    def __init__(self, objectiveInfo: ObjectiveInfo = None, setupInfo=None):
        super().__init__()
        self.__logger = initLogger(self)
        # without the block in the setup: no motor, no lens that is known
        self.info = objectiveInfo or ObjectiveInfo(active=False)
        self._setupInfo = setupInfo

    @property
    def slots(self) -> List[Objective]:
        return self.info.slots

    def update(self, slot: int, **values):
        """Sets fields of the record of ``slot`` (names as in stage_limits.Objective)."""
        if slot not in range(len(self.slots)):
            raise ValueError(f"There is no objective slot {slot}")
        lens = self.slots[slot]
        changes = {name: value for name, value in values.items() if getattr(lens, name) != value}
        if not changes:
            return
        for name, value in changes.items():
            setattr(lens, name, value)
        self.__logger.info(f"Objective {slot} ({lens.name}): {changes}")
        self.save()
        self.sigObjectiveParametersChanged.emit(slot)

    def save(self):
        """Writes the setup file."""
        if self._setupInfo is None:
            self.__logger.warning("Objective settings not saved: there is no setup")
            return
        self._setupInfo.objective = self.info
        from imswitch.imcontrol.model import configfiletools
        try:
            options, _ = configfiletools.loadOptions()
            configfiletools.saveSetupInfo(options, self._setupInfo)
        except Exception as e:
            self.__logger.error(f"Objective settings not saved: {e}", exc_info=True)


# Copyright (C) 2020-2026 ImSwitch developers
# This file is part of ImSwitch.
#
# ImSwitch is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# ImSwitch is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
