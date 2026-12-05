"""ImSwitch access for the SiLA 2 server, with no SiLA imports.

Everything here works in the device frame (µm, no stage offset) unless a name says otherwise,
raises the neutral exceptions of ``errors`` and is called from worker threads
(``asyncio.to_thread``). The features in ``..server.features`` map those exceptions onto
their own defined execution errors, because SiLA scopes errors to a feature.
"""
