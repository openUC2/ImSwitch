"""ChannelSettings (Illumination, Intensity %, ExposureTime ms, Gain): checks and switching.

Used by Autofocus and Imaging. The startup constraints hold the union over all cameras and
the highest cap over all sources; these checks refine them for the chosen camera and source.
"""
from typing import Optional

from ...io.errors import Busy, IlluminationFault


def check_channel(impl, command: str, parameter: str, detector: str, ch: dict) -> None:
    """Raise a ValidationError on ``parameter`` when the channel does not fit."""
    micro, policy = impl.micro, impl.policy
    reason = micro.camera.check_settings(detector, exposure=ch["ExposureTime"], gain=ch["Gain"])
    if reason:
        raise impl.invalid(command, parameter, reason)
    if ch["Illumination"] not in micro.light.names():
        raise impl.invalid(command, parameter, f"No light source {ch['Illumination']!r}.")
    cap = policy.intensity_cap(ch["Illumination"])
    if ch["Intensity"] > cap:
        raise impl.invalid(command, parameter, f"{ch['Illumination']}: {ch['Intensity']} % is "
                                               f"above its cap of {cap} %.")


def apply_channel(micro, detector: str, ch: dict, others_off: bool = True) -> float:
    """Camera exposure and gain, then this source on (the others off); the native value."""
    micro.camera.set_exposure(detector, ch["ExposureTime"])
    micro.camera.set_gain(detector, ch["Gain"])
    if others_off:
        for name in micro.light.names():
            if name != ch["Illumination"]:
                try:
                    micro.light.off(name)
                except Exception:
                    pass
    return micro.light.set(ch["Illumination"], ch["Intensity"])


def record(micro, ch: dict, native: Optional[float]) -> dict:
    """ChannelRecord of a channel as used."""
    wavelength = micro.light.wavelength(ch["Illumination"]) \
        if ch["Illumination"] in micro.light.names() else None
    return {"Illumination": ch["Illumination"][:128], "Intensity": float(ch["Intensity"]),
            "NativeIntensity": float(native or 0.0), "ExposureTime": float(ch["ExposureTime"]),
            "Gain": float(ch["Gain"]), "ExcitationWavelength": [wavelength] if wavelength else []}


def not_while_acquiring(ctx) -> None:
    """Setters refuse while a SiLA command holds the reservation or other work runs."""
    holder = ctx.motion.holder()
    if holder:
        raise Busy(f"Refused: the SiLA command {holder} uses the microscope.")
    reasons = ctx.busy_reasons()
    if reasons:
        raise Busy(f"Refused: {', '.join(r['Message'] for r in reasons)}.")


__all__ = ["check_channel", "apply_channel", "record", "not_while_acquiring",
           "IlluminationFault"]
