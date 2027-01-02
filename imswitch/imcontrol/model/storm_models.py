"""Requests of the STORMReconController; the analysis settings are in model/smlm.py."""
from typing import Dict, Literal, Optional

from pydantic import BaseModel, Field

from .smlm import LocalizationSettings


class STORMProcessingParameters(LocalizationSettings):
    """How blinks are found, fitted and drawn."""


class STORMFocusCheck(BaseModel):
    """Look for the focus now and then by the width of the blinks (model/smlm_focus.py)."""
    every_s: float = Field(60, ge=5, description="Seconds between two looks")
    step_um: float = Field(0.3, gt=0, le=2, description="How far Z goes to both sides (µm) when "
                           "the blinks got wider; about half the depth of focus")
    limit_um: float = Field(3.0, gt=0, le=20, description="Furthest from the height at the start "
                            "(µm); beyond it the focus is no longer followed")


class STORMAcquisitionParameters(BaseModel):
    """What the camera does."""
    detector_name: Optional[str] = Field(None, description="Camera; None: the first one")
    exposure_time: Optional[float] = Field(None, gt=0, description="Exposure (ms); None: as it is")
    max_frames: int = Field(-1, description="Stop after this many frames; <= 0: no limit")
    duration_s: Optional[float] = Field(None, gt=0, description="Stop after this time (s)")
    crop_enabled: bool = Field(False, description="Read out only the crop region (camera px), "
                               "which makes most cameras faster; it stays set after the run")
    crop_x: int = Field(0, ge=0)
    crop_y: int = Field(0, ge=0)
    crop_width: Optional[int] = Field(None, gt=0)
    crop_height: Optional[int] = Field(None, gt=0)
    save_format: Literal["tiff", "omezarr"] = Field("tiff", description="Raw frames: OME-TIFF "
                                                    "(uncompressed, fastest) or OME-Zarr")
    process_locally: bool = Field(True, description="Localize on this computer while recording")
    lights_off_after: bool = Field(True, description="Switch every laser and LED off when the "
                                   "recording ends, also when it fails")
    focus: Optional[STORMFocusCheck] = Field(None, description="Follow the focus; moves Z. Needs "
                                             "process_locally. None: Z stays where it is")


class STORMReconstructionRequest(BaseModel):
    session_id: Optional[str] = Field(None, description="Name of the run, part of its file names")
    acquisition_parameters: STORMAcquisitionParameters = Field(
        default_factory=STORMAcquisitionParameters)
    processing_parameters: Optional[STORMProcessingParameters] = Field(
        None, description="None: the ones set last")
    save_enabled: bool = Field(True, description="Keep raw frames, localizations (CSV) and the "
                               "reconstruction; False: preview only")


class STORMProcessingRequest(BaseModel):
    processing_parameters: STORMProcessingParameters


class STORMTestRequest(BaseModel):
    """A few frames to find the analysis settings with."""
    detector_name: Optional[str] = Field(None, description="Camera; None: the first one")
    lights: Dict[str, float] = Field(default_factory=dict, description="Lights to switch on for "
                                     "these frames only, name: value in the light's own unit. "
                                     "Empty: the lights stay as they are")
    frames: int = Field(5, ge=1, le=50)
    exposure_time: Optional[float] = Field(None, gt=0, description="Exposure (ms); None: as it is")


class STORMReanalysisRequest(BaseModel):
    """Localize a recording again."""
    path: str = Field(description="Run folder or raw stack (*.ome.tiff, *.ome.zarr), absolute or "
                      "below the data folder")
    process_locally: bool = Field(True, description="Localize on this computer")
    websmlm: bool = Field(False, description="Send the frames to a connected webSMLM page")
    processing_parameters: Optional[STORMProcessingParameters] = Field(
        None, description="None: the ones set last")
