"""Requests of the STORMReconController; the analysis settings are in model/smlm.py."""
from typing import Literal, Optional

from pydantic import BaseModel, Field

from .smlm import LocalizationSettings


class STORMProcessingParameters(LocalizationSettings):
    """How blinks are found, fitted and drawn."""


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
