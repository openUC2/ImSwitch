import { createSlice } from "@reduxjs/toolkit";
import { v4 as uuidv4 } from "uuid";
import { wellLayoutDevelopment } from "../../axon/WellSelectorUtils.js";
import { setCurrentObjective } from "./ObjectiveSlice";

const cloneLayout = (layout) => ({
  ...layout,
  wells: Array.isArray(layout?.wells)
    ? layout.wells.map((well) => ({ ...well }))
    : [],
});

// Define the initial state
const initialExperimentState = {
  name: "experiment",
  wellLayout: cloneLayout(wellLayoutDevelopment),
  pointList: [
    /* Example item:
    {
      id: uuidv4(),
      name: "",
      x: 100000,
      y: 100000,
      shape: "",
      rectPlusX: 0,
      rectMinusX: 0,
      rectPlusY: 0,
      rectMinusY: 0,
      circleRadiusX: 0,
      circleRadiusY: 0
    },
    */
  ],
  parameterValue: {
    illumination: [],
    channelEnabledForExperiment: [], // Per-channel boolean: include this channel in experiment (separate from physical laser on/off)
    darkfield: false,
    illuIntensities: 0,
    differentialPhaseContrast: false,
    timeLapsePeriod: 0.1,
    numberOfImages: 1,
    burstStop: "frames", // at period 0: "frames" (numberOfImages), "duration" or "manual"
    burstDurationS: 10,
    autoFocus: false,
    autoFocusMin: 0.0,
    autoFocusMax: 0.0,
    autoFocusStepSize: 0.1,
    autoFocusIlluminationChannel: "", // Selected illumination channel for autofocus
    autoFocusSettleTime: 0.1, // Settling time between steps (seconds)
    autoFocusRange: 100, // Z-range to scan (±range from current position)
    autoFocusResolution: 10, // Step size in Z
    autoFocusCropsize: 2048, // Crop size for focus calculation
    autoFocusStaticOffset: 0.0, // Static offset to add to final focus position
    autoFocusTwoStage: false, // Enable two-stage autofocus (coarse + fine scan)
    autoFocusAlgorithm: "LAPE", // Focus measurement method (LAPE, GLVA, JPEG)
    // Software autofocus method: "scan" (Z-sweep) or "hillClimbing" (gradient search)
    autoFocusSoftwareMethod: "scan",
    // Hill-climbing autofocus parameters
    autoFocusHillClimbingInitialStep: 20, // Starting step size (µm)
    autoFocusHillClimbingMinStep: 1, // Convergence criterion (µm)
    autoFocusHillClimbingStepReduction: 0.5, // Step reduction factor on reversal
    autoFocusHillClimbingMaxIterations: 50, // Safety iteration limit
    // Hardware autofocus (FocusLock-based one-shot) parameters
    autoFocusMode: "software", // "software" (Z-sweep/hill-climbing) or "hardware" (one-shot using FocusLock)
    autofocus_max_attempts: 3, // Max attempts for hardware autofocus
    autofocus_target_focus_setpoint: 0, // Target focus setpoint for hardware autofocus
    // Autofocus scheduling
    autoFocusEveryNFovs: 1, // Autofocus every Nth field of view within a round (1 = every FOV)
    autoFocusPeriodRounds: 1, // Run autofocus only every Nth timelapse round (1 = every round)
    autoFocusApplyGlobalOffset: true, // Apply the AF result as a global Z offset to all capture moves
    zStack: false,
    zStackMin: 0.0,
    zStackMax: 0.0,
    zStackStepSize: 0.1,
    // "range": evenly spaced planes from zStackMin/Max/StepSize. "individual":
    // hand-picked planes from zStackOffsets (Individual Slices / Table tabs).
    zStackMode: "range",
    zStackOffsets: [], // relative µm offsets, used when zStackMode === "individual"
    // XY scan speed in stage units (UC2/ESP32: steps/s; 80000 = 25 mm/s at
    // 0.3125 µm/step); 0 = this instrument's tested speed (setup experiment.scanSpeedXY)
    speed: 80000,
    z_speed: 5000,
    // Stage acceleration (steps/s²) for the scan. Applied to XY and Z moves.
    acceleration: 1000000,
    z_acceleration: 1000000,
    // Tiling behaviour toggles (Tiling tab). Default off.
    returnToOrigin: false, // move stage back to pre-scan XYZ when the scan ends
    overrideZWithCurrentZ: false, // use current stage Z for every position (ignored if focus map active)
    // Per channel; null (or a missing entry) = keep what the camera is set to
    // (the live view, or the objective's stored exposure/gain).
    gains: [],
    exposureTimes: [],
    performanceMode: false,
    // Performance mode advanced settings
    performanceTriggerMode: "hardware", // "hardware" (external trigger) or "software" (callback-based)
    performanceStrobe: false, // the stage does not stop, a flash takes each picture
    performanceTPreMs: 90, // Pre-exposure settle time in milliseconds
    performanceTPostMs: 50, // Post-exposure time (exposure) in milliseconds
    ome_write_tiff: false,
    ome_write_zarr: false,
    ome_write_stitched_tiff: true,
    // Shading (flat-field) correction of the stitched image. flatFieldX/Y: clear
    // glass where a fresh reference is taken at the start of the run (set by
    // "Detect tissue"); null = the stored reference of the objective.
    flatField: false,
    flatFieldX: null,
    flatFieldY: null,
    ome_write_individual_tiffs: false,
    ome_pyramid: false, // 2x/4x/8x levels of the stitched canvas at the end of a run (off for now)
    ome_write_ashlar_stitch: false,
    ashlar_pixel_size: 1.0, // µm/pixel — physical pixel size for Ashlar alignment
    ashlar_pixel_size_user_set: false, // true once the user has manually edited the field
    ashlar_maximum_shift: 50.0, // µm — max per-tile corrective shift allowed by Ashlar
    ashlar_align_channel: 0, // zero-based channel index used for tile alignment
    // Tile overlap parameters (moved from WellSelectorSlice)
    overlapWidth: 0.0, // 0.0 = no overlap (100% spacing), 0.1 = 10% overlap (90% spacing)
    overlapHeight: 0.0, // 0.0 = no overlap (100% spacing), 0.1 = 10% overlap (90% spacing)
    // Snakescan pattern for tiling
    is_snakescan: true, // Snake pattern (alternating row directions), on by default
    // Illumination mode
    keepIlluminationOn: "auto", // "auto" = on for single channel, off for multi | "on" = always keep on | "off" = per-frame toggle
    // Turn illumination off during the wait between timelapse rounds even when
    // keepIlluminationOn keeps it on within a round (avoids continuous exposure).
    turnOffIlluminationBetweenTimepoints: true,
    // Cut CAN-bus power (complete darkness) around every exposure. For
    // low-light / luminescence imaging where indicator LEDs must be off.
    busPowerDarkness: false,
    // Per-channel kind-specific params (radius/RGB) keyed by channel name.
    // Drives LED-matrix synthetic channels ("ring" / "dpc"); ignored for
    // "default" channels.  Example shape:
    //   { "LED Matrix Ring": { radius: 8, intensityR: 0, intensityG: 255, intensityB: 0 },
    //     "LED Matrix DPC":  { intensityR: 0, intensityG: 255, intensityB: 0 } }
    illuminationParams: {},
  },
  // A 20x needs about 25 times the exposure of a 4x: every lens (slot) keeps the exposure times
  // and gains that were set for it. channelsLens: the lens that parameterValue's are for.
  channelsLens: null,
  channelsOfLens: {}, // slot: {exposureTimes, gains}
};

// Create slice
const experimentSlice = createSlice({
  name: "experimentState",
  initialState: initialExperimentState,
  reducers: {
    //------------------------ well layout
    setWellLayout: (state, action) => {
      state.wellLayout = action.payload;
    },
    //------------------------ parameter
    setIllumination: (state, action) => {
      console.log("setIllumination", action.payload);
      state.parameterValue.illumination = action.payload;
    },
    // Set the entire array of per-channel experiment inclusion flags
    setChannelEnabledForExperiment: (state, action) => {
      console.log("setChannelEnabledForExperiment", action.payload);
      state.parameterValue.channelEnabledForExperiment = action.payload;
    },
    // Toggle a single channel's experiment inclusion by index
    toggleChannelForExperiment: (state, action) => {
      const index = action.payload;
      console.log("toggleChannelForExperiment", index);
      const arr = [...state.parameterValue.channelEnabledForExperiment];
      if (index >= 0 && index < arr.length) {
        arr[index] = !arr[index];
        state.parameterValue.channelEnabledForExperiment = arr;
      }
    },
    setDarkfield: (state, action) => {
      console.log("setDarkfield");
      state.parameterValue.darkfield = action.payload;
    },
    setIlluminationIntensities: (state, action) => {
      console.log("setIlluminationIntensities");
      state.parameterValue.illuIntensities = action.payload;
    },
    setDifferentialPhaseContrast: (state, action) => {
      console.log("setDifferentialPhaseContrast");
      state.parameterValue.differentialPhaseContrast = action.payload;
    },
    setTimeLapsePeriod: (state, action) => {
      console.log("setTimeLapsePeriod");
      state.parameterValue.timeLapsePeriod = action.payload;
    },
    setBurstStop: (state, action) => {
      state.parameterValue.burstStop = action.payload;
    },
    setBurstDurationS: (state, action) => {
      state.parameterValue.burstDurationS = action.payload;
    },
    setNumberOfImages: (state, action) => {
      console.log("setNumberOfImages");
      state.parameterValue.numberOfImages = action.payload;
    },
    setAutoFocus: (state, action) => {
      console.log("setAutoFocus");
      state.parameterValue.autoFocus = action.payload;
    },
    setAutoFocusMin: (state, action) => {
      console.log("setAutoFocusMin");
      state.parameterValue.autoFocusMin = action.payload;
    },
    setAutoFocusMax: (state, action) => {
      console.log("setAutoFocusMax");
      state.parameterValue.autoFocusMax = action.payload;
    },
    setAutoFocusStepSize: (state, action) => {
      console.log("setAutoFocusStepSize");
      state.parameterValue.autoFocusStepSize = action.payload;
    },
    setAutoFocusIlluminationChannel: (state, action) => {
      console.log("setAutoFocusIlluminationChannel");
      state.parameterValue.autoFocusIlluminationChannel = action.payload;
    },
    setAutoFocusSettleTime: (state, action) => {
      console.log("setAutoFocusSettleTime");
      state.parameterValue.autoFocusSettleTime = action.payload;
    },
    setAutoFocusRange: (state, action) => {
      console.log("setAutoFocusRange");
      state.parameterValue.autoFocusRange = action.payload;
    },
    setAutoFocusResolution: (state, action) => {
      console.log("setAutoFocusResolution");
      state.parameterValue.autoFocusResolution = action.payload;
    },
    setAutoFocusCropsize: (state, action) => {
      console.log("setAutoFocusCropsize");
      state.parameterValue.autoFocusCropsize = action.payload;
    },
    setAutoFocusStaticOffset: (state, action) => {
      console.log("setAutoFocusStaticOffset");
      state.parameterValue.autoFocusStaticOffset = action.payload;
    },
    setAutoFocusTwoStage: (state, action) => {
      console.log("setAutoFocusTwoStage");
      state.parameterValue.autoFocusTwoStage = action.payload;
    },
    setAutoFocusAlgorithm: (state, action) => {
      console.log("setAutoFocusAlgorithm");
      state.parameterValue.autoFocusAlgorithm = action.payload;
    },
    setAutoFocusMode: (state, action) => {
      console.log("setAutoFocusMode", action.payload);
      state.parameterValue.autoFocusMode = action.payload;
    },
    setAutoFocusEveryNFovs: (state, action) => {
      state.parameterValue.autoFocusEveryNFovs = Math.max(
        1,
        Math.round(action.payload || 1),
      );
    },
    setAutoFocusPeriodRounds: (state, action) => {
      state.parameterValue.autoFocusPeriodRounds = Math.max(1, Math.round(action.payload || 1));
    },
    setAutoFocusApplyGlobalOffset: (state, action) => {
      state.parameterValue.autoFocusApplyGlobalOffset = action.payload;
    },
    setAutoFocusSoftwareMethod: (state, action) => {
      state.parameterValue.autoFocusSoftwareMethod = action.payload;
    },
    setAutoFocusHillClimbingInitialStep: (state, action) => {
      state.parameterValue.autoFocusHillClimbingInitialStep = action.payload;
    },
    setAutoFocusHillClimbingMinStep: (state, action) => {
      state.parameterValue.autoFocusHillClimbingMinStep = action.payload;
    },
    setAutoFocusHillClimbingStepReduction: (state, action) => {
      state.parameterValue.autoFocusHillClimbingStepReduction = action.payload;
    },
    setAutoFocusHillClimbingMaxIterations: (state, action) => {
      state.parameterValue.autoFocusHillClimbingMaxIterations = action.payload;
    },
    setAutoFocusMaxAttempts: (state, action) => {
      console.log("setAutoFocusMaxAttempts", action.payload);
      state.parameterValue.autofocus_max_attempts = action.payload;
    },
    setAutoFocusTargetSetpoint: (state, action) => {
      console.log("setAutoFocusTargetSetpoint", action.payload);
      state.parameterValue.autofocus_target_focus_setpoint = action.payload;
    },
    setZStack: (state, action) => {
      console.log("setZStack");
      state.parameterValue.zStack = action.payload;
    },
    setZStackMin: (state, action) => {
      console.log("setZStackMin");
      state.parameterValue.zStackMin = action.payload;
    },
    setZStackMax: (state, action) => {
      console.log("setZStackMax");
      state.parameterValue.zStackMax = action.payload;
    },
    setZStackStepSize: (state, action) => {
      console.log("setZStackStepSize");
      state.parameterValue.zStackStepSize = action.payload;
    },
    setZStackMode: (state, action) => {
      state.parameterValue.zStackMode = action.payload;
    },
    setZStackOffsets: (state, action) => {
      state.parameterValue.zStackOffsets = Array.isArray(action.payload)
        ? [...action.payload].sort((a, b) => a - b)
        : [];
    },
    addZStackOffset: (state, action) => {
      const value = action.payload;
      const existing = state.parameterValue.zStackOffsets;
      // Dedupe within 1 nm to avoid float-equality misses on repeated clicks.
      if (existing.some((v) => Math.abs(v - value) < 1e-6)) return;
      state.parameterValue.zStackOffsets = [...existing, value].sort((a, b) => a - b);
    },
    removeZStackOffsetAt: (state, action) => {
      const index = action.payload;
      state.parameterValue.zStackOffsets = state.parameterValue.zStackOffsets.filter(
        (_, i) => i !== index,
      );
    },
    updateZStackOffsetAt: (state, action) => {
      // Intentionally does NOT re-sort: sorting here would reorder table rows
      // out from under the user mid-edit whenever a typed value crosses a
      // neighboring one. Execution order doesn't matter — the backend sorts
      // zStackOffsets itself before building the Z-stack.
      const { index, value } = action.payload;
      const arr = [...state.parameterValue.zStackOffsets];
      if (index >= 0 && index < arr.length) {
        arr[index] = value;
        state.parameterValue.zStackOffsets = arr;
      }
    },
    setSpeed: (state, action) => {
      console.log("setSpeed");
      state.parameterValue.speed = action.payload;
    },
    setZSpeed: (state, action) => {
      console.log("setZSpeed");
      state.parameterValue.z_speed = action.payload;
    },
    setAcceleration: (state, action) => {
      state.parameterValue.acceleration = Math.max(0, action.payload);
    },
    setZAcceleration: (state, action) => {
      state.parameterValue.z_acceleration = Math.max(0, action.payload);
    },
    setGains: (state, action) => {
      console.log("setGains");
      state.parameterValue.gains = action.payload;
    },
    setExposureTimes: (state, action) => {
      console.log("setExposureTime");
      state.parameterValue.exposureTimes = action.payload;
    },
    //------------------------ generic
    updateParameter: (state, action) => {
      console.log("setParameter", action.payload);
      const { key, value } = action.payload; //Call: updateParameter({parameterName: value})
      if (state.parameterValue.hasOwnProperty(key)) {
        state.parameterValue[key] = value;
      }
    },
    setPerformanceMode: (state, action) => {
      console.log("setPerformanceMode", action.payload);
      state.parameterValue.performanceMode = action.payload;
    },
    setPerformanceTriggerMode: (state, action) => {
      console.log("setPerformanceTriggerMode", action.payload);
      state.parameterValue.performanceTriggerMode = action.payload; // "hardware" or "software"
    },
    setPerformanceStrobe: (state, action) => {
      state.parameterValue.performanceStrobe = action.payload;
    },
    setPerformanceTPreMs: (state, action) => {
      console.log("setPerformanceTPreMs", action.payload);
      state.parameterValue.performanceTPreMs = Math.max(0, action.payload);
    },
    setPerformanceTPostMs: (state, action) => {
      console.log("setPerformanceTPostMs", action.payload);
      state.parameterValue.performanceTPostMs = Math.max(0, action.payload);
    },
    setOmeWriteTiff: (state, action) => {
      console.log("setOmeWriteTiff", action.payload);
      state.parameterValue.ome_write_tiff = action.payload;
    },
    setOmePyramid: (state, action) => {
      state.parameterValue.ome_pyramid = action.payload;
    },
    setOmeWriteZarr: (state, action) => {
      console.log("setOmeWriteZarr", action.payload);
      state.parameterValue.ome_write_zarr = action.payload;
    },
    setFlatField: (state, action) => {
      state.parameterValue.flatField = Boolean(action.payload);
    },
    // {x, y} of clear glass for the shading reference, or null for the stored one
    setFlatFieldSpot: (state, action) => {
      state.parameterValue.flatFieldX = action.payload ? action.payload.x : null;
      state.parameterValue.flatFieldY = action.payload ? action.payload.y : null;
    },
    setOmeWriteStitchedTiff: (state, action) => {
      console.log("setOmeWriteStitchedTiff", action.payload);
      state.parameterValue.ome_write_stitched_tiff = action.payload;
    },
    setOmeWriteIndividualTiffs: (state, action) => {
      console.log("setOmeWriteIndividualTiffs", action.payload);
      state.parameterValue.ome_write_individual_tiffs = action.payload;
    },
    setOmeWriteAshlarStitch: (state, action) => {
      console.log("setOmeWriteAshlarStitch", action.payload);
      state.parameterValue.ome_write_ashlar_stitch = action.payload;
    },
    setAshlarPixelSize: (state, action) => {
      state.parameterValue.ashlar_pixel_size = action.payload;
      state.parameterValue.ashlar_pixel_size_user_set = true;
    },
    setAshlarPixelSizeCalibrated: (state, action) => {
      if (!state.parameterValue.ashlar_pixel_size_user_set) {
        state.parameterValue.ashlar_pixel_size = action.payload;
      }
    },
    setAshlarMaximumShift: (state, action) => {
      state.parameterValue.ashlar_maximum_shift = action.payload;
    },
    setAshlarAlignChannel: (state, action) => {
      state.parameterValue.ashlar_align_channel = action.payload;
    },
    //------------------------ overlap parameters
    setOverlapWidth: (state, action) => {
      console.log("setOverlapWidth", action.payload);
      state.parameterValue.overlapWidth = Math.max(
        -15,
        Math.min(0.5, action.payload),
      ); // Clamp between -0.5 and 0.5 (-50% to 50%)
    },
    setOverlapHeight: (state, action) => {
      console.log("setOverlapHeight", action.payload);
      state.parameterValue.overlapHeight = Math.max(
        -15,
        Math.min(0.5, action.payload),
      ); // Clamp between -0.5 and 0.5 (-50% to 50%)
    },
    setIsSnakescan: (state, action) => {
      console.log("setIsSnakescan", action.payload);
      state.parameterValue.is_snakescan = action.payload;
    },
    setReturnToOrigin: (state, action) => {
      state.parameterValue.returnToOrigin = action.payload;
    },
    setOverrideZWithCurrentZ: (state, action) => {
      state.parameterValue.overrideZWithCurrentZ = action.payload;
    },
    setKeepIlluminationOn: (state, action) => {
      console.log("setKeepIlluminationOn", action.payload);
      state.parameterValue.keepIlluminationOn = action.payload;
    },
    setTurnOffIlluminationBetweenTimepoints: (state, action) => {
      state.parameterValue.turnOffIlluminationBetweenTimepoints = action.payload;
    },
    setBusPowerDarkness: (state, action) => {
      state.parameterValue.busPowerDarkness = action.payload;
    },
    // Wholesale replace the per-channel kind-specific params dict.  Used
    // when hydrating from a preset or resetting the whole channel config.
    setIlluminationParams: (state, action) => {
      console.log("setIlluminationParams", action.payload);
      state.parameterValue.illuminationParams =
        action.payload && typeof action.payload === "object"
          ? action.payload
          : {};
    },
    // Merge a single channel's params dict.  Payload shape:
    //   { channelName: "LED Matrix Ring", params: { radius: 8, intensityG: 255 } }
    // Missing keys are preserved (partial updates), set value to undefined to remove a key.
    setIlluminationParamsForChannel: (state, action) => {
      const { channelName, params } = action.payload || {};
      if (!channelName || !params || typeof params !== "object") return;
      const current = state.parameterValue.illuminationParams || {};
      state.parameterValue.illuminationParams = {
        ...current,
        [channelName]: { ...(current[channelName] || {}), ...params },
      };
    },
    //------------------------ points
    createPoint: (state, action) => {
      console.log("createPoint", action);
      const newPoint = {
        id: uuidv4(),
        x: action.payload.x,
        y: action.payload.y,
        z: action.payload.z != null ? action.payload.z : 0,
        name: action.payload.name != null ? action.payload.name : "",
        shape: action.payload.shape != null ? action.payload.shape : "",
        rectPlusX:
          action.payload.rectPlusX != null ? action.payload.rectPlusX : 0,
        rectPlusY:
          action.payload.rectPlusY != null ? action.payload.rectPlusY : 0,
        rectMinusX:
          action.payload.rectMinusX != null ? action.payload.rectMinusX : 0,
        rectMinusY:
          action.payload.rectMinusY != null ? action.payload.rectMinusY : 0,
        circleRadiusX:
          action.payload.circleRadiusX != null
            ? action.payload.circleRadiusX
            : 0,
        circleRadiusY:
          action.payload.circleRadiusY != null
            ? action.payload.circleRadiusY
            : 0,
        // Optional grouping metadata. Points sharing the same ``areaId`` /
        // ``groupId`` belong to a single logical scan area (e.g. freehand
        // polygon, area-select rectangle, per-well subpoints) and downstream
        // writers should co-locate their images in one zarr/tif folder.
        areaId: action.payload.areaId,
        areaType: action.payload.areaType,
        groupId: action.payload.groupId,
        wellId: action.payload.wellId,
        // Plate wells: the labware, an optional condition label and the grid
        // of fields around the centre ({ nx, ny }, plateLayout.wellPoint),
        // tiled with the field of view at scan time.
        labwareLoadName: action.payload.labwareLoadName,
        conditionLabel: action.payload.conditionLabel,
        fieldGrid: action.payload.fieldGrid
          ? { nx: action.payload.fieldGrid.nx, ny: action.payload.fieldGrid.ny }
          : undefined,
        // Pre-computed scan positions for region-style points (e.g. a freehand
        // polygon) so the whole region is ONE point-list entry / scan group.
        neighborPointList: Array.isArray(action.payload.neighborPointList)
          ? action.payload.neighborPointList
          : [],
        // The drawn outline of a freehand region (stage µm). Kept so the
        // region can be re-tiled when the objective (FOV) or overlap changes;
        // ``neighborPointList`` is only the current tiling of it.
        polygon: Array.isArray(action.payload.polygon)
          ? action.payload.polygon.map((p) => ({ x: p.x, y: p.y }))
          : undefined,
        // Every outline loop of an area the plate-map brush edited (even-odd:
        // holes and separate pieces); ``polygon`` is then its largest loop.
        polygons: Array.isArray(action.payload.polygons)
          ? action.payload.polygons.map((loop) => loop.map((p) => ({ x: p.x, y: p.y })))
          : undefined,
        // Autofocus points for the focus map (stage µm), e.g. spread over the
        // tissue by "Detect tissue"; used instead of a grid over the bounds.
        focusPoints: Array.isArray(action.payload.focusPoints)
          ? action.payload.focusPoints.map((p) => ({ x: p.x, y: p.y }))
          : undefined,
        // Outlines of the tissue found by "Detect tissue" (stage µm), drawn
        // on the plate map; the scan outline (``polygon``) adds a margin.
        tissueOutlines: Array.isArray(action.payload.tissueOutlines)
          ? action.payload.tissueOutlines.map((poly) => poly.map((p) => ({ x: p.x, y: p.y })))
          : undefined,
      };

      console.log("createPoint newPoint", newPoint);
      // Prevent duplicate points with the same physical position and shape
      const isDuplicate = state.pointList.some(
        (existing) =>
          existing.x === newPoint.x &&
          existing.y === newPoint.y &&
          existing.shape === newPoint.shape &&
          existing.rectPlusX === newPoint.rectPlusX &&
          existing.rectPlusY === newPoint.rectPlusY &&
          existing.rectMinusX === newPoint.rectMinusX &&
          existing.rectMinusY === newPoint.rectMinusY &&
          existing.circleRadiusX === newPoint.circleRadiusX &&
          existing.circleRadiusY === newPoint.circleRadiusY &&
          (existing.fieldGrid?.nx ?? 1) === (newPoint.fieldGrid?.nx ?? 1) &&
          (existing.fieldGrid?.ny ?? 1) === (newPoint.fieldGrid?.ny ?? 1),
      );
      if (!isDuplicate) {
        state.pointList.push(newPoint);
      } else {
        console.warn(
          "[ExperimentSlice] Skipped duplicate point at",
          newPoint.x,
          newPoint.y,
        );
      }
    },
    addPoint: (state, action) => {
      console.log("addPoint");
      state.pointList.push(action.payload);
    },
    appendPoints: (state, action) => {
      // Append a batch of points (e.g. from labware well-selection apply).
      // Skips duplicates by exact (x, y, name) match to avoid double-adding
      // the same well twice.
      const incoming = Array.isArray(action.payload) ? action.payload : [];
      const seen = new Set(
        state.pointList.map((p) => `${p.x}|${p.y}|${p.name || ""}`),
      );
      for (const p of incoming) {
        const newPoint = {
          id: p.id || uuidv4(),
          name: p.name || "",
          x: p.x,
          y: p.y,
          z: p.z != null ? p.z : 0,
          shape: p.shape || "",
          rectPlusX: p.rectPlusX || 0,
          rectPlusY: p.rectPlusY || 0,
          rectMinusX: p.rectMinusX || 0,
          rectMinusY: p.rectMinusY || 0,
          circleRadiusX: p.circleRadiusX || 0,
          circleRadiusY: p.circleRadiusY || 0,
          // Labware metadata pass-through
          wellId: p.wellId,
          wellRow: p.wellRow,
          wellColumn: p.wellColumn,
          labwareLoadName: p.labwareLoadName,
          conditionLabel: p.conditionLabel,
          areaType: p.areaType,
          areaId: p.areaId,
          groupId: p.groupId,
          fieldGrid: p.fieldGrid ? { nx: p.fieldGrid.nx, ny: p.fieldGrid.ny } : undefined,
        };
        const key = `${newPoint.x}|${newPoint.y}|${newPoint.name}`;
        if (!seen.has(key)) {
          state.pointList.push(newPoint);
          seen.add(key);
        }
      }
    },
    replacePoints: (state, action) => {
      // Replace the entire pointList with a new batch (well-selection apply
      // in "replace" mode).
      const incoming = Array.isArray(action.payload) ? action.payload : [];
      state.pointList = incoming.map((p) => ({
        id: p.id || uuidv4(),
        name: p.name || "",
        x: p.x,
        y: p.y,
        z: p.z != null ? p.z : 0,
        shape: p.shape || "",
        rectPlusX: p.rectPlusX || 0,
        rectPlusY: p.rectPlusY || 0,
        rectMinusX: p.rectMinusX || 0,
        rectMinusY: p.rectMinusY || 0,
        circleRadiusX: p.circleRadiusX || 0,
        circleRadiusY: p.circleRadiusY || 0,
        wellId: p.wellId,
        wellRow: p.wellRow,
        wellColumn: p.wellColumn,
        labwareLoadName: p.labwareLoadName,
        conditionLabel: p.conditionLabel,
        areaType: p.areaType,
        areaId: p.areaId,
        groupId: p.groupId,
      }));
    },
    removePoint: (state, action) => {
      console.log("removePoint");
      //return state.filter(point => point.id !== action.payload);
      state.pointList.splice(action.payload, 1);
    },
    setPointList: (state, action) => {
      console.log("setPointList");
      state.pointList = action.payload;
    },
    replacePoint: (state, action) => {
      console.log("replacePoint", action.payload);
      const { index, newPoint } = action.payload;
      if (index >= 0 && index < state.pointList.length) {
        state.pointList[index] = newPoint;
      }
    },
    // An objective switch with "Keep focus" moves the stage Z by the stored
    // focus difference of the two objectives; every position's Z follows.
    // Otherwise a 20x scan after the switch ran at the 4x's focus, 10 mm off
    // (FRAME, 2026-11-28).
    shiftPointsZ: (state, action) => {
      const dz = Number(action.payload) || 0;
      if (!dz) return;
      const shift = (p) => {
        if (typeof p?.z === "number" && Number.isFinite(p.z)) p.z += dz;
      };
      state.pointList.forEach((p) => {
        shift(p);
        (p.neighborPointList || []).forEach(shift);
      });
    },
    // Check or uncheck rows of the position list for the scan: { indices, excluded },
    // every row when indices is left out. An unchecked row keeps its settings and
    // stays on the plate map (CoordinateCalculator.isScanned). No flag means
    // scanned, so stored lists need no migration and included points carry nothing.
    setPointsExcluded: (state, action) => {
      const { indices, excluded } = action.payload;
      state.pointList.forEach((p, i) => {
        if (indices && !indices.includes(i)) return;
        if (excluded) p.excluded = true;
        else delete p.excluded;
      });
    },

    //------------------------ state
    resetState: (state) => {
      console.log("resetState");
      return initialExperimentState; // Reset to initial state
    },
  },
  extraReducers: (builder) => {
    builder.addCase(setCurrentObjective, (state, { payload: lens }) => {
      const before = state.channelsLens ?? null;
      if (lens == null || lens === before) return;
      state.channelsLens = lens;
      if (before === null) return;
      const { exposureTimes, gains } = state.parameterValue;
      state.channelsOfLens = { ...state.channelsOfLens, [before]: { exposureTimes, gains } };
      // nothing set for this lens yet: what the camera was last used with at this lens
      const own = state.channelsOfLens[lens];
      state.parameterValue.exposureTimes = own?.exposureTimes || [];
      state.parameterValue.gains = own?.gains || [];
    });
  },
});

// Export actions from slice
export const {
  setWellLayout,

  setIllumination,
  setChannelEnabledForExperiment,
  toggleChannelForExperiment,
  setDarkfield,
  setIlluminationIntensities,
  setDifferentialPhaseContrast,
  setTimeLapsePeriod,
  setNumberOfImages,
  setBurstStop,
  setBurstDurationS,
  setAutoFocus,
  setAutoFocusMin,
  setAutoFocusMax,
  setAutoFocusStepSize,
  setAutoFocusIlluminationChannel,
  setAutoFocusSettleTime,
  setAutoFocusRange,
  setAutoFocusResolution,
  setAutoFocusCropsize,
  setAutoFocusStaticOffset,
  setAutoFocusTwoStage,
  setAutoFocusAlgorithm,
  setAutoFocusMode,
  setAutoFocusEveryNFovs,
  setAutoFocusPeriodRounds,
  setAutoFocusApplyGlobalOffset,
  setAutoFocusSoftwareMethod,
  setAutoFocusHillClimbingInitialStep,
  setAutoFocusHillClimbingMinStep,
  setAutoFocusHillClimbingStepReduction,
  setAutoFocusHillClimbingMaxIterations,
  setAutoFocusMaxAttempts,
  setAutoFocusTargetSetpoint,
  setZStack,
  setZStackMin,
  setZStackMax,
  setZStackStepSize,
  setZStackMode,
  setZStackOffsets,
  addZStackOffset,
  removeZStackOffsetAt,
  updateZStackOffsetAt,
  setSpeed,
  setZSpeed,
  setAcceleration,
  setZAcceleration,
  setGains,
  setExposureTimes,
  setPerformanceMode,
  setPerformanceTriggerMode,
  setPerformanceStrobe,
  setPerformanceTPreMs,
  setPerformanceTPostMs,
  setOmeWriteTiff,
  setOmeWriteZarr,
  setOmePyramid,
  setOmeWriteStitchedTiff,
  setFlatField,
  setFlatFieldSpot,
  setOmeWriteIndividualTiffs,
  setOmeWriteAshlarStitch,
  setAshlarPixelSize,
  setAshlarPixelSizeCalibrated,
  setAshlarMaximumShift,
  setAshlarAlignChannel,
  setOverlapWidth,
  setOverlapHeight,
  setIsSnakescan,
  setReturnToOrigin,
  setOverrideZWithCurrentZ,
  setKeepIlluminationOn,
  setTurnOffIlluminationBetweenTimepoints,
  setBusPowerDarkness,
  setIlluminationParams,
  setIlluminationParamsForChannel,
  createPoint,
  addPoint,
  appendPoints,
  replacePoints,
  shiftPointsZ,
  setPointsExcluded,
  removePoint,
  setPointList,
  replacePoint,
} = experimentSlice.actions;

// Selector helper
export const getExperimentState = (state) => state.experimentState;

// Export reducer from slice
export default experimentSlice.reducer;
