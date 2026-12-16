import { useEffect, useRef, useCallback } from "react";
import { STAGE_LIMIT_EVENT } from "../utils/useTravelLimits";
import { isSelectedDetectorFrame } from "../utils/liveDetector";
import { useDispatch, useSelector } from "react-redux";
import store from "../state/store.js";
import * as connectionSettingsSlice from "../state/slices/ConnectionSettingsSlice.js";
import * as webSocketSlice from "../state/slices/WebSocketSlice.js";
import * as experimentStateSlice from "../state/slices/ExperimentStateSlice.js";
import * as liveStreamSlice from "../state/slices/LiveStreamSlice.js";
import * as tileStreamSlice from "../state/slices/TileStreamSlice.js";
import * as positionSlice from "../state/slices/PositionSlice.js";
import * as homingSlice from "../state/slices/HomingSlice.js";
import * as firmwareUpdateSlice from "../state/slices/FirmwareUpdateSlice.js";
import * as notificationSlice from "../state/slices/NotificationSlice.js";
import * as objectiveSlice from "../state/slices/ObjectiveSlice.js";
import * as omeZarrSlice from "../state/slices/OmeZarrTileStreamSlice.js";
import * as focusLockSlice from "../state/slices/FocusLockSlice.js";
import * as i2cSlice from "../state/slices/I2CSensorSlice.js";
import * as mazeGameSlice from "../state/slices/MazeGameSlice.js";
import * as autofocusSlice from "../state/slices/AutofocusSlice.js";
import * as opticalFlowSlice from "../state/slices/OpticalFlowSlice.js";
import * as socketDebugSlice from "../state/slices/SocketDebugSlice.js";
import * as uc2Slice from "../state/slices/UC2Slice.js";
import * as liveViewSlice from "../state/slices/LiveViewSlice.js";
import * as canOtaSlice from "../state/slices/canOtaSlice.js";
import * as usbFlashSlice from "../state/slices/usbFlashSlice.js";
import * as laserSlice from "../state/slices/LaserSlice.js";
import * as lightsheetSlice from "../state/slices/LightsheetSlice";
import * as storageSlice from "../state/slices/StorageSlice.js";
import * as detectorParametersSlice from "../state/slices/DetectorParametersSlice.js";
import * as stageMapSlice from "../state/slices/StageMapSlice.js";
import * as aufgabenSlice from "../state/slices/AufgabenSlice.js";
import * as arkitektSlice from "../state/slices/ArkitektSlice.js";
import { fetchAvailableControllers } from "../state/slices/BackendCapabilitiesSlice";

import { io } from "socket.io-client";

// MessagePack for efficient binary serialization
import { decode as msgpackDecode } from "@msgpack/msgpack";

// Import API to check livestream status
import apiViewControllerGetLiveViewActive from "../backendapi/apiViewControllerGetLiveViewActive.js";
import { fetchWithTimeout } from "../utils/fetchWithTimeout";
import fetchLaserRuntimeState from "./fetchLaserRuntimeState.js";

const isWebSocketDebugEnabled = () =>
  typeof window !== "undefined" && Boolean(window.__IMSWITCH_DEBUG_WEBSOCKET__);

// ESP32 auto-reconnect throttle: Wait 15 seconds between reconnect attempts
const ESP_RECONNECT_COOLDOWN_MS = 15000;

//##################################################################################
const WebSocketHandler = () => {
  const dispatch = useDispatch();
  const connectionCheckRef = useRef(null);
  const lastEspReconnectAttemptRef = useRef(0);
  const espReconnectInFlightRef = useRef(false);
  const illuminationSyncInFlightRef = useRef(false);

  // Per-instance server capabilities (each tab has its own)
  const serverCapabilitiesRef = useRef({
    messagepack: false,
    binary_streaming: false,
    protocol_version: "unknown",
  });

  // Access global Redux state
  const connectionSettingsState = useSelector(
    connectionSettingsSlice.getConnectionSettingsState,
  );
  const hostIP = connectionSettingsState.ip;
  const hostPort = connectionSettingsState.apiPort;

  // Memoized connection check function
  const checkUc2Connection = useCallback(
    async (ip = hostIP, port = hostPort) => {
      // Skip monitoring if backend connection is not configured
      if (!ip || !port) {
        dispatch(uc2Slice.setBackendConnected(false));
        dispatch(uc2Slice.setApiConnected(false));
        dispatch(uc2Slice.setUc2Connected(false));
        return false;
      }

      // ── Step 1: Backend API reachable and responding correctly ──
      const apiBase = `${ip}:${port}/imswitch/api/UC2ConfigController`;
      const versionBase = `${ip}:${port}/imswitch/api`;
      let backendAlive = false;

      const readBooleanJsonResponse = async (response) => {
        const contentType = response.headers.get("content-type") || "";
        if (!contentType.toLowerCase().includes("application/json")) {
          throw new Error(
            `Unexpected response type: ${contentType || "unknown"}`,
          );
        }

        const data = await response.json();
        if (typeof data !== "boolean") {
          throw new Error("Unexpected JSON payload for connection check");
        }

        return data;
      };

      const readVersionJsonResponse = async (response) => {
        const contentType = response.headers.get("content-type") || "";
        if (!contentType.toLowerCase().includes("application/json")) {
          throw new Error(
            `Unexpected response type: ${contentType || "unknown"}`,
          );
        }

        const data = await response.json();
        if (!data || typeof data.version !== "string" || !data.version) {
          throw new Error("Unexpected version payload for connection check");
        }

        return data.version;
      };

      try {
        console.debug(`[Check 1] Backend version: ${versionBase}/version`);
        const livenessResponse = await fetchWithTimeout(
          `${versionBase}/version`,
          { method: "GET" },
          5000,
        );
        backendAlive = livenessResponse.ok
          ? Boolean(await readVersionJsonResponse(livenessResponse))
          : false;
        console.debug(`[Check 1] Backend alive: ${backendAlive}`);
      } catch (error) {
        backendAlive = false;
      }
      dispatch(uc2Slice.setApiConnected(backendAlive));
      dispatch(uc2Slice.setBackendConnected(backendAlive));

      // ── Schritt 2: ESP32/UART hardware connectivity ──
      let hardwareConnected = false;
      if (backendAlive) {
        try {
          console.debug(
            `[Check 2] Hardware check: ${apiBase}/uc2_board_is_connected`,
          );
          const hwResponse = await fetchWithTimeout(
            `${apiBase}/uc2_board_is_connected`,
            { method: "GET" },
            5000,
          );
          if (hwResponse.ok) {
            hardwareConnected = await readBooleanJsonResponse(hwResponse);
          }
          console.debug(
            `[Check 2] Hardware (ESP32/UART) connected: ${hardwareConnected}`,
          );
        } catch (error) {
          hardwareConnected = false;
        }

        // If ESP is unplugged and then replugged, trigger a throttled reconnect
        // so the serial link can recover without restarting the backend.
        if (!hardwareConnected) {
          const now = Date.now();
          const canAttemptReconnect =
            !espReconnectInFlightRef.current &&
            now - lastEspReconnectAttemptRef.current >=
              ESP_RECONNECT_COOLDOWN_MS;

          if (canAttemptReconnect) {
            espReconnectInFlightRef.current = true;
            lastEspReconnectAttemptRef.current = now;

            try {
              console.debug(
                `[Check 2b] Trigger ESP reconnect: ${apiBase}/reconnect`,
              );
              //FIXME: Do not attempt aut reconnects! This results in a race condition where the stater if we are reconnected is actually not really in sync with the hardware, hence it periodically dis- and reconnects
              /*
              await fetchWithTimeout(
                `${apiBase}/reconnect`,
                { method: "GET" },
                5000,
              );
              */
            } catch (error) {
              console.debug(
                "[Check 2b] ESP reconnect request failed:",
                error?.message,
              );
            } finally {
              espReconnectInFlightRef.current = false;
            }
          }
        }
      }
      dispatch(uc2Slice.setUc2Connected(hardwareConnected));
      return hardwareConnected; // Return hardware status for compatibility
    },
    [hostIP, hostPort, dispatch],
  );

  // Sync livestream status with backend
  const syncLivestreamStatus = useCallback(async () => {
    try {
      console.log("[WebSocket] Syncing livestream status with backend...");
      const isActive = await apiViewControllerGetLiveViewActive();
      console.log(`[WebSocket] Backend livestream status: ${isActive}`);

      // Update Redux state to match backend
      dispatch(liveViewSlice.setIsStreamRunning(isActive));

      return isActive;
    } catch (error) {
      console.error("[WebSocket] Failed to sync livestream status:", error);
      // On error, assume stream is not running to prevent incorrect state
      dispatch(liveViewSlice.setIsStreamRunning(false));
      return false;
    }
  }, [dispatch]);

  // Sync laser power/enabled state with backend on every reconnect.
  // This keeps illumination controls in sync after backend restarts.
  const syncIlluminationState = useCallback(async () => {
    if (!hostIP || !hostPort) {
      return;
    }

    if (illuminationSyncInFlightRef.current) {
      return;
    }

    const parameterRangeState = store.getState().parameterRangeState;
    const sources = Array.isArray(parameterRangeState?.illuSources)
      ? parameterRangeState.illuSources
      : [];
    const kinds = Array.isArray(parameterRangeState?.illuSourceKinds)
      ? parameterRangeState.illuSourceKinds
      : [];

    if (sources.length === 0) {
      return;
    }

    illuminationSyncInFlightRef.current = true;

    try {
      const runtimeStates = await fetchLaserRuntimeState({
        hostIP,
        hostPort,
        sources,
        kinds,
      });

      runtimeStates.forEach(({ laserName, power, enabled, ok, error }) => {
        if (!ok && error) {
          console.warn(
            `[WebSocket] Failed to sync laser state for ${laserName}:`,
            error,
          );
        }

        dispatch(
          laserSlice.setLaserState({
            laserName,
            power,
            enabled,
          }),
        );
      });

      console.log("[WebSocket] Illumination state synced on reconnect.");
    } finally {
      illuminationSyncInFlightRef.current = false;
    }
  }, [dispatch, hostIP, hostPort]);

  // WebSocket connection test
  const testWebSocketConnection = useCallback(
    async (ip, port) => {
      const testIP = ip || hostIP;
      const testPort = port || connectionSettingsState.websocketPort;

      if (!testIP || !testPort) {
        dispatch(webSocketSlice.setTestStatus("failed"));
        return false;
      }

      // Extract protocol from IP settings (following Copilot Instructions)
      let protocol = "http"; // Default fallback
      let cleanIP;

      if (testIP.startsWith("https://")) {
        protocol = "https";
        cleanIP = testIP.replace(/^https?:\/\//, "");
      } else if (testIP.startsWith("http://")) {
        protocol = "http";
        cleanIP = testIP.replace(/^https?:\/\//, "");
      } else {
        // No protocol specified, use HTTP as default
        cleanIP = testIP;
      }

      const socketIOUrl = `${protocol}://${cleanIP}:${testPort}`;

      console.log(
        `Testing Socket.IO connection to: ${socketIOUrl} (protocol: ${protocol})`,
      );
      dispatch(webSocketSlice.setTestStatus("testing"));

      return new Promise((resolve) => {
        try {
          const testSocket = io(socketIOUrl, {
            path: "/imswitch/socket.io/",
            transports: ["websocket"], // Force WebSocket transport
            timeout: 5000,
            forceNew: true, // Create new connection for test
            autoConnect: false, // Manual connection control
            secure: protocol === "https", // Enable secure connection for HTTPS
          });

          const timeout = setTimeout(() => {
            testSocket.disconnect();
            dispatch(webSocketSlice.setTestStatus("timeout"));
            console.log("Socket.IO test: Timeout after 5 seconds");
            resolve(false);
          }, 5000);

          testSocket.on("connect", () => {
            clearTimeout(timeout);
            dispatch(webSocketSlice.setTestStatus("success"));
            console.log(
              `Socket.IO test: Connection successful via ${protocol}`,
            );
            testSocket.disconnect(); // Disconnect test connection immediately
            resolve(true);
          });

          testSocket.on("connect_error", (error) => {
            clearTimeout(timeout);
            dispatch(webSocketSlice.setTestStatus("failed"));
            console.log(
              `Socket.IO test: Connection failed via ${protocol}`,
              error.message,
            );
            testSocket.disconnect();
            resolve(false);
          });

          // Start the connection test
          testSocket.connect();
        } catch (error) {
          dispatch(webSocketSlice.setTestStatus("failed"));
          console.error("Socket.IO test: Exception during connection", error);
          resolve(false);
        }
      });
    },
    [hostIP, connectionSettingsState.websocketPort, dispatch],
  );

  // Listen for manual connection check requests
  useEffect(() => {
    const handleManualConnectionCheck = async (event) => {
      console.log("Manual connection check triggered (HTTP + WebSocket)");
      const { requestId, ip, port, websocketPort } = event.detail || {};

      let httpResult = false;
      let wsResult = null;

      try {
        // Test HTTP connection first
        httpResult = await checkUc2Connection(ip, port);

        // Test WebSocket connection if websocketPort is provided
        if (websocketPort) {
          wsResult = await testWebSocketConnection(ip, websocketPort);
          console.log(
            `Connection test results - HTTP: ${httpResult}, WebSocket: ${wsResult}`,
          );
        }
      } finally {
        window.dispatchEvent(
          new CustomEvent("imswitch:checkConnectionResult", {
            detail: {
              requestId,
              httpResult,
              wsResult,
            },
          }),
        );
      }
    };

    // Add event listener for manual connection checks
    window.addEventListener(
      "imswitch:checkConnection",
      handleManualConnectionCheck,
    );

    return () => {
      window.removeEventListener(
        "imswitch:checkConnection",
        handleManualConnectionCheck,
      );
    };
  }, [checkUc2Connection, testWebSocketConnection]);

  // Listen for WebSocket test requests
  useEffect(() => {
    const handleWebSocketTest = async (event) => {
      console.log("WebSocket connection test triggered");
      const { ip, websocketPort } = event.detail || {};

      const result = await testWebSocketConnection(ip, websocketPort);
      console.log(`WebSocket test result: ${result}`);
    };

    window.addEventListener("imswitch:testWebSocket", handleWebSocketTest);

    return () => {
      window.removeEventListener("imswitch:testWebSocket", handleWebSocketTest);
    };
  }, [testWebSocketConnection]);

  //##################################################################################
  useEffect(() => {
    // Extract protocol from IP settings (following ImSwitch-ReactAPP patterns)
    let protocol = "http"; // Default fallback
    let cleanIP;

    if (connectionSettingsState.ip.startsWith("https://")) {
      protocol = "https";
      cleanIP = connectionSettingsState.ip.replace(/^https?:\/\//, "");
    } else if (connectionSettingsState.ip.startsWith("http://")) {
      protocol = "http";
      cleanIP = connectionSettingsState.ip.replace(/^https?:\/\//, "");
    } else {
      // No protocol specified, use HTTP as default
      cleanIP = connectionSettingsState.ip;
    }

    // Create the socket address with proper protocol
    const address = `${protocol}://${cleanIP}:${connectionSettingsState.websocketPort}`;
    console.log("WebSocket: Creating new connection to", address);

    // Create new socket instance for this component/tab
    const socket = io(address, {
      path: "/imswitch/socket.io/",
      transports: ["websocket"],
      secure: protocol === "https", // Enable secure connection for HTTPS
    });

    // NOTE: a catch-all `socket.on("*")` that console.log'd every event used to
    // live here. It logged EVERY frame (with its full base64 payload, 18×/s),
    // which pegged the CPU — especially with DevTools open. Removed for
    // performance; re-add behind an explicit debug flag if needed.

    // Listen for a connection confirmation
    socket.on("connect", () => {
      console.log(`WebSocket connected with socket id: ${socket.id}`);
      //update redux state
      dispatch(webSocketSlice.setConnected(true));

      // Refetch available backend controllers on every reconnect so UI reacts
      // to config/controller changes after backend restarts.
      dispatch(fetchAvailableControllers());

      // Sync livestream status with backend on connect/reconnect
      // This ensures frontend state matches backend state after backend restart
      syncLivestreamStatus().then((isActive) => {
        console.log(`[WebSocket] Livestream status synced: ${isActive}`);
      });

      syncIlluminationState();
    });

    // Listen for server capabilities
    socket.on("server_capabilities", (capabilities) => {
      console.log("Received server capabilities:", capabilities);
      serverCapabilitiesRef.current = capabilities;

      // Update Redux with backend capabilities
      dispatch(
        liveStreamSlice.setBackendCapabilities({
          binaryStreaming: capabilities.binary_streaming,
          messagepack: capabilities.messagepack,
          protocolVersion: capabilities.protocol_version,
        }),
      );
    });

    // Listen for binary frame events (UC2F packets)
    // UNIFIED HANDLING: Both binary and JPEG frames use 'frame' event with complete MessagePack encoding
    // Throttle for the per-frame Redux updates. The live image is delivered to
    // the canvas imperatively (CustomEvent) every frame; the Redux slice — which
    // ~23 components subscribe to — is only refreshed at this rate so the whole
    // app does not re-render at the stream FPS. Backpressure (frame_ack) is
    // unaffected: every frame is still acknowledged below.
    let lastFrameReduxTs = 0;
    const FRAME_REDUX_THROTTLE_MS = 333; // ~3 Hz for HUD/latency/snapshot consumers

    socket.on("frame", (payload, ack) => {
      let metadata = null;
      let frameData = null;
      // Every frame is acknowledged (flow control), shown or not.
      const ackFrame = () => {
        if (ack && typeof ack === "function") {
          ack();
        } else {
          socket.emit("frame_ack", { frame_id: metadata?.frame_id });
        }
      };

      try {
        // Decode complete MessagePack payload
        if (payload instanceof ArrayBuffer || payload instanceof Uint8Array) {
          // MessagePack-encoded frame (new format)
          const decoded = msgpackDecode(payload);
          metadata = decoded.metadata;

          // Handle different frame types
          if (decoded.data) {
            // Binary frame - ensure it's an ArrayBuffer for UC2F parser
            if (decoded.data instanceof ArrayBuffer) {
              frameData = decoded.data;
            } else if (decoded.data instanceof Uint8Array) {
              // Extract the underlying ArrayBuffer
              frameData = decoded.data.buffer.slice(
                decoded.data.byteOffset,
                decoded.data.byteOffset + decoded.data.byteLength,
              );
            } else if (Array.isArray(decoded.data)) {
              // MessagePack may decode binary as array - convert to ArrayBuffer
              const uint8 = new Uint8Array(decoded.data);
              frameData = uint8.buffer;
            } else {
              console.error(
                "Unexpected binary data format:",
                typeof decoded.data,
                decoded.data,
              );
              return;
            }
          } else if (decoded.image) {
            // JPEG frame — base64 string from the backend.
            frameData = decoded.image;
          }
        } else if (Array.isArray(payload) && payload.length === 2) {
          // Legacy format: [packed_metadata, frameData]
          const metadataRaw = payload[0];
          frameData = payload[1];

          // Decode metadata
          if (
            metadataRaw instanceof ArrayBuffer ||
            metadataRaw instanceof Uint8Array
          ) {
            metadata = msgpackDecode(metadataRaw);
          } else if (typeof metadataRaw === "object") {
            metadata = metadataRaw;
          } else if (typeof metadataRaw === "string") {
            metadata = JSON.parse(metadataRaw);
          }
        } else {
          // Very old legacy format: just binary data
          frameData = payload;
        }

        // Two cameras can stream at once (e.g. widefield and observation
        // camera). Their frames used to take turns in the one live view; only
        // the selected camera's frames go on from here.
        if (!isSelectedDetectorFrame(store.getState(), metadata)) {
          ackFrame();
          return;
        }

        // Per-frame Redux updates are throttled (see above); the live canvas is
        // fed every frame via CustomEvents instead, so it still runs at full FPS.
        const nowTs = Date.now();
        const doReduxUpdate =
          nowTs - lastFrameReduxTs > FRAME_REDUX_THROTTLE_MS;
        if (doReduxUpdate) lastFrameReduxTs = nowTs;

        if (doReduxUpdate && metadata && metadata.frame_id !== undefined) {
          dispatch(liveStreamSlice.setCurrentFrameId(metadata.frame_id));
        }

        // Handle based on protocol type in metadata
        if (
          metadata &&
          (metadata.protocol === "binary" || metadata.format === "binary")
        ) {
          // Binary frame - dispatch to UC2F parser (imperative, every frame)
          window.dispatchEvent(
            new CustomEvent("uc2:frame", {
              detail: {
                buffer: frameData,
                metadata: metadata,
              },
            }),
          );
        } else if (
          metadata &&
          (metadata.protocol === "jpeg" || metadata.format === "jpeg")
        ) {
          // Live render: deliver the frame imperatively EVERY frame so the canvas
          // stays at full FPS without re-rendering the whole React tree.
          window.dispatchEvent(
            new CustomEvent("uc2:jpeg-frame", { detail: { image: frameData } }),
          );

          // Redux mirror for HUD / snapshot consumers — THROTTLED (~3 Hz). This
          // is what used to re-render ~23 components on every frame.
          if (doReduxUpdate) {
            dispatch(liveStreamSlice.setLiveViewImage(frameData));
            dispatch(liveStreamSlice.setImageFormat("jpeg"));
            if (metadata.pixel_size) {
              dispatch(liveStreamSlice.setPixelSize(metadata.pixel_size));
            }
            if (metadata.server_timestamp) {
              const latency =
                (Date.now() / 1000 - metadata.server_timestamp) * 1000;
              dispatch(liveStreamSlice.updateLatency(latency));
            }
          }
        } else if (frameData) {
          // No metadata - fallback to binary frame
          window.dispatchEvent(
            new CustomEvent("uc2:frame", {
              detail: {
                buffer: frameData,
                metadata: null,
              },
            }),
          );
        }
      } catch (error) {
        console.error("Error decoding frame:", error);
        return;
      }

      // Send acknowledgement to enable flow control (after processing).
      ackFrame();
    });

    // Listen to signals (JSON format - legacy/fallback)
    socket.on("signal", (data, ack) => {
      //console.log('WebSocket signal', data);
      //update redux state
      dispatch(webSocketSlice.incrementSignalCount());

      //handle signal
      const dataJson = JSON.parse(data);
      //console.log(dataJson);

      // Process signal data
      processSignalData(dataJson, ack);
    });

    // Listen to signals (MessagePack format - preferred for efficiency)
    socket.on("signal_msgpack", (data, ack) => {
      //console.log('WebSocket signal_msgpack received');
      //update redux state
      dispatch(webSocketSlice.incrementSignalCount());

      try {
        // Decode MessagePack data
        const dataJson = msgpackDecode(data);
        //console.log(dataJson);

        // Process signal data
        processSignalData(dataJson, ack);
      } catch (error) {
        console.error("Error decoding MessagePack signal:", error);
      }
    });

    // Common signal processing function for both JSON and MessagePack
    const processSignalData = (dataJson, ack) => {
      // Dispatch to debug slice for SocketView (do this first for all signals)
      dispatch(socketDebugSlice.addMessage(dataJson));

      // REMOVED: frame_meta handler - metadata is now sent together with binary frame
      // Store frame metadata for UC2F parsing
      // if (dataJson.name === "frame_meta" && dataJson.metadata) { ... }

      //----------------------------------------------
      if (dataJson.name === "sigUpdateImage") {
        //console.log("sigUpdateImage", dataJson);
        //update redux state - LEGACY JPEG PATH (deprecated - use 'frame' event instead)
        if (dataJson.detectorname || dataJson.detector_name) {
          // Note: Legacy JPEG image handling - kept for backward compatibility
          // The new unified "frame" event handler above should be preferred
          dispatch(liveStreamSlice.setLiveViewImage(dataJson.image));

          // Track image format and set appropriate defaults based on streaming capability
          if (dataJson.format === "jpeg") {
            dispatch(liveStreamSlice.setImageFormat("jpeg"));
            // Only set defaults on first load or if values are at default
            const currentState = store.getState().liveStreamState;
            if (
              currentState.minVal === 0 &&
              (currentState.maxVal === 65535 || currentState.maxVal === 32768)
            ) {
              // Set initial defaults for JPEG
              dispatch(liveStreamSlice.setMinVal(0));
              dispatch(liveStreamSlice.setMaxVal(255));
            }
            // Support both legacy image_id and new frame_id
            const frameId = dataJson.frame_id ?? dataJson.image_id;
            if (frameId !== undefined) {
              dispatch(liveStreamSlice.setCurrentFrameId(frameId));
            }
          } else {
            // Binary streaming - use 16-bit range
            dispatch(liveStreamSlice.setImageFormat(dataJson.format || "raw"));
            const currentState = store.getState().liveStreamState;
            if (
              currentState.minVal === 0 &&
              currentState.maxVal === 65535 &&
              currentState.backendCapabilities.binaryStreaming
            ) {
              // Set default range for binary streaming (common 16-bit range)
              dispatch(liveStreamSlice.setMinVal(0));
              dispatch(liveStreamSlice.setMaxVal(32768));
            }
          }

          // Update pixel size if available (support both field names)
          const pixelSize = dataJson.pixel_size ?? dataJson.pixelsize;
          if (pixelSize) {
            dispatch(liveStreamSlice.setPixelSize(pixelSize));
          }

          // Track latency if server timestamp is available
          if (dataJson.server_timestamp) {
            const latency =
              (Date.now() / 1000 - dataJson.server_timestamp) * 1000; // Convert to ms
            dispatch(liveStreamSlice.updateLatency(latency));
            // Log every 30th frame to avoid spam
            const currentState = store.getState().liveStreamState;
            if (currentState.stats.frameCount % 30 === 0) {
              console.log(
                `Frame latency: ${latency.toFixed(
                  1,
                )}ms (avg: ${currentState.stats.avg_latency_ms.toFixed(1)}ms)`,
              );
            }
          }

          // Send acknowledgement for JPEG frames to enable flow control
          // Support both legacy image_id and new frame_id
          const frameId = dataJson.frame_id ?? dataJson.image_id;
          if (ack && typeof ack === "function") {
            ack();
          } else {
            socket.emit("frame_ack", { frame_id: frameId });
          }

          /*
        sigUpdateImage: 
        Object { 
            name: "sigUpdateImage", 
            detectorname: "WidefieldCamera", 
            pixelsize: 0.2, 
            format: "jpeg", 
            image: "................Base64.encodede.image......." 
        }
        */
          //----------------------------------------------
        }
      } else if (dataJson.name === "sigHistogramComputed") {
        //console.log("sigHistogramComputed", dataJson);
        // Handle histogram data similar to image updates
        if (dataJson.args && dataJson.args.p0 && dataJson.args.p1) {
          dispatch(
            liveStreamSlice.setHistogramData({
              x: dataJson.args.p0, // units
              y: dataJson.args.p1, // hist
            }),
          );
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigExperimentWorkflowUpdate") {
        //Args: {"arg0":{"status":"completed","step_id":0,"name":"Move to point 0","total_step_number":2424}}
        console.log("sigExperimentWorkflowUpdate", dataJson);

        dispatch(experimentStateSlice.setStatus(dataJson.args.arg0.status));
        dispatch(experimentStateSlice.setStepID(dataJson.args.arg0.step_id));
        dispatch(experimentStateSlice.setStepName(dataJson.args.arg0.name));
        dispatch(
          experimentStateSlice.setTotalSteps(
            dataJson.args.arg0.total_step_number,
          ),
        );
      } else if (dataJson.name === "sigExperimentTileAcquired") {
        // A tile of the running experiment is taken: {x, y, w, h (stage µm), t, run}
        const tile = dataJson.args?.p0;
        if (tile) dispatch(experimentStateSlice.addScannedTile(tile));
      } else if (dataJson.name === "sigScanPictureUpdated") {
        // The scan's picture changed: {rev, bbox}; the plate map fetches it once
        dispatch(experimentStateSlice.setScanPicture(dataJson.args?.p0));
      } else if (dataJson.name === "sigExperimentImageUpdate") {
        console.log("sigExperimentImageUpdate", dataJson);

        // update from tiled view
        dispatch(tileStreamSlice.setTileViewImage(dataJson.image));
      } else if (dataJson.name === "sigObjectiveChanged") {
        console.log("sigObjectiveChanged", dataJson);
        const p = dataJson.args.p0;
        if (p.pixelsize != null)
          dispatch(objectiveSlice.setPixelSize(p.pixelsize));
        if (p.NA != null) dispatch(objectiveSlice.setNA(p.NA));
        if (p.magnification != null)
          dispatch(objectiveSlice.setMagnification(p.magnification));
        if (p.objectiveName != null)
          dispatch(objectiveSlice.setObjectiveName(p.objectiveName));
        if (p.FOV) {
          dispatch(objectiveSlice.setFovX(p.FOV[0]));
          dispatch(objectiveSlice.setFovY(p.FOV[1]));
        }
        if (p.currentObjective != null)
          dispatch(objectiveSlice.setCurrentObjective(p.currentObjective));
        if (p.x0 != null) dispatch(objectiveSlice.setPosX0(p.x0));
        if (p.x1 != null) dispatch(objectiveSlice.setPosX1(p.x1));
        if (p.z0 != null) dispatch(objectiveSlice.setPosZ0(p.z0));
        if (p.z1 != null) dispatch(objectiveSlice.setPosZ1(p.z1));
        if (p.availableObjectivesNames)
          dispatch(
            objectiveSlice.setAvailableObjectivesNames(
              p.availableObjectivesNames,
            ),
          );
        if (p.availableObjectiveMagnifications)
          dispatch(
            objectiveSlice.setAvailableObjectiveMagnifications(
              p.availableObjectiveMagnifications,
            ),
          );
        if (p.availableObjectiveNAs)
          dispatch(
            objectiveSlice.setAvailableObjectiveNAs(p.availableObjectiveNAs),
          );
        if (p.availableObjectivePixelSizes)
          dispatch(
            objectiveSlice.setAvailableObjectivePixelSizes(
              p.availableObjectivePixelSizes,
            ),
          );
        if (p.availableObjectiveMagnifications) {
          dispatch(
            objectiveSlice.setmagnification1(
              p.availableObjectiveMagnifications[0] ?? 0,
            ),
          );
          dispatch(
            objectiveSlice.setmagnification2(
              p.availableObjectiveMagnifications[1] ?? 0,
            ),
          );
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigUpdateMotorPosition") {
        // (per-position console.logs removed — they fire on every motor update)
        try {
          const parsedArgs = dataJson.args.p0;
          const positionerKeys = Object.keys(parsedArgs);

          if (positionerKeys.length > 0) {
            const key = positionerKeys[0];
            const correctedPositions = parsedArgs[key];

            // Build position update object, filtering out undefined values
            const positionUpdate = Object.fromEntries(
              Object.entries({
                x: correctedPositions.X,
                y: correctedPositions.Y,
                z: correctedPositions.Z,
                a: correctedPositions.A,
              }).filter(([_, value]) => value !== undefined),
            );

            // axes beyond X/Y/Z/A (e.g. a satellite stage with B-E)
            const extra = Object.fromEntries(
              Object.entries(correctedPositions).filter(([k]) => !["X", "Y", "Z", "A"].includes(k)),
            );
            if (Object.keys(extra).length) positionUpdate.extra = extra;

            //update redux state
            dispatch(positionSlice.setPosition(positionUpdate));
          }
        } catch (error) {
          console.error("Error in sigUpdateMotorPosition handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigHomingState") {
        // Per-axis frame-homing progress: {active, cancelled, phase, axes, message}
        try {
          const homingState = dataJson.args?.p0;
          if (homingState) {
            dispatch(homingSlice.setHomingState(homingState));
          }
        } catch (error) {
          console.error("Error in sigHomingState handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigStageLimit") {
        // A move or jog into the no-go area outside the travel limits was refused.
        window.dispatchEvent(new CustomEvent(STAGE_LIMIT_EVENT, { detail: dataJson.args?.p0 }));
        dispatch(
          notificationSlice.setNotification({
            message: dataJson.args?.p0?.message || "Move refused: outside the travel range",
            type: "warning",
            limitAxis: dataJson.args?.p0?.axis,
          }),
        );
        //----------------------------------------------
      } else if (dataJson.name === "sigDiskFull") {
        // Storage is (nearly) full: warn the user with a persistent error snackbar.
        try {
          const info = dataJson.args?.p0 || {};
          const pct = info.percent != null ? ` (${info.percent}% used)` : "";
          dispatch(
            notificationSlice.setNotification({
              message:
                (info.message ||
                  "Disk almost full — delete data to keep acquiring.") + pct,
              type: "error",
              // null -> default 10 s error toast; the backend re-emits at most
              // once per minute so the warning re-appears until space is freed.
              autoHideDuration: null,
            }),
          );
        } catch (error) {
          console.error("Error in sigDiskFull handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigFirmwareUpdatesAvailable") {
        // Opt-in check after startup found outdated boards: FirmwareUpdatePrompt asks the user.
        const info = dataJson.args?.p0;
        if (info) dispatch(firmwareUpdateSlice.setFirmwarePrompt(info));
        //----------------------------------------------
      } else if (dataJson.name === "sigUpdateLaserPower") {
        // Handle laser power/enabled state updates from backend
        // Signal format: { "p0": { "635": { "power": 10000, "enabled": true }, ... } }
        console.log("sigUpdateLaserPower received:", dataJson);
        try {
          const laserData = dataJson.args?.p0;

          if (laserData && typeof laserData === "object") {
            // Batch update all lasers in the signal
            dispatch(laserSlice.setLasersState(laserData));
          }
        } catch (error) {
          console.error("Error in sigUpdateLaserPower handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigUC2SerialReadMessage") {
        // Handle serial read messages from UC2 board
        console.log("sigUC2SerialReadMessage received:", dataJson);
        try {
          const message = dataJson.args?.p0 || "";
          dispatch(uc2Slice.addSerialLogEntry(`Read: ${message}`));
        } catch (error) {
          console.error("Error in sigUC2SerialReadMessage handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigUC2SerialWriteMessage") {
        // Handle serial write messages from UC2 board
        console.log("sigUC2SerialWriteMessage received:", dataJson);
        try {
          const message = dataJson.args?.p0 || "";
          dispatch(uc2Slice.addSerialLogEntry(`Write: ${message}`));
        } catch (error) {
          console.error("Error in sigUC2SerialWriteMessage handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigScanStatusUpdate") {
        // Handle lightsheet scan status updates
        console.log("sigScanStatusUpdate received:", dataJson);
        try {
          // Expected format: dataJson.args.p0 = { isRunning, scanMode, currentPosition, totalPositions, currentFrame, progress, zarrPath, tiffPath, errorMessage }
          const scanStatus = dataJson.args?.p0;

          if (scanStatus) {
            // Update lightsheet scan status in Redux
            dispatch(lightsheetSlice.setScanStatus(scanStatus));
          }
        } catch (error) {
          console.error("Error in sigScanStatusUpdate handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigOTAStatusUpdate") {
        // CAN streaming OTA status (backend canbus.CanOta): status is a string;
        // final states are "success" and "error".
        console.log("sigOTAStatusUpdate received:", dataJson);
        try {
          const otaStatus = dataJson.args?.p0;

          if (otaStatus && otaStatus.canId !== undefined) {
            const { canId, status, message, progress } = otaStatus;

            const statusString = status || "in_progress";
            const progressValue = progress ?? 0;
            const displayMessage = message || "Status update received";
            dispatch(
              canOtaSlice.setUpdateProgress({
                canId: canId,
                status: statusString,
                message: displayMessage,
                progress: progressValue,
                timestamp: new Date().toISOString(),
              }),
            );
            console.log(
              `OTA update for device ${canId}: ${statusString} (${progressValue}%) - ${displayMessage}`,
            );
          }
        } catch (error) {
          console.error("Error in sigOTAStatusUpdate handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigUSBFlashStatusUpdate") {
        // Handle USB flash status updates from esptool flashing process
        console.log("sigUSBFlashStatusUpdate received:", dataJson);
        try {
          const flashStatus = dataJson.args?.p0;
          if (flashStatus) {
            dispatch(
              usbFlashSlice.updateFlashProgress({
                status: flashStatus.status,
                progress: flashStatus.progress,
                message: flashStatus.message,
                details: flashStatus.details,
              }),
            );

            // Auto-advance to completion step on terminal states.
            // "cancelled" is treated as terminal so the UI unblocks even
            // when the user aborted a stuck flash via cancelUSBFlash.
            const terminalStates = [
              "success",
              "failed",
              "warning",
              "cancelled",
            ];
            if (terminalStates.includes(flashStatus.status)) {
              if (
                flashStatus.status === "success" ||
                flashStatus.status === "warning"
              ) {
                dispatch(
                  usbFlashSlice.setFlashResult({
                    status: flashStatus.status,
                    message: flashStatus.message,
                  }),
                );
              } else if (flashStatus.status === "cancelled") {
                dispatch(
                  usbFlashSlice.setFlashResult({
                    status: "cancelled",
                    message: flashStatus.message || "Flashing cancelled",
                  }),
                );
              }
              dispatch(usbFlashSlice.setIsFlashing(false));
            }
          }
        } catch (error) {
          console.error("Error in sigUSBFlashStatusUpdate handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigBusStatusUpdate") {
        // Handle CAN-bus power / emergency-stop (E-stop) status changes
        console.log("sigBusStatusUpdate received:", dataJson);
        try {
          const busStatus = dataJson.args?.p0;
          if (busStatus) {
            dispatch(uc2Slice.setBusStatus(busStatus));
          }
        } catch (error) {
          console.error("Error in sigBusStatusUpdate handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigCollisionStatusUpdate") {
        // Collision detector (GPIO slave): trip/clear events, arm/reset state
        console.log("sigCollisionStatusUpdate received:", dataJson);
        try {
          const collisionStatus = dataJson.args?.p0;
          if (collisionStatus) {
            dispatch(uc2Slice.setCollisionStatus(collisionStatus));
            // Global toast on a fresh trip so the user is warned even when
            // the Frame Settings > Collision Detection tab is not open. The
            // tab itself shows the full crash dialog with the reset flow.
            if (collisionStatus.trip && collisionStatus.latched) {
              const sensorVal = collisionStatus.event?.filtered;
              dispatch(
                notificationSlice.setNotification({
                  message:
                    "Collision detected!" +
                    (sensorVal !== undefined ? ` (sensor=${sensorVal})` : "") +
                    (collisionStatus.motorsStopped
                      ? " All motors stopped."
                      : " Auto-stop was NOT armed.") +
                    " Inspect the stage and reset the alarm in Frame Settings > Collision Detection.",
                  type: "error",
                  autoHideDuration: null,
                }),
              );
            }
          }
        } catch (error) {
          console.error("Error in sigCollisionStatusUpdate handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigStorageStatusUpdate") {
        if (isWebSocketDebugEnabled()) {
          console.log(
            "[WS-DEBUG][storage] sigStorageStatusUpdate received:",
            dataJson,
          );
        }
        try {
          const storageSnapshot = dataJson.args?.p0 || dataJson.args || {};
          dispatch(storageSlice.setStorageSnapshot(storageSnapshot));
        } catch (error) {
          console.error("Error in sigStorageStatusUpdate handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigDetectorParametersUpdated") {
        if (isWebSocketDebugEnabled()) {
          console.log(
            "[WS-DEBUG][detector] sigDetectorParametersUpdated received:",
            dataJson,
          );
        }
        try {
          const parametersUpdate = dataJson.args?.p0 || dataJson.args || {};
          // Extract parameters from the update
          const { detectorName, parameters } = parametersUpdate;
          if (parameters) {
            dispatch(detectorParametersSlice.normalizeParameters(parameters));
            if (detectorName) {
              dispatch(
                detectorParametersSlice.setCurrentDetectorName(detectorName),
              );
            }
          }
        } catch (error) {
          console.error(
            "Error in sigDetectorParametersUpdated handler:",
            error,
          );
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigStageMapTileAdded") {
        // New stitched-map tile from StageMapController: {id, x, y, widthUm,
        // heightUm, channel, image (base64 jpeg preview)}
        try {
          const tile = dataJson.args?.p0;
          if (tile && tile.image) {
            dispatch(stageMapSlice.addTile(tile));
          }
        } catch (error) {
          console.error("Error in sigStageMapTileAdded handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigStageMapTilesRemoved") {
        // The backend discarded tiles, e.g. the previous prescan overlay when
        // a new prescan starts: {ids: [...], kind: "prescan"}
        try {
          const removed = dataJson.args?.p0;
          if (removed?.ids?.length) {
            dispatch(stageMapSlice.removeTiles(removed));
          }
        } catch (error) {
          console.error("Error in sigStageMapTilesRemoved handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigStageMapStatus") {
        // Stage map runtime status (isRunning, tileCount, channels, FOV, ...)
        try {
          const mapStatus = dataJson.args?.p0;
          if (mapStatus) {
            dispatch(stageMapSlice.setStatus(mapStatus));
          }
        } catch (error) {
          console.error("Error in sigStageMapStatus handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigAufgabenEvent") {
        // Aufgaben job engine: {type: state|node|log|question|task_progress,
        // run_id, ...}; node events are throttled to 10 Hz by the backend
        try {
          const event = dataJson.args?.p0;
          if (event?.type) {
            dispatch(aufgabenSlice.aufgabenEvent(event));
          }
        } catch (error) {
          console.error("Error in sigAufgabenEvent handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigArkitektStatus") {
        // ArkitektManager connection state; during a login it carries the
        // device code (userCode) and the approval link (approveUrl)
        try {
          const arkitektStatus = dataJson.args?.p0;
          if (arkitektStatus) {
            dispatch(arkitektSlice.setStatus(arkitektStatus));
          }
        } catch (error) {
          console.error("Error in sigArkitektStatus handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigArkitektActivity") {
        // One remote call from Arkitekt, as it starts, streams and ends
        try {
          const entry = dataJson.args?.p0;
          if (entry?.id != null) {
            dispatch(arkitektSlice.upsertActivity(entry));
          }
        } catch (error) {
          console.error("Error in sigArkitektActivity handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigArkitektUpload") {
        // An image the microscope stored in Arkitekt (with a JPEG thumbnail)
        try {
          const upload = dataJson.args?.p0;
          if (upload?.id != null) {
            dispatch(arkitektSlice.addUpload(upload));
          }
        } catch (error) {
          console.error("Error in sigArkitektUpload handler:", error);
        }
        //----------------------------------------------
      } else if (dataJson.name === "sigUpdateOMEZarrStore") {
        console.log("sigUpdateOMEZarrStore", dataJson);
        //update redux state
        dispatch(omeZarrSlice.setZarrUrl(dataJson.args.p0));
        dispatch(omeZarrSlice.tileArrived());
      } else if (dataJson.name === "sigNSTORMImageAcquired") {
        //console.log("sigNSTORMImageAcquired", dataJson);
        // Update STORM frame count - expected p0 to be frame number
        if (dataJson.args && dataJson.args.p0 !== undefined) {
          dispatch({
            type: "storm/setCurrentFrameNumber",
            payload: dataJson.args.p0,
          });
        }
      } else if (dataJson.name === "sigSTORMReconstructionUpdated") {
        //console.log("sigSTORMReconstructionUpdated", dataJson);
        // Update STORM reconstructed image
        if (dataJson.args && dataJson.args.p0) {
          dispatch({
            type: "storm/setReconstructedImage",
            payload: dataJson.args.p0,
          });
        }
      } else if (dataJson.name === "sigSTORMReconstructionStarted") {
        //console.log("sigSTORMReconstructionStarted", dataJson);
        dispatch({ type: "storm/setIsReconstructing", payload: true });
      } else if (dataJson.name === "sigSTORMReconstructionStopped") {
        //console.log("sigSTORMReconstructionStopped", dataJson);
        dispatch({ type: "storm/setIsReconstructing", payload: false });
      } else if (dataJson.name === "sigUpdatedSTORMReconstruction") {
        //console.log("sigUpdatedSTORMReconstruction", dataJson);
        // Handle localization data - expected p0 to be an object with x, y, and intensity arrays
        if (dataJson.args && dataJson.args.p0) {
          try {
            let localizationsData = dataJson.args.p0;

            // If p0 is a string, parse it first
            if (typeof localizationsData === "string") {
              localizationsData = JSON.parse(localizationsData);
            }

            // Check if it has the new format with separate x, y, intensity arrays
            if (
              localizationsData.x &&
              localizationsData.y &&
              Array.isArray(localizationsData.x) &&
              Array.isArray(localizationsData.y)
            ) {
              const localizations = [];
              const minLength = Math.min(
                localizationsData.x.length,
                localizationsData.y.length,
              );

              for (let i = 0; i < minLength; i++) {
                localizations.push({
                  x: localizationsData.x[i],
                  y: localizationsData.y[i],
                  intensity: localizationsData.intensity
                    ? localizationsData.intensity[i]
                    : 0,
                });
              }

              dispatch({
                type: "storm/addLocalizations",
                payload: localizations,
              });
            } else if (Array.isArray(localizationsData)) {
              // Fallback for old format - array of objects
              const localizations = localizationsData.map((loc) => ({
                x: loc.x || loc[0],
                y: loc.y || loc[1],
                intensity: loc.intensity || 0,
              }));
              dispatch({
                type: "storm/addLocalizations",
                payload: localizations,
              });
            }
          } catch (e) {
            console.warn("Failed to parse STORM localization data:", e);
          }
        }
      } else if (dataJson.name === "sigFocusValueUpdate") {
        console.log("sigFocusValueUpdate received:", dataJson); // Debug log
        // Handle focus value updates - updated for new library format
        try {
          // Try the new format first (direct object)
          let focusData = dataJson.args || {};

          // If args is available but not an object, try args.p0
          if (dataJson.args.p0) {
            focusData = dataJson.args.p0 || {};
          }

          console.log("Parsed focus data:", focusData); // Debug log

          // Support both old and new formats
          const focusValue = focusData.focus_value || focusData.focusValue || 0;
          const currentFocusMotorPosition = focusData.current_position || 0;
          const setPointSignal =
            focusData.focus_setpoint || focusData.setPointSignal || 0;
          const timestamp = focusData.timestamp || Date.now();

          console.log("Dispatching focus values:", {
            focusValue,
            setPointSignal,
            currentFocusMotorPosition,
            timestamp,
          }); // Debug log

          dispatch(
            focusLockSlice.addFocusValue({
              focusValue,
              setPointSignal,
              currentFocusMotorPosition,
              timestamp,
            }),
          );
        } catch (error) {
          console.error("Error parsing focus value signal:", error);
        }
      } else if (dataJson.name === "sigFocusLockStateChanged") {
        //console.log("sigFocusLockStateChanged", dataJson);
        // Handle focus lock state changes - updated for new library format
        try {
          // Try to get state data from args directly or args.p0
          let stateData = dataJson.args || {};
          if (dataJson.args && dataJson.args.p0) {
            stateData = dataJson.args.p0;
          }

          if (typeof stateData === "object") {
            if (stateData.is_locked !== undefined) {
              dispatch(focusLockSlice.setFocusLocked(stateData.is_locked));
            }
            if (stateData.is_calibrating !== undefined) {
              dispatch(
                focusLockSlice.setIsCalibrating(stateData.is_calibrating),
              );
            }
            if (stateData.is_measuring !== undefined) {
              dispatch(focusLockSlice.setIsMeasuring(stateData.is_measuring));
            }
          }
        } catch (error) {
          console.error("Error parsing focus lock state signal:", error);
        }
      } else if (dataJson.name === "sigI2CSensorUpdate") {
        let sensorData = dataJson.args?.p0 || dataJson.args || {};
        // Handle I2C sensor updates - updated for new library format
        try {
          if (typeof sensorData === "object") {
            dispatch(i2cSlice.updateSensorData(sensorData));
          }
        } catch (error) {
          console.error("Error parsing I2C sensor update signal:", error);
        }
      
        /*
          // ── Live push: subscribe to the backend signal over Socket.IO ─────────
          useEffect(() => {
            if (!socket) return;
            const handler = (raw) => {
              try {
                const msg = msgpackDecode(raw);
                if (!msg || msg.name !== SIGNAL_NAME) return;
                // args = { <paramName>: record }; take the single record dict.
                const args = msg.args || {};
                const record = Array.isArray(args) ? args[0] : Object.values(args)[0];
                appendSample(record);
              } catch (e) {
                // ignore non-msgpack / unrelated frames
              }
            };
            socket.on("signal_msgpack", handler);
            return () => socket.off("signal_msgpack", handler);
          }, [socket, appendSample]);
        */

      } else if (dataJson.name === "sigCalibrationProgress") {
        //console.log("sigCalibrationProgress", dataJson);
        // Handle calibration progress updates - updated for new library format
        try {
          // Try to get progress data from args directly or args.p0
          let progressData = dataJson.args || {};
          if (dataJson.args && dataJson.args.p0) {
            progressData = dataJson.args.p0;
          }

          if (typeof progressData === "object") {
            // Add calibration progress state to Redux if needed
            console.log("Calibration progress:", progressData);
            // TODO: Add calibration progress to Redux state if needed
          }
        } catch (error) {
          console.error("Error parsing calibration progress signal:", error);
        }
      } else if (dataJson.name === "sigUpdateFocusPlot") {
        // Handle autofocus plot data updates
        try {
          if (dataJson.args && dataJson.args.p0 && dataJson.args.p1) {
            // Store focus positions in p0, contrast values in p1
            dispatch(
              autofocusSlice.setPlotData({
                x: dataJson.args.p0,
                y: dataJson.args.p1,
              }),
            );
          }
        } catch (error) {
          console.error("Error parsing autofocus plot signal:", error);
        }
      } else if (dataJson.name === "sigAutoFocusLiveValue") {
        // Handle live focus value updates during monitoring mode
        try {
          if (dataJson.args && dataJson.args.p0) {
            // p0 contains {focus_value, timestamp, method}
            dispatch(autofocusSlice.setLiveFocusValue(dataJson.args.p0));
          }
        } catch (error) {
          console.error("Error parsing autofocus live value signal:", error);
        }
      } else if (dataJson.name === "sigUpdateFlowAngle") {
        // Optical-flow live sample: p0=time (s), p1=angle (deg).
        // Single-sample stream -- we append to the Redux array so the plot
        // updates incrementally without redrawing from scratch.
        try {
          const t = Number(dataJson.args?.p0);
          const a = Number(dataJson.args?.p1);
          if (Number.isFinite(t) && Number.isFinite(a)) {
            dispatch(opticalFlowSlice.appendSample({ time: t, angle: a }));
          }
        } catch (error) {
          console.error("Error parsing optical-flow angle signal:", error);
        }
      } else if (dataJson.name === "sigFlowStateChanged") {
        // Optical-flow FSM state transitions (idle/running/finished/...)
        try {
          const newState = dataJson.args?.p0 || dataJson.args || "idle";
          if (typeof newState === "string") {
            dispatch(opticalFlowSlice.setState(newState));
          }
        } catch (error) {
          console.error("Error parsing optical-flow state signal:", error);
        }
      } else if (dataJson.name === "sigFlowResult") {
        // Optical-flow aggregated result {meanAngle, std, n, ...}
        try {
          const payload = dataJson.args?.p0 || dataJson.args;
          if (payload && typeof payload === "object") {
            dispatch(opticalFlowSlice.setResult(payload));
          }
        } catch (error) {
          console.error("Error parsing optical-flow result signal:", error);
        }
      } else if (dataJson.name === "sigGameState") {
        // Handle maze game state updates
        try {
          const gameState = dataJson.args?.p0 || dataJson.args || {};
          dispatch(mazeGameSlice.setGameState(gameState));
        } catch (error) {
          console.error("Error parsing game state signal:", error);
        }
      } else if (dataJson.name === "sigCounterUpdated") {
        // Handle maze game counter updates
        try {
          const counter =
            dataJson.args?.p0 ?? dataJson.counter ?? dataJson.value ?? 0;
          dispatch(mazeGameSlice.setCounter(counter));
        } catch (error) {
          console.error("Error parsing counter signal:", error);
        }
      } else if (dataJson.name === "sigPreviewUpdated") {
        // Handle maze game preview updates
        try {
          if (dataJson.args.p0) {
            let rawImage = dataJson.args.p0.jpeg_b64;

            // Remove the b'...' wrapper if present
            if (
              typeof rawImage === "string" &&
              rawImage.startsWith("b'") &&
              rawImage.endsWith("'")
            ) {
              rawImage = rawImage.slice(2, -1);

              // Convert escaped hex sequences (\xHH) to actual bytes
              const bytes = [];
              let i = 0;
              while (i < rawImage.length) {
                if (rawImage[i] === "\\" && rawImage[i + 1] === "x") {
                  // Parse hex escape sequence
                  const hex = rawImage.slice(i + 2, i + 4);
                  bytes.push(parseInt(hex, 16));
                  i += 4;
                } else if (rawImage[i] === "\\" && rawImage[i + 1] === "r") {
                  bytes.push(13); // \r
                  i += 2;
                } else if (rawImage[i] === "\\" && rawImage[i + 1] === "n") {
                  bytes.push(10); // \n
                  i += 2;
                } else {
                  bytes.push(rawImage.charCodeAt(i));
                  i += 1;
                }
              }

              // Convert bytes to Base64
              const uint8Array = new Uint8Array(bytes);
              let binaryString = "";
              for (let i = 0; i < uint8Array.length; i++) {
                binaryString += String.fromCharCode(uint8Array[i]);
              }
              const base64 = btoa(binaryString);

              dispatch(
                mazeGameSlice.setPreviewImage(
                  `data:image/png;base64,${base64}`,
                ),
              );
            } else {
              // If it's already a base64 string, use it directly
              dispatch(
                mazeGameSlice.setPreviewImage(
                  `data:image/png;base64,${rawImage}`,
                ),
              );
            }
          }
        } catch (error) {
          console.error("Error processing preview image:", error);
        }
      }
      // Name: sigUpdatedSTORMReconstruction => Args: {"p0":[[252.2014923095703,298.37579345703125,2814.840087890625,206508.3125,1.037859320640564]}
      else {
        //console.warn("WebSocket: Unhandled signal from socket:", dataJson.name);
        //console.warn(dataJson);
      }
    }; // End of processSignalData function

    socket.on("broadcast", (data) => {
      console.log("WebSocket broadcast");
    });

    socket.onerror = (error) => {
      console.error("WebSocket Error: ", error);
    };

    socket.onclose = () => {
      console.log("WebSocket closed");
      // Keep last manual test result visible; only mark live connection as down.
      dispatch(webSocketSlice.setConnected(false));
    };

    // Listen for disconnect events
    socket.on("disconnect", (reason) => {
      console.log(`[WebSocket] Disconnected. Reason: ${reason}`);
      dispatch(webSocketSlice.setConnected(false));

      // Note: We don't reset isStreamRunning here because the backend might still be running
      // The stream status will be re-synced on reconnect
    });

    //##################################################################################
    return () => {
      console.log("WebSocket: Cleaning up connection", socket.id);
      socket.off("signal");
      socket.off("signal_msgpack");
      socket.off("frame");
      socket.off("broadcast");
      socket.off("connect");
      socket.off("disconnect");
      socket.off("server_capabilities");
      socket.disconnect();
      socket.close();
    };
  }, [
    dispatch,
    connectionSettingsState,
    syncLivestreamStatus,
    syncIlluminationState,
  ]);

  // Global UC2 connection monitoring (periodic checks with pause functionality)
  useEffect(() => {
    let isPaused = false;

    // Clear any existing interval
    if (connectionCheckRef.current) {
      clearInterval(connectionCheckRef.current);
      connectionCheckRef.current = null;
    }

    // Function to start/stop periodic checks
    const startPeriodicChecks = () => {
      if (!isPaused && !connectionCheckRef.current) {
        // Initial connection check
        checkUc2Connection();

        // Set up periodic monitoring
        connectionCheckRef.current = setInterval(() => {
          if (!isPaused) {
            checkUc2Connection();
          }
        }, 10000); // Every 10 seconds
      }
    };

    const stopPeriodicChecks = () => {
      if (connectionCheckRef.current) {
        clearInterval(connectionCheckRef.current);
        connectionCheckRef.current = null;
      }
    };

    // Listen for pause/resume events from ConnectionSettings
    const handlePausePeriodicTests = (event) => {
      isPaused = event.detail.pause;
      console.log(
        `Periodic connection tests ${isPaused ? "paused" : "resumed"}`,
      );

      if (isPaused) {
        stopPeriodicChecks();
      } else {
        startPeriodicChecks();
      }
    };

    // Add event listener
    window.addEventListener(
      "imswitch:pausePeriodicTests",
      handlePausePeriodicTests,
    );

    // Start periodic checks initially
    startPeriodicChecks();

    return () => {
      // Cleanup
      window.removeEventListener(
        "imswitch:pausePeriodicTests",
        handlePausePeriodicTests,
      );
      stopPeriodicChecks();
    };
  }, [checkUc2Connection]); // Now using the memoized function

  return null; // This component does not render anything, just manages the WebSocket
};

export default WebSocketHandler;
