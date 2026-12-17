// webSMLM (Johannes Hohlbein, MIT) in the page as a second, independent analysis of the running
// acquisition: the bundled copy (public/websmlm) in a same-origin iframe, connected to
// /imswitch/ws/websmlm, which sends it the recorded frames in chunks of 32. Sensor settings come
// from ImSwitch, everything else is set in webSMLM itself.
import React, { useCallback, useEffect, useRef, useState } from "react";
import { useSelector } from "react-redux";
import { Alert, Box, Button, Typography } from "@mui/material";
import { getConnectionSettingsState } from "../../state/slices/ConnectionSettingsSlice";

const PAGE = `${process.env.PUBLIC_URL || ""}/websmlm/webSMLM.html`;

const setInput = (page, id, value) => {
  const input = page.document.getElementById(id);
  if (!input || value == null) return;
  if (input.type === "checkbox") input.checked = value;
  else input.value = value;
  input.dispatchEvent(new page.Event("input", { bubbles: true }));
  input.dispatchEvent(new page.Event("change", { bubbles: true }));
};

// running: a run delivers frames; optics: {pixelNm, gain, offset, sigma}; bridge: status().webSMLM;
// ownLocsPerFrame: ImSwitch's own count next to webSMLM's; recorded: the frames are saved
export default function WebSMLMPanel({ running, optics, bridge, ownLocsPerFrame, recorded }) {
  const { ip, apiPort } = useSelector(getConnectionSettingsState);
  const frame = useRef(null);
  const [loaded, setLoaded] = useState(false);
  const [result, setResult] = useState(null); // {frames, locs, recent}

  const onLoad = () => {
    const page = frame.current.contentWindow;
    const push = page.liveStreamPushChunkFile;
    if (typeof push !== "function") return; // the dev server answers unknown paths with the app
    // webSMLM counts per chunk but does not send the counts anywhere
    page.liveStreamPushChunkFile = async (file) => {
      const r = await push(file);
      setResult({ frames: r.totalFrames, locs: r.totalLocs, recent: r.chunkLocs / r.chunkFrames });
      return r;
    };
    setLoaded(true);
  };

  const connect = useCallback(() => {
    const page = frame.current?.contentWindow;
    const button = page?.document.getElementById("liveStreamConnectBtn");
    if (!button || button.disabled) return;
    setInput(page, "pxnm", optics.pixelNm);
    setInput(page, "gain", optics.gain);
    setInput(page, "camoffset", optics.offset);
    setInput(page, "psf", optics.sigma);
    setInput(page, "liveStreamEnabled", true);
    setInput(page, "liveStreamWsUrl", `${ip.replace(/^http/, "ws")}:${apiPort}/imswitch/ws/websmlm`);
    setResult(null);
    button.click();
  }, [ip, apiPort, optics.pixelNm, optics.gain, optics.offset, optics.sigma]);

  // webSMLM reads its settings when it connects: wait until the camera offset is known. The
  // server closes the connection with the run, so the next run connects again: tried with every
  // status (a new bridge object) until the page has noticed that and its button works again.
  const ready = loaded && running && optics.offset != null;
  const connected = Boolean(bridge?.connected);
  useEffect(() => {
    if (ready && !connected) connect();
  }, [ready, connected, connect, bridge]);

  return (
    <Box>
      <Box sx={{ display: "flex", alignItems: "center", gap: 2, flexWrap: "wrap", mb: 1 }}>
        <Typography variant="body2">
          {result
            ? `webSMLM: ${result.recent.toFixed(1)} localizations per frame`
              + `${ownLocsPerFrame != null ? ` (ImSwitch: ${ownLocsPerFrame.toFixed(1)})` : ""}`
              + ` · ${result.locs.toLocaleString("en")} in ${result.frames.toLocaleString("en")} frames`
            : running ? "Connecting…" : "Starts with the next run."}
        </Typography>
        <Box sx={{ flex: 1 }} />
        <Button size="small" href="https://github.com/HohlbeinLab/webSMLM" target="_blank" rel="noreferrer">
          About webSMLM
        </Button>
      </Box>
      {bridge?.framesSkipped > 0 && (
        <Alert severity="info" sx={{ mb: 1 }}>
          {`This browser analysed ${bridge.framesAnalysed.toLocaleString("en")} frames and skipped `
            + `${bridge.framesSkipped.toLocaleString("en")} to keep up.`
            + (recorded ? " The recording has all of them: localize it again in Recordings." : "")}
        </Alert>
      )}
      <Box
        component="iframe"
        ref={frame}
        title="webSMLM"
        src={PAGE}
        onLoad={onLoad}
        sx={{ width: "100%", height: "80vh", border: 1, borderColor: "divider", borderRadius: 1 }}
      />
    </Box>
  );
}
