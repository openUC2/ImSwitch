// src/i18n/de.js
// German catalog. Keys are the English source strings exactly as they appear in
// the JSX — anything missing here falls back to English, so partial coverage is
// fine and a new string never renders as a broken key.
//
// {placeholders} must survive translation verbatim; they are filled by t().

const de = {
  // --- shared UI chrome ---
  "Dark Mode": "Dunkles Design",
  Language: "Sprache",
  "Touch UI": "Touch-Bedienung",
  "Touchscreen detected": "Touchscreen erkannt",
  "No touchscreen detected": "Kein Touchscreen erkannt",
  "Number pad": "Ziffernblock",
  "UI size": "Größe der Oberfläche",

  // --- illumination colours (also used as dynamic keys, hence lower case) ---
  Red: "Rot",
  Green: "Grün",
  Blue: "Blau",
  "White (mean)": "Weiß (Mittelwert)",
  red: "Rot",
  green: "Grün",
  blue: "Blau",
  white: "Weiß",

  // --- header / documentation / overexposure ---
  "Inline Hologram Processing": "Inline-Hologramm-Verarbeitung",
  Detector: "Detektor",
  Documentation: "Dokumentation",
  "Open the HoloBox documentation in a new tab.":
    "Öffnet die HoloBox-Dokumentation in einem neuen Tab.",
  "Reduce by 30%": "Um 30 % verringern",
  "Overexposed: {percent}% of the ROI is clipped. Clipped pixels carry no fringe information — reduce the exposure time (or the illumination) until this clears.":
    "Überbelichtet: {percent} % des ROI sind übersteuert. Übersteuerte Pixel enthalten keine Interferenzinformation — verringern Sie die Belichtungszeit (oder die Beleuchtung), bis die Warnung verschwindet.",

  // --- processing controls ---
  Start: "Start",
  "Start streaming frames from the detector into the hologram reconstruction pipeline.":
    "Beginnt, Bilder vom Detektor in die Hologramm-Rekonstruktion zu streamen.",
  Resume: "Fortsetzen",
  "Resume processing live frames (restores previous binning).":
    "Setzt die Verarbeitung von Livebildern fort (stellt das vorherige Binning wieder her).",
  Pause: "Pause",
  "Pause processing — re-reconstructs only the last frame (binning=1) so you can scrub dz/ROI cheaply.":
    "Pausiert die Verarbeitung — nur das letzte Bild wird neu rekonstruiert (Binning=1), damit dz/ROI günstig durchgefahren werden können.",
  Stop: "Stopp",
  "Stop processing entirely and close the worker.":
    "Beendet die Verarbeitung vollständig und schließt den Worker.",
  Refresh: "Aktualisieren",
  "Re-read all hologram parameters from the backend.":
    "Liest alle Hologramm-Parameter erneut vom Backend.",
  Processing: "Verarbeitung läuft",
  Stopped: "Gestoppt",
  Paused: "Pausiert",
  Frames: "Bilder",
  Processed: "Verarbeitet",
  "Stream clients": "Stream-Clients",
  "BG divide ON": "Hintergrunddivision AN",

  // --- tabs ---
  Live: "Live",
  Background: "Hintergrund",
  "Refine (HQ)": "Verfeinern (HQ)",

  // --- camera stream ---
  "Camera Stream": "Kamerabild",
  "Stream not active": "Stream nicht aktiv",
  "Live preview from the detector. Click to set the hologram ROI.":
    "Live-Vorschau des Detektors. Klicken, um den Hologramm-ROI zu setzen.",
  "Click to set ROI center (auto-applies).":
    "Klicken setzt den ROI-Mittelpunkt (wird sofort übernommen).",
  Preview: "Vorschau",
  "Full-frame mode (ROI disabled)": "Vollbildmodus (ROI deaktiviert)",

  // --- processed stream ---
  "Processed Hologram": "Verarbeitetes Hologramm",
  "Reconstructed intensity at the current propagation distance dz. When dz=0 this is just the selected colour channel of the ROI.":
    "Rekonstruierte Intensität bei der aktuellen Propagationsdistanz dz. Bei dz=0 ist das nur der gewählte Farbkanal des ROI.",
  "Show the raw, in-focus hologram (reconstruct at dz=0) instead of the dz set with the slider":
    "Zeigt das rohe, fokussierte Hologramm (Rekonstruktion bei dz=0) statt des per Regler gesetzten dz",
  "Raw (dz=0)": "Roh (dz=0)",
  "Re-open the MJPEG stream (use if the processed view freezes).":
    "Öffnet den MJPEG-Stream neu (falls die verarbeitete Ansicht einfriert).",
  "dz = 0: showing the extracted {channel} channel of the ROI (no propagation).":
    "dz = 0: zeigt den extrahierten Kanal {channel} des ROI (keine Propagation).",

  // --- dz ---
  "Propagation Distance (dz)": "Propagationsdistanz (dz)",
  "Distance from sensor to virtual image plane. Larger values reconstruct objects farther from the sensor.":
    "Abstand vom Sensor zur virtuellen Bildebene. Größere Werte rekonstruieren Objekte weiter weg vom Sensor.",
  "Max dz (mm)": "Max. dz (mm)",
  "Upper bound of the slider in millimeters.":
    "Obere Grenze des Reglers in Millimetern.",
  "Step (µm)": "Schrittweite (µm)",
  "Slider step size in micrometers, at most a tenth of Max dz.":
    "Schrittweite des Reglers in Mikrometern, höchstens ein Zehntel von Max dz.",

  // --- detector panel ---
  "Illumination colour": "Beleuchtungsfarbe",
  "Illumination colour. Sets both the RGB channel that is reconstructed and the wavelength used for propagation. 'White' averages all channels.":
    "Beleuchtungsfarbe. Legt sowohl den rekonstruierten RGB-Kanal als auch die Wellenlänge für die Propagation fest. „Weiß“ mittelt alle Kanäle.",
  "Reconstructing at {nm} nm": "Rekonstruktion bei {nm} nm",
  custom: "abweichend",
  "Exposure (ms)": "Belichtung (ms)",
  "Sensor integration time in milliseconds.":
    "Integrationszeit des Sensors in Millisekunden.",
  Gain: "Verstärkung",
  "Analog gain (sensor-dependent units).":
    "Analoge Verstärkung (sensorabhängige Einheiten).",
  "Exposure mode": "Belichtungsmodus",
  "Manual: fixed exposure. Auto: camera adapts exposure each frame.":
    "Manuell: feste Belichtung. Auto: Kamera passt die Belichtung pro Bild an.",
  Manual: "Manuell",
  Auto: "Auto",
  "Exposure Auto Once": "Belichtung einmalig automatisch",
  "Run a single auto-exposure pass, then return to manual.":
    "Führt einen einzelnen Auto-Belichtungsdurchlauf aus und schaltet dann zurück auf manuell.",

  // --- white balance ---
  "White balance": "Weißabgleich",
  "Tip: under a monochromatic laser, leave AWB on Manual with neutral (1.0/1.0) gains. AWB tries to balance the scene to white and pushes the opposite-channel gain way up under a single-colour source, which is what makes a red laser look blue.":
    "Tipp: Bei monochromatischem Laser den Weißabgleich auf Manuell mit neutralen Verstärkungen (1,0/1,0) lassen. Der automatische Weißabgleich versucht, die Szene auf Weiß zu bringen, und dreht bei einfarbiger Beleuchtung die Verstärkung des Gegenkanals stark hoch — deshalb wirkt ein roter Laser dann blau.",
  "AWB mode": "Weißabgleich-Modus",
  "Auto: continuous (bad under laser). Manual: fixed gains. Once: measure now and lock.":
    "Auto: fortlaufend (ungeeignet unter Laser). Manuell: feste Verstärkungen. Einmalig: jetzt messen und festhalten.",
  "Once (lock now)": "Einmalig (jetzt festhalten)",
  "Red gain": "Rot-Verstärkung",
  "Red channel gain. Neutral = 1.0.": "Verstärkung des Rotkanals. Neutral = 1,0.",
  "Blue gain": "Blau-Verstärkung",
  "Blue channel gain. Neutral = 1.0.":
    "Verstärkung des Blaukanals. Neutral = 1,0.",
  "AWB Once": "Weißabgleich einmalig",
  "Run AWB once, lock the resulting gains. Point camera at a white target first.":
    "Führt den Weißabgleich einmal aus und hält die Verstärkungen fest. Zuvor die Kamera auf ein weißes Ziel richten.",
  "Neutral gains (1.0)": "Neutrale Verstärkungen (1,0)",
  "Reset both gains to 1.0 — neutral, no per-channel correction.":
    "Setzt beide Verstärkungen auf 1,0 zurück — neutral, keine kanalweise Korrektur.",

  // --- focus sweep ---
  "Focus Sweep (auto dz)": "Fokus-Sweep (automatisches dz)",
  Running: "Läuft",
  "Start dz (µm)": "Start-dz (µm)",
  "End dz (µm)": "End-dz (µm)",
  "Steps (< 20)": "Schritte (< 20)",
  "Start Sweep": "Sweep starten",
  "Steps dz from start to end (1 step/second) and loops until stopped. Stop keeps the currently active dz. Maximum 19 steps.":
    "Fährt dz von Start bis Ende (1 Schritt/Sekunde) und wiederholt, bis gestoppt wird. Stopp behält das gerade aktive dz. Maximal 19 Schritte.",

  // --- ROI ---
  "ROI Selection": "ROI-Auswahl",
  "Square crop in sensor pixels that gets propagated. Set to full-frame to skip cropping entirely.":
    "Quadratischer Ausschnitt in Sensorpixeln, der propagiert wird. Vollbild überspringt den Zuschnitt komplett.",
  "Full frame": "Vollbild",
  "Bypass the ROI crop and reconstruct the full sensor (with software binning applied).":
    "Umgeht den ROI-Zuschnitt und rekonstruiert den gesamten Sensor (mit Software-Binning).",
  "Reset ROI to image center, size 256px.":
    "Setzt den ROI auf die Bildmitte zurück, Größe 256 px.",
  "Center X (relative to center)": "Mitte X (relativ zur Bildmitte)",
  "Center Y (relative to center)": "Mitte Y (relativ zur Bildmitte)",
  "ROI Size": "ROI-Größe",
  backend: "Backend",
  preview: "Vorschau",
  Scaling: "Skalierung",
  subsampling: "Unterabtastung",
  binning: "Binning",
  "Apply ROI": "ROI übernehmen",

  // --- developer options ---
  "Developer Options": "Entwickleroptionen",
  "Pixel Size (µm)": "Pixelgröße (µm)",
  "Effective sensor pixel size before binning. Binning factor is applied automatically by the propagator.":
    "Effektive Sensor-Pixelgröße vor dem Binning. Der Binning-Faktor wird vom Propagator automatisch berücksichtigt.",
  "Wavelength (nm)": "Wellenlänge (nm)",
  "Illumination wavelength in nanometers. Normally set by the Illumination colour dropdown; override it here to match a measured LED peak.":
    "Beleuchtungswellenlänge in Nanometern. Wird normalerweise über die Auswahl „Beleuchtungsfarbe“ gesetzt; hier überschreiben, um einer gemessenen LED-Wellenlänge zu entsprechen.",
  "Numerical Aperture (NA)": "Numerische Apertur (NA)",
  "Reserved for future band-limiting; currently informational only.":
    "Für eine spätere Bandbegrenzung reserviert; derzeit nur informativ.",
  Binning: "Binning",
  "Software binning factor applied before propagation. Larger = faster, lower resolution.":
    "Software-Binning-Faktor vor der Propagation. Größer = schneller, geringere Auflösung.",
  "Update Frequency (Hz)": "Aktualisierungsrate (Hz)",
  "Target processing rate. Higher = more CPU. The actual rate is bounded by camera fps and reconstruction cost.":
    "Angestrebte Verarbeitungsrate. Höher = mehr CPU-Last. Die tatsächliche Rate ist durch Kamera-Bildrate und Rekonstruktionsaufwand begrenzt.",
  "Flip X": "X spiegeln",
  "Mirror image horizontally before reconstruction.":
    "Spiegelt das Bild vor der Rekonstruktion horizontal.",
  "Flip Y": "Y spiegeln",
  "Mirror image vertically before reconstruction.":
    "Spiegelt das Bild vor der Rekonstruktion vertikal.",
  Rotation: "Drehung",
  "Rotate image counter-clockwise before reconstruction (in degrees).":
    "Dreht das Bild vor der Rekonstruktion gegen den Uhrzeigersinn (in Grad).",

  // --- background tab ---
  "Background Normalization": "Hintergrund-Normalisierung",
  "Divides every live frame by a stored background image. Removes the static illumination envelope, fixed-pattern speckle (dust on fiber tip / slide / sensor glass) and the |R|² pedestal — multiplicative artifacts, so we divide, not subtract. The single biggest cheap win.":
    "Teilt jedes Livebild durch ein gespeichertes Hintergrundbild. Entfernt die statische Beleuchtungsverteilung, ortsfeste Speckle (Staub auf Faserende, Objektträger oder Sensorglas) und den |R|²-Sockel — multiplikative Artefakte, deshalb wird geteilt und nicht subtrahiert. Der größte Gewinn bei geringstem Aufwand.",
  "Median burst": "Median-Serie",
  "— capture with the sample in view; moving objects wash out, leaving the static illumination/speckle.":
    "— mit der Probe im Bild aufnehmen; bewegte Objekte mitteln sich heraus, übrig bleiben Beleuchtung und Speckle.",
  Snapshot: "Einzelbild",
  "— for static samples: move the sample out of the FOV first, then capture.":
    "— für statische Proben: die Probe zuerst aus dem Sichtfeld fahren, dann aufnehmen.",
  "Burst frames": "Bilder pro Serie",
  "Acquire (median burst)": "Aufnehmen (Median-Serie)",
  "Acquire (snapshot)": "Aufnehmen (Einzelbild)",
  Clear: "Löschen",
  "Remove the stored background and turn off live division.":
    "Entfernt den gespeicherten Hintergrund und schaltet die Live-Division ab.",
  "Divide out background (live)": "Hintergrund herausrechnen (live)",
  "Divide every live frame by this background. Disabled until a background is acquired.":
    "Teilt jedes Livebild durch diesen Hintergrund. Erst verfügbar, wenn ein Hintergrund aufgenommen wurde.",
  "Background stored": "Hintergrund gespeichert",
  "No background": "Kein Hintergrund",
  frames: "Bilder",
  "Background Preview": "Hintergrund-Vorschau",
  "The stored background (current colour channel), downsampled for display.":
    "Der gespeicherte Hintergrund (aktueller Farbkanal), zur Anzeige verkleinert.",
  "No background acquired yet.": "Noch kein Hintergrund aufgenommen.",

  // --- refine tab ---
  "High-Quality Reconstruction": "Hochwertige Rekonstruktion",
  "Iterative single-shot reconstruction. Uses the current dz and (if enabled) the background normalization. Phase retrieval suppresses the twin image; TV-regularized additionally smooths speckle while preserving edges. Takes a few seconds.":
    "Iterative Einzelbild-Rekonstruktion. Nutzt das aktuelle dz und — falls aktiviert — die Hintergrund-Normalisierung. Die Phasenrückgewinnung unterdrückt das Zwillingsbild; die TV-Regularisierung glättet zusätzlich Speckle bei erhaltenen Kanten. Dauert einige Sekunden.",
  "Reconstructs the latest frame at the current dz ({dz} µm)":
    "Rekonstruiert das letzte Bild beim aktuellen dz ({dz} µm)",
  "with background division.": "mit Hintergrunddivision.",
  "Focus dz on the Live tab first.":
    "dz zuerst im Tab „Live“ scharfstellen.",
  Method: "Methode",
  "Phase retrieval (twin-image removal)":
    "Phasenrückgewinnung (Zwillingsbild-Entfernung)",
  "TV-regularized": "TV-reguliert",
  "Phase retrieval": "Phasenrückgewinnung",
  Iterations: "Iterationen",
  iterations: "Iterationen",
  "Reconstructing...": "Rekonstruiere …",
  "Reconstruct (high quality)": "Rekonstruieren (hohe Qualität)",
  Advanced: "Erweitert",
  "Support threshold": "Support-Schwelle",
  "Object-support threshold (0–1). Higher = tighter support (less of the field is treated as object). Used by both methods.":
    "Schwelle für den Objekt-Support (0–1). Höher = engerer Support (weniger des Feldes gilt als Objekt). Wird von beiden Methoden genutzt.",
  "TV weight": "TV-Gewicht",
  "Total-variation regularization strength (TV-regularized method only). Higher = smoother, more speckle suppression, softer edges.":
    "Stärke der Total-Variation-Regularisierung (nur bei der TV-regulierten Methode). Höher = glatter, mehr Speckle-Unterdrückung, weichere Kanten.",
  Reconstruction: "Rekonstruktion",
  Amplitude: "Amplitude",
  Phase: "Phase",
  'Press "Reconstruct (high quality)" to compute.':
    "Auf „Rekonstruieren (hohe Qualität)“ drücken, um zu berechnen.",

  // ---- Hologram apps: snapshot, simulation, build guides, fringe trace
  "Off-axis controller not reachable: {msg}": "Off-Axis-Controller nicht erreichbar: {msg}",
  "Off-Axis Holography": "Off-Axis-Holografie",
  "Fringe trace": "Streifenverlauf",
  Simulate: "Simulieren",
  Learn: "Lernen",
  "Freeze the current frame; dz and sideband changes still apply to it.":
    "Friert das aktuelle Bild ein; Änderungen an dz und Seitenband wirken weiterhin darauf.",
  "Find the brightest side peak in the spectrum and select it.":
    "Sucht den hellsten Seitenpeak im Spektrum und wählt ihn aus.",
  "Find sideband": "Seitenband finden",
  "Re-read all parameters from the backend.": "Alle Parameter neu vom Backend lesen.",
  "Fringe period {p} px": "Streifenperiode {p} px",
  "1. Click the camera image to place the square on the fringes. 2. Click one of the two side peaks in the spectrum (or Find sideband). 3. Drag dz to refocus.":
    "1. Ins Kamerabild klicken, um das Quadrat auf die Streifen zu setzen. 2. Einen der beiden Seitenpeaks im Spektrum anklicken (oder „Seitenband finden“). 3. dz ziehen, um nachzufokussieren.",
  "Camera - click to place the square": "Kamera – klicken, um das Quadrat zu setzen",
  "Spectrum - click a side peak": "Spektrum – einen Seitenpeak anklicken",
  "Refocus dz": "Nachfokussieren dz",
  "dz (µm)": "dz (µm)",
  "Unwrap phase": "Phase entfalten",
  "Show the cropped spectrum": "Ausgeschnittenes Spektrum zeigen",
  "Settings - optics, region, sideband, apodization": "Einstellungen – Optik, Bereich, Seitenband, Apodisierung",
  "Pixel size (µm)": "Pixelgröße (µm)",
  "Colour channel": "Farbkanal",
  "Square size (px)": "Quadratgröße (px)",
  "Sideband X": "Seitenband X",
  "Sideband Y": "Seitenband Y",
  "Crop width": "Ausschnittbreite",
  "Crop height": "Ausschnitthöhe",
  FFT: "FFT",
  "Apodization (soft crop edge)": "Apodisierung (weicher Ausschnittrand)",
  Window: "Fenster",
  "Reading the trace failed: {msg}": "Lesen des Verlaufs fehlgeschlagen: {msg}",
  "Could not start the trace: {msg}": "Verlauf konnte nicht gestartet werden: {msg}",
  "Put the camera where the fringes are (instead of the screen). Click a pixel on a fringe flank, start, then warm one arm with your hand or push the table lightly: every fringe that passes the pixel is one bright-dark-bright cycle.":
    "Die Kamera dorthin stellen, wo die Streifen sind (statt des Schirms). Ein Pixel auf einer Streifenflanke anklicken, starten, dann einen Arm mit der Hand erwärmen oder leicht gegen den Tisch drücken: Jeder Streifen, der am Pixel vorbeiläuft, ist ein Hell-Dunkel-Hell-Zyklus.",
  "Pixel at {x}% / {y}% of the frame": "Pixel bei {x} % / {y} % des Bildes",
  "Click the live image to choose the pixel.": "Ins Livebild klicken, um das Pixel zu wählen.",
  "sensor pixel": "Sensorpixel",
  "Average over": "Mittelung über",
  "Start trace": "Verlauf starten",
  "Intensity change at the pixel": "Intensitätsänderung am Pixel",
  "time (s)": "Zeit (s)",
  "I − I(0) (counts)": "I − I(0) (Counts)",
  "Dotted lines: the counting thresholds. Export the plot with the camera icon above it.":
    "Gepunktete Linien: die Zählschwellen. Den Plot über das Kamerasymbol darüber exportieren.",
  Interferometer: "Interferometer",
  "Michelson (mirror moves λ/2 per fringe)": "Michelson (Spiegel bewegt sich λ/2 pro Streifen)",
  "Mach-Zehnder (path changes λ per fringe)": "Mach-Zehnder (Weg ändert sich um λ pro Streifen)",
  Hysteresis: "Hysterese",
  "Fringes counted": "Gezählte Streifen",
  "Mirror moved": "Spiegel bewegt um",
  "Path length changed": "Weglänge geändert um",
  Samples: "Messpunkte",
  "per s": "pro s",
  "N fringes = N × {f} × λ. One pixel cannot tell the direction: a mirror that moves forth and back counts both ways. Fringes faster than ~1 per 20 frames are missed - slow down or shorten the exposure.":
    "N Streifen = N × {f} × λ. Ein Pixel kennt die Richtung nicht: Ein Spiegel, der hin und zurück fährt, wird in beide Richtungen gezählt. Streifen schneller als ~1 pro 20 Bilder werden verpasst – langsamer bewegen oder die Belichtung verkürzen.",
  "Save as PNG": "Als PNG speichern",
  source: "Quelle",
  sample: "Probe",
  sensor: "Sensor",
  "primary wave": "Primärwelle",
  "scattered wave": "Streuwelle",
  "object wave (through the sample)": "Objektwelle (durch die Probe)",
  "reference wave": "Referenzwelle",
  "drawn larger": "vergrößert gezeichnet",
  "In-line hologram": "In-Line-Hologramm",
  "Off-axis hologram": "Off-Axis-Hologramm",
  "Everything here is computed in your browser - no microscope needed.":
    "Alles hier wird in deinem Browser berechnet – kein Mikroskop nötig.",
  Sample: "Probe",
  "One point scatterer": "Ein punktförmiger Streuer",
  "Dust particles": "Staubteilchen",
  "Transparent cells": "Durchsichtige Zellen",
  "Letters (UC2)": "Buchstaben (UC2)",
  Absorption: "Absorption",
  "Phase delay": "Phasenverzögerung",
  "Light and camera": "Licht und Kamera",
  Wavelength: "Wellenlänge",
  "Pixel size": "Pixelgröße",
  Geometry: "Geometrie",
  "Source to sample z1": "Quelle bis Probe z1",
  "Sample to sensor z2": "Probe bis Sensor z2",
  "Source size": "Quellgröße",
  "A fibre-coupled laser is a few µm wide, an LED chip 100-300 µm. A bigger source washes out the outer rings - that is spatial coherence.":
    "Ein fasergekoppelter Laser ist wenige µm breit, ein LED-Chip 100–300 µm. Eine größere Quelle verwischt die äußeren Ringe – das ist räumliche Kohärenz.",
  "Reference wave": "Referenzwelle",
  "Angle between the waves": "Winkel zwischen den Wellen",
  "Fringe direction": "Streifenrichtung",
  "Sample out of focus by": "Probe defokussiert um",
  "Sideband crop radius": "Radius des Seitenbandausschnitts",
  "Magnification M = {m} · the wave travels like a plane wave over z_eff = {zeff} µm · field of view {fov} µm":
    "Vergrößerung M = {m} · die Welle läuft wie eine ebene Welle über z_eff = {zeff} µm · Bildfeld {fov} µm",
  "1 · Sample (transmission)": "1 · Probe (Transmission)",
  "What we want to see.": "Das wollen wir sehen.",
  "2 · Scattered wave at the sensor": "2 · Streuwelle am Sensor",
  "Only the light the sample scattered.": "Nur das Licht, das die Probe gestreut hat.",
  "3 · Hologram = |primary + scattered|²": "3 · Hologramm = |Primär- + Streuwelle|²",
  "What the camera records: rings, no phase.": "Das nimmt die Kamera auf: Ringe, keine Phase.",
  "4 · Reconstruction at dz": "4 · Rekonstruktion bei dz",
  "Back-propagated by the slider below.": "Zurückpropagiert um den Wert des Schiebers unten.",
  "Reconstruction distance dz": "Rekonstruktionsabstand dz",
  "Jump to focus": "In den Fokus springen",
  "Drag dz: the rings collapse into the sample at dz = z_eff. The faint halo that stays is the twin image - the camera lost the phase, so the conjugate wave is reconstructed too. At dz = -z_eff you focus the twin instead.":
    "dz ziehen: Bei dz = z_eff fallen die Ringe zur Probe zusammen. Der schwache Halo, der bleibt, ist das Zwillingsbild – die Kamera hat die Phase verloren, deshalb wird auch die konjugierte Welle rekonstruiert. Bei dz = -z_eff fokussierst du stattdessen den Zwilling.",
  "Fringe period {p} px. The camera needs at least 2 px per fringe (better 3-4); bigger angles alias.":
    "Streifenperiode {p} px. Die Kamera braucht mindestens 2 px pro Streifen (besser 3–4); größere Winkel erzeugen Aliasing.",
  "The fringes are finer than the pixels can sample - reduce the angle.":
    "Die Streifen sind feiner, als die Pixel abtasten können – den Winkel verkleinern.",
  "1 · Sample phase": "1 · Phase der Probe",
  "Dust only absorbs. Pick cells to see a phase object.":
    "Staub absorbiert nur. Wähle Zellen, um ein Phasenobjekt zu sehen.",
  "A transparent sample only delays the light.": "Eine durchsichtige Probe verzögert das Licht nur.",
  "2 · Hologram (zoom in on the fringes)": "2 · Hologramm (in die Streifen hineinzoomen)",
  "Straight fringes, bent where the sample delays the light.":
    "Gerade Streifen, verbogen dort, wo die Probe das Licht verzögert.",
  "3 · Spectrum - click a sideband": "3 · Spektrum – ein Seitenband anklicken",
  "Centre: the plain intensities. The two side peaks carry the object wave and its twin.":
    "Mitte: die reinen Intensitäten. Die beiden Seitenpeaks tragen die Objektwelle und ihren Zwilling.",
  "4 · Reconstructed amplitude": "4 · Rekonstruierte Amplitude",
  "5 · Reconstructed phase": "5 · Rekonstruierte Phase",
  "Back to the true sideband": "Zurück zum echten Seitenband",
  "One sideband gives amplitude AND phase from a single image - no twin image. Set dz to the defocus to refocus. The other sideband is the twin: its phase is inverted and it focuses at -dz. A crop that touches the centre lets the plain intensity leak in.":
    "Ein Seitenband liefert Amplitude UND Phase aus einem einzigen Bild – ohne Zwillingsbild. dz auf die Defokussierung setzen, um nachzufokussieren. Das andere Seitenband ist der Zwilling: Seine Phase ist invertiert und er fokussiert bei -dz. Ein Ausschnitt, der die Mitte berührt, lässt die reine Intensität einsickern.",
  "Could not read this image ({msg}). Use PNG or JPG.":
    "Dieses Bild konnte nicht gelesen werden ({msg}). PNG oder JPG verwenden.",
  "Snap failed: {msg}": "Aufnahme fehlgeschlagen: {msg}",
  "Snap from camera": "Von der Kamera aufnehmen",
  "Upload image": "Bild hochladen",
  "{name} · {w} × {h} px · click the image to move the square":
    "{name} · {w} × {h} px · ins Bild klicken, um das Quadrat zu verschieben",
  "Snap a frame or upload a PNG/JPG hologram. The reconstruction runs in this browser.":
    "Ein Bild aufnehmen oder ein PNG/JPG-Hologramm hochladen. Die Rekonstruktion läuft in diesem Browser.",
  "Mean of R, G, B": "Mittelwert aus R, G, B",
  "Divide by smooth background": "Durch glatten Hintergrund teilen",
  "Crop radius": "Ausschnittradius",
  "Full image - click to choose the region": "Ganzes Bild – klicken, um den Bereich zu wählen",
  "Spectrum - click a sideband": "Spektrum – ein Seitenband anklicken",
  "Reconstructed phase": "Rekonstruierte Phase",
  "Reconstructed amplitude": "Rekonstruierte Amplitude",
  "Distance dz": "Abstand dz",
  "Slider max (µm)": "Schieber-Maximum (µm)",
  "The phase is shown wrapped to ±π. A sideband centre that is slightly off adds a tilt; click the peak more precisely or use Find sideband.":
    "Die Phase wird auf ±π gefaltet gezeigt. Ein leicht verschobenes Seitenbandzentrum fügt eine Verkippung hinzu; den Peak genauer anklicken oder „Seitenband finden“ nutzen.",
  "Drag dz until the rings collapse into sharp objects. dz is the sample-to-sensor distance (for a point source far away). Use the pixel size of the image as saved - a binned or resized image has bigger pixels.":
    "dz ziehen, bis die Ringe zu scharfen Objekten zusammenfallen. dz ist der Abstand Probe–Sensor (bei weit entfernter Punktquelle). Die Pixelgröße des gespeicherten Bildes verwenden – ein gebinntes oder verkleinertes Bild hat größere Pixel.",
  Michelson: "Michelson",
  "Mach-Zehnder (off-axis)": "Mach-Zehnder (Off-Axis)",
  "Full guide in the documentation": "Vollständige Anleitung in der Dokumentation",
  "Cube layout (top view)": "Würfelanordnung (Draufsicht)",
  "You need": "Du brauchst",
  "LED / laser": "LED / Laser",
  empty: "leer",
  "sample + camera": "Probe + Kamera",
  "fibre (laser)": "Faser (Laser)",
  "beam splitter": "Strahlteiler",
  "mirror (kinematic)": "Spiegel (kinematisch)",
  mirror: "Spiegel",
  "screen / camera": "Schirm / Kamera",
  "beam splitter 1": "Strahlteiler 1",
  "beam splitter 2": "Strahlteiler 2",
  camera: "Kamera",
  "In-line holography: a lensless microscope": "In-Line-Holografie: ein Mikroskop ohne Linse",
  "A point of light, a sparse sample and a camera - no lens. The light that passes the sample unchanged (primary wave) interferes with the light the sample scatters. The camera records the rings; the computer refocuses them.":
    "Ein Lichtpunkt, eine dünn besetzte Probe und eine Kamera – keine Linse. Das Licht, das unverändert an der Probe vorbeigeht (Primärwelle), interferiert mit dem Licht, das die Probe streut. Die Kamera nimmt die Ringe auf, der Computer fokussiert sie.",
  "LED cube (Holo target) or fibre-coupled red laser in its fibre holder":
    "LED-Würfel (Holo-Target) oder fasergekoppelter roter Laser im Faserhalter",
  "Raspberry Pi camera module with the sample holder": "Raspberry-Pi-Kameramodul mit Probenhalter",
  "a sparse sample: dust, pollen or fine sand on a coverslip":
    "eine dünn besetzte Probe: Staub, Pollen oder feiner Sand auf einem Deckglas",
  "base plate and puzzle pieces, 2 empty cubes as spacers":
    "Grundplatte und Puzzleteile, 2 leere Würfel als Abstandshalter",
  "Start with an empty base plate.": "Beginne mit einer leeren Grundplatte.",
  "Put the light source cube at one end. The light has to travel straight along the row.":
    "Setze den Lichtquellenwürfel an ein Ende. Das Licht muss gerade entlang der Reihe laufen.",
  "Add the camera cube at the other end. Fix every cube with puzzle pieces on top and bottom so the row cannot bend.":
    "Setze den Kamerawürfel ans andere Ende. Befestige jeden Würfel oben und unten mit Puzzleteilen, damit sich die Reihe nicht verbiegt.",
  "Put the sample into the camera cube, as close to the sensor as you can - almost touching. A short sample-to-sensor distance gives clear rings even with the partially coherent LED.":
    "Setze die Probe in den Kamerawürfel, so nah wie möglich an den Sensor – fast berührend. Ein kurzer Abstand Probe–Sensor gibt klare Ringe, auch mit der teilkohärenten LED.",
  "Switch the light on, cover the setup against room light and set the exposure to about 1 ms. You should see shadows with rings around them.":
    "Schalte das Licht ein, decke den Aufbau gegen Raumlicht ab und stelle die Belichtung auf etwa 1 ms. Du solltest Schatten mit Ringen darum sehen.",
  "Dust is the best first sample: small, sparse, high contrast.":
    "Staub ist die beste erste Probe: klein, dünn verteilt, kontrastreich.",
  "Washed-out image: stray light. Cover the setup with a box.":
    "Flaues Bild: Streulicht. Decke den Aufbau mit einer Schachtel ab.",
  "Saturated (white or coloured) spots carry no information: reduce the exposure.":
    "Übersteuerte (weiße oder farbige) Stellen tragen keine Information: Belichtung verringern.",
  "Then open the Live tab, choose the colour of your light and drag dz until the rings collapse into sharp objects.":
    "Öffne dann den Live-Tab, wähle die Farbe deines Lichts und ziehe dz, bis die Ringe zu scharfen Objekten zusammenfallen.",
  "Michelson interferometer: watch light cancel out": "Michelson-Interferometer: Licht löscht sich aus",
  "A beam splitter sends the laser to two mirrors; both beams come back and overlap. Where they arrive in step they add up, out of step they cancel. A change of the mirror distance by half a wavelength moves the pattern by one fringe - you measure distances of 0.3 µm.":
    "Ein Strahlteiler schickt den Laser zu zwei Spiegeln; beide Strahlen kommen zurück und überlagern sich. Wo sie im Gleichtakt ankommen, addieren sie sich, im Gegentakt löschen sie sich aus. Ändert sich der Spiegelabstand um eine halbe Wellenlänge, wandert das Muster um einen Streifen – du misst Abstände von 0,3 µm.",
  "red laser (650 nm) with fibre and fibre holder cube": "roter Laser (650 nm) mit Faser und Faserhalterwürfel",
  "beam splitter cube": "Strahlteilerwürfel",
  "two mirror cubes, at least one kinematic (adjustable)":
    "zwei Spiegelwürfel, mindestens einer kinematisch (justierbar)",
  "screen, or the Raspberry Pi camera instead of the screen":
    "Schirm, oder die Raspberry-Pi-Kamera statt des Schirms",
  "1.5 mm hex screwdriver, base plate, puzzle pieces": "1,5-mm-Inbusschlüssel, Grundplatte, Puzzleteile",
  "Put the fibre holder cube on the plate. Do not switch the laser on yet.":
    "Setze den Faserhalterwürfel auf die Platte. Den Laser noch nicht einschalten.",
  "Place the beam splitter right after it. It splits the beam into two at 90°.":
    "Setze den Strahlteiler direkt dahinter. Er teilt den Strahl in zwei im 90°-Winkel.",
  "Add a mirror at each output of the beam splitter. Check that both mirrors sit at 90° to the beam (open the cube and turn the insert if not).":
    "Setze an jeden Ausgang des Strahlteilers einen Spiegel. Prüfe, dass beide Spiegel im 90°-Winkel zum Strahl stehen (sonst den Würfel öffnen und den Einsatz drehen).",
  "Put the screen on the fourth side of the beam splitter.":
    "Setze den Schirm an die vierte Seite des Strahlteilers.",
  "Switch the laser on. You will see two dots, one per mirror. Turn the screws of the kinematic mirror, slowly, until the dots lie exactly on top of each other.":
    "Schalte den Laser ein. Du siehst zwei Punkte, einen pro Spiegel. Drehe langsam an den Schrauben des kinematischen Spiegels, bis die Punkte genau übereinanderliegen.",
  "Add a lens in front of the beam splitter (or replace the screen by the camera). The overlapping spots turn into rings or stripes.":
    "Setze eine Linse vor den Strahlteiler (oder ersetze den Schirm durch die Kamera). Die überlagerten Flecken werden zu Ringen oder Streifen.",
  "Done. Touch the table or warm one arm with your hand and watch the fringes move. Count them with the Fringe trace tab.":
    "Fertig. Berühre den Tisch oder erwärme einen Arm mit der Hand und beobachte, wie die Streifen wandern. Zähle sie im Tab „Streifenverlauf“.",
  "Laser safety: never look into the beam or its reflections; keep it below eye level.":
    "Lasersicherheit: nie in den Strahl oder seine Reflexe schauen; den Strahl unter Augenhöhe halten.",
  "One screw at a time, small turns.": "Immer nur eine Schraube, kleine Drehungen.",
  "With the camera: few wide fringes = mirrors almost parallel. Tilt one mirror a little for straight, evenly spaced stripes.":
    "Mit der Kamera: wenige breite Streifen = Spiegel fast parallel. Einen Spiegel leicht kippen für gerade, gleichmäßige Streifen.",
  "Mach-Zehnder: the off-axis hologram setup": "Mach-Zehnder: der Aufbau für Off-Axis-Hologramme",
  "Two separate paths that meet again at a second beam splitter. One path carries the sample (object wave), the other is the reference. Meeting under a small angle they write straight fringes onto the camera; the sample bends them. One image then gives amplitude and phase.":
    "Zwei getrennte Wege, die sich an einem zweiten Strahlteiler wieder treffen. Ein Weg führt durch die Probe (Objektwelle), der andere ist die Referenz. Treffen sie sich unter einem kleinen Winkel, schreiben sie gerade Streifen auf die Kamera; die Probe verbiegt sie. Ein Bild liefert dann Amplitude und Phase.",
  "two beam splitter cubes": "zwei Strahlteilerwürfel",
  "two mirror cubes set to 45°, one kinematic": "zwei Spiegelwürfel auf 45°, einer kinematisch",
  "Raspberry Pi camera (or a screen to start)": "Raspberry-Pi-Kamera (oder zu Beginn ein Schirm)",
  "optional: polarizer to equalise the two arms": "optional: Polarisator, um beide Arme anzugleichen",
  "Place the fibre holder cube on the plate.": "Setze den Faserhalterwürfel auf die Platte.",
  "The first beam splitter divides the light into two paths.":
    "Der erste Strahlteiler teilt das Licht auf zwei Wege auf.",
  "Set both mirrors to 45° and place them so each path turns by 90° towards the far corner.":
    "Stelle beide Spiegel auf 45° und setze sie so, dass jeder Weg um 90° zur gegenüberliegenden Ecke abknickt.",
  "The second beam splitter brings both paths together. Put the screen behind it.":
    "Der zweite Strahlteiler führt beide Wege zusammen. Setze den Schirm dahinter.",
  "Turn the kinematic mirror until both spots overlap on the screen. Make both arms equally bright (block one, then the other; a polarizer helps) for the best contrast.":
    "Drehe am kinematischen Spiegel, bis sich beide Flecken auf dem Schirm überlagern. Mache beide Arme gleich hell (einen, dann den anderen abdecken; ein Polarisator hilft) für den besten Kontrast.",
  "Fringes appear. Replace the screen by the camera: now you can see fine stripes of a few pixels and align much faster.":
    "Streifen erscheinen. Ersetze den Schirm durch die Kamera: Jetzt siehst du feine Streifen von wenigen Pixeln und justierst viel schneller.",
  "Put a thin transparent sample into ONE arm. In the Live tab the spectrum shows two side peaks: click one (or Find sideband) to get amplitude and phase.":
    "Bringe eine dünne durchsichtige Probe in EINEN Arm. Im Live-Tab zeigt das Spektrum zwei Seitenpeaks: einen anklicken (oder „Seitenband finden“), um Amplitude und Phase zu erhalten.",
  "Aim for 3-5 pixels per fringe. Finer fringes alias, coarser ones push the side peaks into the centre.":
    "Ziel: 3–5 Pixel pro Streifen. Feinere Streifen erzeugen Aliasing, gröbere schieben die Seitenpeaks in die Mitte.",
  "Keep everything rigid: every cube on puzzle pieces, on a solid table.":
    "Alles steif halten: jeder Würfel auf Puzzleteilen, auf einem stabilen Tisch.",
  "The beam splitters are not polarisation-neutral - rotate the polarizer if the contrast is poor.":
    "Die Strahlteiler sind nicht polarisationsneutral – bei schlechtem Kontrast den Polarisator drehen.",

  // ---- Slide scanner app
  "Slide scanner": "Objektträger-Scanner",
  Tray: "Halter",
  Microscope: "Mikroskop",
  "Scanned slides": "Gescannte Objektträger",
  Ready: "Bereit",
  Prescan: "Vorscan",
  "Overview camera": "Übersichtskamera",
  "Finding sections": "Schnitte werden gesucht",
  "Focusing on slot {n}": "Fokussiert auf Platz {n}",
  Scanning: "Scan läuft",
  "The slide scanner does not answer.": "Der Objektträger-Scanner antwortet nicht.",
  "Finding the sections failed.": "Die Schnitte konnten nicht gefunden werden.",
  "Tick the slides in the tray first.": "Zuerst die eingelegten Objektträger anhaken.",
  "The overview camera picture failed.": "Das Bild der Übersichtskamera ist fehlgeschlagen.",
  "The prescan did not start.": "Der Vorscan ist nicht gestartet.",
  "The scan could not be planned.": "Der Scan konnte nicht geplant werden.",
  "The scan did not start.": "Der Scan ist nicht gestartet.",
  "The stage did not move.": "Der Tisch hat sich nicht bewegt.",
  "The autofocus failed.": "Der Autofokus ist fehlgeschlagen.",

  // slides and overview
  "Slides in the tray": "Objektträger im Halter",
  Overview: "Übersicht",
  "Take overview": "Übersicht aufnehmen",
  "Stop prescan": "Vorscan stoppen",
  "Working…": "Arbeitet …",
  "Find sections again": "Schnitte neu suchen",
  "With the overview camera {name} ({source}).": "Mit der Übersichtskamera {name} ({source}).",
  "A fast prescan with the {lens} objective: the stage sweeps the ticked slides.":
    "Ein schneller Vorscan mit dem Objektiv {lens}: Der Tisch fährt die angehakten Objektträger ab.",
  "Calibrate again": "Neu kalibrieren",
  "Calibrate the overview camera": "Übersichtskamera kalibrieren",
  "Camera light": "Kameralicht",
  "On, and all other lights off, while the overview camera takes pictures":
    "An, und alle anderen Lichter aus, solange die Übersichtskamera aufnimmt",
  "As set by hand": "Wie von Hand eingestellt",
  "Intensity of the overview light": "Intensität des Übersichtslichts",
  "Intensity ({min}–{max})": "Intensität ({min}–{max})",
  "The overview light was not changed.": "Das Übersichtslicht wurde nicht geändert.",
  "The white reference was taken in another light: calibrate the overview camera with the stage again.":
    "Die Weißreferenz wurde bei anderem Licht aufgenommen: Die Übersichtskamera erneut mit dem Tisch kalibrieren.",

  // one row per slide
  "Scan slot {n}": "Platz {n} scannen",
  "Slot {n}": "Platz {n}",
  "SLOT {n}": "PLATZ {n}",
  "Slide name": "Name des Objektträgers",
  "left out": "ausgelassen",
  "no area drawn yet": "noch kein Bereich gezeichnet",
  "take an overview": "Übersicht aufnehmen",
  "no tissue found": "kein Gewebe gefunden",
  "1 section": "1 Schnitt",
  "{n} sections": "{n} Schnitte",
  "Drive to this slide and show it live, with the light and exposure of the scan":
    "Fährt zu diesem Objektträger und zeigt ihn live, mit Licht und Belichtung des Scans",
  Focus: "Fokus",
  "Autofocus on this slide; the scan starts focusing at the Z it finds":
    "Autofokus auf diesem Objektträger; beim gefundenen Z beginnt der Scan zu fokussieren",
  "Focusing on this slide…": "Dieser Objektträger wird scharfgestellt …",
  "In focus at Z {z} µm: the scan starts focusing there.":
    "Scharf bei Z {z} µm: Dort beginnt der Scan zu fokussieren.",
  Forget: "Verwerfen",
  "What of slot {n} is scanned": "Was von Platz {n} gescannt wird",
  "Tissue found": "Gefundenes Gewebe",
  "Own areas only": "Nur eigene Bereiche",
  "Whole slide": "Ganzer Objektträger",

  // the map of the tray
  "All slides": "Alle Objektträger",
  "Show slot {n}": "Platz {n} zeigen",
  "Draw an area": "Bereich zeichnen",
  "Done drawing": "Fertig gezeichnet",
  "Drag over a slide to mark an area. × deletes a drawn one.":
    "Über einen Objektträger ziehen, um einen Bereich zu markieren. × löscht einen gezeichneten.",
  "Start on a slide to draw an area.": "Zum Zeichnen auf einem Objektträger beginnen.",
  "Delete area {name}": "Bereich {name} löschen",
  "Blue: will be scanned (click a section to leave it out or take it in again). Hatched: pen ink. Green ring: clear glass, to even out the brightness. Red: the objective. The wheel zooms.":
    "Blau: wird gescannt (ein Klick auf einen Schnitt lässt ihn aus oder nimmt ihn wieder auf). Schraffiert: Stift. Grüner Ring: klares Glas, um die Helligkeit auszugleichen. Rot: das Objektiv. Das Mausrad zoomt.",
  "Clear glass, to even out the brightness": "Klares Glas, um die Helligkeit auszugleichen",
  Fit: "Einpassen",
  "Zoom in": "Vergrößern",
  "Zoom out": "Verkleinern",

  // how it is scanned
  Light: "Licht",
  Intensity: "Intensität",
  Exposure: "Belichtung",
  "as in the live image": "wie im Livebild",
  "Empty: the exposure this objective was last used with":
    "Leer: die Belichtung, mit der dieses Objektiv zuletzt benutzt wurde",
  "Save to": "Speichern auf",
  "For all apps; also in the top bar, with a write speed test":
    "Für alle Apps; auch in der oberen Leiste, dort mit Test der Schreibgeschwindigkeit",
  "Internal storage": "Interner Speicher",
  "{size} free": "{size} frei",
  "The drive was not changed.": "Das Laufwerk wurde nicht gewechselt.",
  "This scan takes about {need}; only {free} are free there. Choose another drive or delete old scans.":
    "Dieser Scan braucht etwa {need}; dort sind nur {free} frei. Ein anderes Laufwerk wählen oder alte Scans löschen.",
  "How to scan": "Wie gescannt wird",
  Objective: "Objektiv",
  "Measured across each section": "Über jeden Schnitt gemessen",
  "One Z per slide (its Focus, else the current Z)": "Ein Z je Objektträger (sein Fokus, sonst das aktuelle Z)",
  Overlap: "Überlappung",
  Brightness: "Helligkeit",
  "Even out dark corners with a picture of clear glass; the colours stay natural":
    "Dunkle Ecken mit einem Bild von klarem Glas ausgleichen; die Farben bleiben natürlich",
  Files: "Dateien",
  "One stitched OME-TIFF next to the OME-Zarr": "Ein zusammengesetztes OME-TIFF neben dem OME-Zarr",
  "Fewer settings": "Weniger Einstellungen",
  "More settings: overlap, brightness, files, strobed scan":
    "Mehr Einstellungen: Überlappung, Helligkeit, Dateien, geblitzter Scan",
  "Strobed scan": "Geblitzter Scan",
  "The stage does not stop, a flash takes each picture":
    "Der Tisch hält nicht an, ein Blitz nimmt jedes Bild auf",
  "The length of the flash sets the brightness, not the exposure. Calibrate it with the objective of the scan:":
    "Die Länge des Blitzes bestimmt die Helligkeit, nicht die Belichtung. Mit dem Objektiv des Scans kalibrieren:",
  "Choose a light above: the scan has to flash it.": "Oben ein Licht wählen: Der Scan muss es blitzen lassen.",
  "Z-stacks, several channels or time series:": "Z-Stapel, mehrere Kanäle oder Zeitreihen:",
  "open these areas in Multi-dimensional acquisition":
    "diese Bereiche in „Mehrdimensionale Aufnahme“ öffnen",

  // the run
  "Tick the slides to scan (step 1).": "Die Objektträger anhaken, die gescannt werden sollen (Schritt 1).",
  "Take an overview (step 2): the tissue found is scanned.":
    "Eine Übersicht aufnehmen (Schritt 2): Das gefundene Gewebe wird gescannt.",
  'Nothing to scan on the ticked slides: draw an area, or choose "Whole slide".':
    "Auf den angehakten Objektträgern gibt es nichts zu scannen: einen Bereich zeichnen oder „Ganzer Objektträger“ wählen.",
  "Planning the scan…": "Der Scan wird geplant …",
  Scan: "Scan",
  "Scan 1 slide": "1 Objektträger scannen",
  "Scan {n} slides": "{n} Objektträger scannen",
  "Started: objective and focus": "Gestartet: Objektiv und Fokus",
  "Started: measuring the focus map": "Gestartet: Die Fokuskarte wird gemessen",
  Stopping: "Wird gestoppt",
  Fields: "Bildfelder",
  "{n} fields": "{n} Bildfelder",
  Images: "Bilder",
  Time: "Zeit",
  Size: "Größe",
  Elapsed: "Vergangen",
  Left: "Verbleibend",
  "Focus points": "Fokuspunkte",
  ok: "ok",
  failed: "fehlgeschlagen",
  "Your scan is finished": "Der Scan ist fertig",
  "See the image": "Bild ansehen",
  "See image {n}": "Bild {n} ansehen",
  "All scanned slides": "Alle gescannten Objektträger",
  "Loading…": "Lädt …",
  "Nothing scanned yet.": "Noch nichts gescannt.",
  running: "läuft",
  "evened brightness": "Helligkeit ausgeglichen",
  Folder: "Ordner",
  Open: "Öffnen",
  "No image in this run (yet).": "In diesem Lauf gibt es (noch) kein Bild.",

  // the live view of one slide
  "‹ Slides and settings": "‹ Messparameter",
  "Go to slot {n}": "Zu Platz {n} fahren",
  Where: "Wo",
  "Double-click the map, or the live image, to move there.":
    "Ein Doppelklick in die Karte oder das Livebild fährt dorthin.",
  "Light and exposure of the scan": "Licht und Belichtung des Scans",
  "Light on": "Licht an",
  Off: "Aus",
  "The light did not switch.": "Das Licht wurde nicht umgeschaltet.",
  "The exposure was not set.": "Die Belichtung wurde nicht gesetzt.",
  "Choose the light: the live image shows it as the scan will use it.":
    "Das Licht wählen: Das Livebild zeigt es so, wie der Scan es verwendet.",
  "Focus of this slide": "Fokus dieses Objektträgers",
  Autofocus: "Autofokus",
  "There is no slide under the objective.": "Unter dem Objektiv liegt kein Objektträger.",
  "Focus by hand first; the scan then starts focusing here on this slide":
    "Zuerst von Hand scharfstellen; auf diesem Objektträger beginnt der Scan dann hier zu fokussieren",
  "Keep the Z of now": "Aktuelles Z merken",
  "The turret did not move.": "Der Objektivwechsler hat sich nicht bewegt.",
  "Scans use {name}; the turret switches when the scan starts.":
    "Scans verwenden {name}; der Objektivwechsler schaltet beim Start des Scans um.",
  "Mark an area": "Bereich markieren",
  "Drive to one corner of the area, keep it, then to the opposite corner. On the Tray tab you can draw it.":
    "Zu einer Ecke des Bereichs fahren, sie merken, dann zur gegenüberliegenden. Im Tab „Halter“ lässt er sich zeichnen.",
  "First corner here": "Erste Ecke hier",
  "Opposite corner here": "Zweite Ecke hier",
  "First corner kept. Drive to the opposite corner of the area.":
    "Erste Ecke gemerkt. Nun zur gegenüberliegenden Ecke des Bereichs fahren.",
  "The first corner is not on a slide. Start again.":
    "Die erste Ecke liegt auf keinem Objektträger. Bitte neu beginnen.",
  "The opposite corner is not on the same slide. Drive into slot {n}.":
    "Die zweite Ecke liegt nicht auf demselben Objektträger. Bitte in Platz {n} fahren.",
  "Area added to slot {n}.": "Bereich in Platz {n} hinzugefügt.",
  Cancel: "Abbrechen",

  // calibrating the overview camera
  "No picture from the overview camera.": "Kein Bild von der Übersichtskamera.",
  "With the stage (recommended)": "Mit dem Tisch (empfohlen)",
  "The stage carries the loaded slides through the view over its whole X/Y range; Z stays. Also measures the light.":
    "Der Tisch fährt die eingelegten Objektträger über seinen ganzen X/Y-Bereich durch das Bild; Z bleibt. Dabei wird auch das Licht gemessen.",
  "Calibrate with the stage": "Mit dem Tisch kalibrieren",
  "Calibrated with the stage: {rms} µm rms.": "Mit dem Tisch kalibriert: {rms} µm rms.",
  "Or click in the picture": "Oder ins Bild klicken",
  "Slot {n}, top left corner": "Platz {n}, Ecke oben links",
  "Slot {n}, top right corner": "Platz {n}, Ecke oben rechts",
  "Slot {n}, bottom right corner": "Platz {n}, Ecke unten rechts",
  "Slot {n}, bottom left corner": "Platz {n}, Ecke unten links",
  "The red ring on the tray shows the corner of the slot pocket. Skip it when the camera does not see it.":
    "Der rote Ring auf dem Halter zeigt die Ecke der Aussparung. Überspringen, wenn die Kamera sie nicht sieht.",
  "All corners done.": "Alle Ecken erledigt.",
  Skip: "Überspringen",
  Undo: "Rückgängig",
  "New picture": "Neues Bild",
  "{n} of {m} corners clicked (4 needed)": "{n} von {m} Ecken angeklickt (4 nötig)",
  "Save calibration": "Kalibrierung speichern",
  "Saved: {n} points, {rms} µm rms.": "Gespeichert: {n} Punkte, {rms} µm rms.",
  "Calibration failed.": "Kalibrierung fehlgeschlagen.",

  // ---- Live View, navigation, App Manager
  Stage: "Tisch",
  Lens: "Objektiv",
  Camera: "Kamera",
  More: "Mehr",
  Macros: "Makros",
  "All axes · homing · absolute moves": "Alle Achsen · Referenzfahrt · absolute Fahrten",
  "Detector trigger": "Kamera-Trigger",
  "Saving…": "Speichert …",
  Snap: "Aufnehmen",
  "Detectors:": "Kameras:",
  "Hide Controls": "Bedienfelder ausblenden",
  "Show Controls": "Bedienfelder einblenden",
  Controls: "Bedienung",
  "Stage Control": "Tischsteuerung",
  "Axis View": "Achsen",
  Joystick: "Joystick",
  "Virtual Joystick": "Virtueller Joystick",
  Illumination: "Beleuchtung",
  "Laser power and enabled state are updated in real-time via WebSocket. Adjust laser intensity and observe the color change on the detector stream.":
    "Leistung und Ein/Aus der Lichtquellen werden laufend aktualisiert. Intensität verstellen und die Änderung im Livebild beobachten.",
  "Extended LED Matrix": "Erweiterte LED-Matrix",
  "Detector Trigger": "Kamera-Trigger",
  "Stop all axes": "Alle Achsen stoppen",
  "XY µm": "XY µm",
  "Tap to step. Hold an XY arrow to drive until you let go; holding Z repeats single steps.":
    "Tippen für einen Schritt. Einen XY-Pfeil halten fährt bis zum Loslassen; Z halten wiederholt Einzelschritte.",
  "POSITION CONTROL (µm) - Click to Edit Target": "POSITION (µm) – zum Ändern des Ziels klicken",
  "{axis}-AXIS": "{axis}-ACHSE",
  "{axis} Axis": "{axis}-Achse",
  "Home axis": "Referenzfahrt dieser Achse",
  HOME: "HOME",
  "Stop axis": "Achse stoppen",
  STOP: "STOPP",
  "Step Size:": "Schrittweite:",
  "Global Speed": "Geschwindigkeit",
  "Speeds between {speedWarnMin} and {speedWarnMax} may cause the motor to lose steps. Prefer ≤{speedWarnMin} or ≥{speedWarnMax}.":
    "Zwischen {speedWarnMin} und {speedWarnMax} kann der Motor Schritte verlieren. Besser ≤{speedWarnMin} oder ≥{speedWarnMax}.",
  "HOME ALL": "ALLE HOME",
  "STOP ALL": "ALLE STOPP",
  "XY Step Size": "Schrittweite XY",
  "Z Step Size": "Schrittweite Z",
  "Home X": "Home X",
  "Home Y": "Home Y",
  "Home Z": "Home Z",
  "Home All": "Alle Home",
  "🛑 EMERGENCY STOP": "🛑 NOT-STOPP",
  "Speed Multiplier": "Geschwindigkeitsfaktor",
  "X/Y Control": "X/Y-Steuerung",
  "A Axis": "A-Achse",
  "Speed: {aAxisSpeed}": "Geschwindigkeit: {aAxisSpeed}",
  "Z Axis (Focus)": "Z-Achse (Fokus)",
  "Speed: {zAxisSpeed}": "Geschwindigkeit: {zAxisSpeed}",
  "Current Speed": "Aktuelle Geschwindigkeit",
  "X Axis": "X-Achse",
  "Y Axis": "Y-Achse",
  "Z Axis": "Z-Achse",
  Moving: "Fährt",
  Instructions: "Anleitung",
  "X/Y: drag the joystick handle; let go to stop.": "X/Y: Joystick ziehen; Loslassen stoppt.",
  "Z and A: use the sliders; back to the centre (0) stops the axis.":
    "Z und A: Schieberegler benutzen; zurück zur Mitte (0) stoppt die Achse.",
  "Z: use the slider; back to the centre (0) stops the axis.":
    "Z: Schieberegler benutzen; zurück zur Mitte (0) stoppt die Achse.",
  "The further from the centre, the faster.": "Je weiter von der Mitte, desto schneller.",
  "Emergency stop halts all axes at once.": "Der Not-Stopp hält alle Achsen sofort an.",
  "The stage does not report its position.": "Der Tisch meldet seine Position nicht.",
  "Autofocus Mode": "Autofokus-Verfahren",
  "Z-Sweep (Scan)": "Z-Durchlauf (Scan)",
  "Hill Climbing": "Schrittweise zum Maximum",
  "Range Z": "Bereich Z",
  "Please enter a number greater than 0": "Bitte eine Zahl größer als 0 eingeben",
  "Resolution Z": "Schrittweite Z",
  "Initial Step (µm)": "Erster Schritt (µm)",
  "Min Step (µm)": "Kleinster Schritt (µm)",
  "Step Reduction": "Schrittverkleinerung",
  "Max Iterations": "Höchstzahl Durchläufe",
  "Advanced Parameters": "Erweiterte Einstellungen",
  "Live Focus Monitoring": "Fokuswert live anzeigen",
  "Update Period (s)": "Abstand der Messungen (s)",
  "Focus Method": "Fokusmaß",
  "LAPE (Laplacian)": "LAPE (Laplace)",
  "GLVA (Variance)": "GLVA (Varianz)",
  "JPEG (Compression)": "JPEG (Kompression)",
  "Crop Size (Monitoring)": "Ausschnitt (Live-Anzeige)",
  "Monitoring Active": "Anzeige läuft",
  "Start Monitoring": "Anzeige starten",
  "Current Focus Value ({liveMonitoringMethod})": "Aktueller Fokuswert ({liveMonitoringMethod})",
  "Last updated: {timestamp}": "Zuletzt aktualisiert: {timestamp}",
  "Focus Value": "Fokuswert",
  "Settle Time (s)": "Beruhigungszeit (s)",
  "Gaussian Blur Sigma": "Weichzeichnung (Sigma)",
  "Crop Size": "Ausschnitt",
  "Focus Algorithm": "Fokusmaß",
  "Static Offset": "Fester Versatz",
  "Debug Mode": "Debug-Modus",
  "Two-Stage Focus": "Zweistufig fokussieren",
  "Fine Scan Divisor": "Teiler für den Feinscan",
  "Fine scan: range÷{twoStageDivisor}, step÷{twoStageDivisor}":
    "Feinscan: Bereich÷{twoStageDivisor}, Schritt÷{twoStageDivisor}",
  "Current Z: {currentZ}": "Aktuelles Z: {currentZ}",
  "State: {backendState}": "Zustand: {backendState}",
  "Starting...": "Startet …",
  "Start Autofocus": "Autofokus starten",
  "Stopping...": "Stoppt …",
  "Stop Autofocus": "Autofokus stoppen",
  "Close Plot": "Kurve schließen",
  "Show Plot": "Kurve anzeigen",
  "Autofocus running...": "Autofokus läuft …",
  "Focus vs Contrast": "Kontrast über dem Fokus",
  "Focus Position": "Fokusposition",
  "Contrast Value": "Kontrast",
  "Could not read the objective and Z window": "Objektiv und Z-Bereich konnten nicht gelesen werden",
  "Find sample did not start": "Die Probensuche ist nicht gestartet",
  "Could not move Z to {z} µm": "Z konnte nicht auf {z} µm fahren",
  "Coarse Z sweep that finds the focus of a slide whose focus is unknown":
    "Grober Z-Durchlauf, der den Fokus findet, wenn er noch unbekannt ist",
  "Find sample": "Probe suchen",
  "Z sweeps upwards through the window in coarse steps and stops at the sharpest plane. +Z moves the objective towards the slide; Z never goes above \"To Z\".":
    "Z fährt in groben Schritten aufwärts durch den Bereich und hält an der schärfsten Ebene. +Z bewegt das Objektiv zum Objektträger hin; Z fährt nie über „Bis Z“ hinaus.",
  "From Z (µm)": "Von Z (µm)",
  "To Z (µm)": "Bis Z (µm)",
  ", stored focus {focusZ} µm": ", gespeicherter Fokus {focusZ} µm",
  ", no stored focus": ", kein gespeicherter Fokus",
  ", Z now {z} µm": ", Z jetzt {z} µm",
  "{n} steps, then a fine pass at the sharpest planes":
    "{n} Schritte, danach ein Feindurchlauf an den schärfsten Ebenen",
  "Too few steps: widen the window": "Zu wenige Schritte: Bereich vergrößern",
  "{light} on during the sweep": "{light} an während des Durchlaufs",
  "To Z is {zMax} µm above the default window. Make sure the objective cannot touch the slide there.":
    "„Bis Z“ liegt {zMax} µm über dem üblichen Bereich. Sicherstellen, dass das Objektiv den Objektträger dort nicht berühren kann.",
  "Sharpness over Z": "Schärfe über Z",
  "Z {z} µm · step {sweepDone} of {nSteps}": "Z {z} µm · Schritt {sweepDone} von {nSteps}",
  "Fine pass at Z {z} µm": "Feindurchlauf bei Z {z} µm",
  "Go to another plane:": "Zu einer anderen Ebene:",
  "Back to {bestZ}": "Zurück zu {bestZ}",
  Close: "Schließen",
  "Sweep again": "Erneut suchen",
  "TIFF (Default)": "TIFF (Standard)",
  JPG: "JPG",
  "MP4 (Default)": "MP4 (Standard)",
  "TIFF (every frame)": "TIFF (jedes Bild)",
  "ZARR (every frame)": "ZARR (jedes Bild)",
  "Stop the live stream": "Livebild anhalten",
  "Start the live stream": "Livebild starten",
  "Stop stream": "Livebild stoppen",
  "Start anyway": "Trotzdem starten",
  "Start stream": "Livebild starten",
  Histogram: "Histogramm",
  "Heat map of the sharpness across the field, with a guide through the FRAME's alignment screws (JPEG stream)":
    "Karte der Schärfe über das Bildfeld, mit Anleitung für die Justierschrauben des FRAME (JPEG-Stream)",
  Alignment: "Justierung",
  "All camera parameters (black level, trigger, cooling, …) and the live-stream format, compression and display range":
    "Alle Kameraparameter (Schwarzwert, Trigger, Kühlung, …) sowie Format, Kompression und Anzeigebereich des Livebilds",
  Settings: "Einstellungen",
  Capture: "Aufnahme",
  "Description (Snap & Recording)": "Beschreibung (Bild und Aufnahme)",
  "e.g., sample-001, z-stack-start": "z. B. probe-001, z-stapel-start",
  "Optional. Applies to both snapshots and recordings. Format: ISO8601_DetectorName_Description":
    "Freiwillig. Gilt für Einzelbilder und Aufnahmen. Dateiname: ISO8601_Kamera_Beschreibung",
  "Snap:": "Bild:",
  Format: "Format",
  "Capturing…": "Nimmt auf …",
  "Cancelling…": "Bricht ab …",
  "Download when finished": "Danach herunterladen",
  "Record:": "Aufnahme:",
  "Recording needs a running live stream": "Für die Aufnahme muss das Livebild laufen",
  "Stop the recording": "Aufnahme beenden",
  "Record a {clipSeconds} s clip and stop automatically": "{clipSeconds} s aufnehmen und automatisch stoppen",
  "Record until you press Stop": "Aufnehmen, bis Stopp gedrückt wird",
  "Recording {clipRemaining}s": "Aufnahme läuft, {clipRemaining} s",
  Record: "Aufnehmen",
  "Auto-stop (s)": "Stopp nach (s)",
  "0 = manual": "0 = von Hand",
  "Capturing… the camera is armed on demand; progress and Cancel are shown on the image above.":
    "Nimmt auf … Die Kamera wird bei Bedarf gestartet; Fortschritt und Abbrechen stehen oben im Bild.",
  "Long-exposure mode: exposure is {exposureMs} ms (> {longExposureThresholdMs} ms), so live streaming is off. Snap arms the camera, waits one full exposure and shows the frame above.":
    "Langzeitbelichtung: {exposureMs} ms (> {longExposureThresholdMs} ms), daher ist das Livebild aus. „Aufnehmen“ startet die Kamera, wartet eine ganze Belichtung und zeigt das Bild oben.",
  "Stream is off — Snap still arms the camera on demand and captures a single frame.":
    "Das Livebild ist aus. „Aufnehmen“ startet die Kamera trotzdem und nimmt ein einzelnes Bild auf.",
  "Open capture folder": "Ordner der Aufnahmen öffnen",
  "Open TIFF files with Fiji / ImageJ": "TIFF-Dateien mit Fiji / ImageJ öffnen",
  "The downloaded TIFF image has 16 bits. Most picture viewers show it black or washed out because they cannot scale 16-bit data.":
    "Das heruntergeladene TIFF-Bild hat 16 Bit. Die meisten Bildbetrachter zeigen es schwarz oder flau, weil sie 16-Bit-Daten nicht skalieren.",
  "Open it with": "Am besten öffnen mit",
  ", which scales brightness and contrast for you.": ": passt Helligkeit und Kontrast von selbst an.",
  "Got it": "Verstanden",
  "Stream settings could not be loaded from backend. Using fallback values.":
    "Die Stream-Einstellungen konnten nicht geladen werden. Es gelten Ersatzwerte.",
  "Failed to save per-detector stream settings.":
    "Die Stream-Einstellungen der Kamera konnten nicht gespeichert werden.",
  "Stream settings submitted successfully!": "Stream-Einstellungen übernommen.",
  "Stream settings submit failed: {error}": "Stream-Einstellungen nicht übernommen: {error}",
  "unknown error": "unbekannter Fehler",
  "Stream Controls": "Stream-Einstellungen",
  "Format: {formatLabel}": "Format: {formatLabel}",
  "Range: {rangeLabel}": "Bereich: {rangeLabel}",
  "Window: {minVal}–{maxVal}": "Fenster: {minVal}–{maxVal}",
  "Frame: {currentFrameId}": "Bild: {currentFrameId}",
  "Display Range": "Anzeigebereich",
  Info: "Info",
  "Display range (min/max)": "Anzeigebereich (min/max)",
  "Gamma: {gamma}": "Gamma: {gamma}",
  "Crop Region": "Ausschnitt",
  "Reset FOV": "Ganzes Bildfeld",
  "Crop Size:": "Ausschnitt:",
  "Full FOV": "Ganzes Bildfeld",
  "Crops quadratic region around center (applied before subsampling)":
    "Quadratischer Ausschnitt um die Bildmitte (vor der Verkleinerung)",
  "Stream Format": "Stream-Format",
  "Binary (16-bit) - High Quality": "Binär (16 Bit) – hohe Qualität",
  "JPEG (8-bit) - Legacy": "JPEG (8 Bit) – einfach",
  "MJPEG (HTTP) - Bypass Socket.IO": "MJPEG (HTTP) – ohne Socket.IO",
  "Current:": "Aktuell:",
  Binary: "Binär",
  Compression: "Kompression",
  Zstandard: "Zstandard",
  None: "Keine",
  "Compression Level: {level}": "Kompressionsstufe: {level}",
  "Subsampling: {factor}x": "Verkleinerung: {factor}x",
  "Throttle: {throttleMs}ms": "Mindestabstand: {throttleMs} ms",
  "JPEG Settings": "JPEG-Einstellungen",
  "JPEG mode provides 8-bit images. Quality setting affects compression ratio.":
    "JPEG liefert 8-Bit-Bilder. Die Qualität bestimmt, wie stark komprimiert wird.",
  "Quality: {quality}%": "Qualität: {quality} %",
  Low: "Niedrig",
  Medium: "Mittel",
  High: "Hoch",
  "Lower quality = smaller files, faster streaming":
    "Niedrigere Qualität = kleinere Bilder, schnelleres Livebild",
  "MJPEG Settings": "MJPEG-Einstellungen",
  "MJPEG streams directly over HTTP (no Socket.IO), so it bypasses the per-client msgpack/ack loop. Recommended on Windows where the Socket.IO transport is unreliable.":
    "MJPEG kommt direkt über HTTP (ohne Socket.IO). Empfohlen unter Windows, wo Socket.IO unzuverlässig ist.",
  "WebRTC Settings": "WebRTC-Einstellungen",
  "WebRTC mode provides real-time low-latency streaming with adaptive bitrate.":
    "WebRTC überträgt mit wenig Verzögerung und passt die Datenrate an.",
  "Max Width: {maxWidth}px": "Größte Breite: {maxWidth} px",
  "Higher resolution = better quality, more bandwidth": "Höhere Auflösung = besseres Bild, mehr Datenrate",
  "Subsampling: {subsamplingFactor}x": "Verkleinerung: {subsamplingFactor}x",
  "Frame interval: ~{throttleMs} FPS": "Bildrate: ~{throttleMs} Bilder/s",
  Submit: "Übernehmen",
  Reset: "Zurücksetzen",
  Performance: "Leistung",
  "No LZ4": "Kein LZ4",
  "Frame ID: {currentFrameId}": "Bildnummer: {currentFrameId}",
  Image: "Bild",
  "Resolution: {width}x{height}": "Auflösung: {width}x{height}",
  "Zoom: {scale}x": "Zoom: {scale}x",
  "Pan: X={translateX}, Y={translateY}": "Verschiebung: X={translateX}, Y={translateY}",
  Backend: "Backend",
  "Host: {ip}:{apiPort}/imswitch": "Host: {ip}:{apiPort}/imswitch",
  "Legacy:": "Altes Backend:",
  Yes: "Ja",
  No: "Nein",
  "Binary Support:": "Binär-Stream möglich:",
  "Quality: {quality} | FPS: {fps}": "Qualität: {quality} | FPS: {fps}",
  "Display range": "Anzeigebereich",
  "of {top}": "von {top}",
  "Presets saved in this browser only: the server did not answer.":
    "Voreinstellungen nur in diesem Browser gespeichert: Der Server hat nicht geantwortet.",
  "Please enter a name for the preset.": "Bitte einen Namen für die Voreinstellung eingeben.",
  "Saved preset \"{name}\".": "Voreinstellung „{name}“ gespeichert.",
  "Applied preset \"{name}\", but some illumination devices failed: {illuErrors}":
    "Voreinstellung „{name}“ übernommen, aber einige Lichtquellen haben nicht reagiert: {illuErrors}",
  "Applied preset \"{name}\".": "Voreinstellung „{name}“ übernommen.",
  "Failed to apply preset: {message}": "Voreinstellung nicht übernommen: {message}",
  "Updated preset \"{name}\".": "Voreinstellung „{name}“ geändert.",
  "Saved preset \"{name}\" (overwrote existing).": "Voreinstellung „{name}“ gespeichert (alte ersetzt).",
  "Preset ({presets} saved)": "Voreinstellung ({presets} gespeichert)",
  Preset: "Voreinstellung",
  "(none saved yet)": "(noch keine)",
  "Apply the selected preset": "Gewählte Voreinstellung übernehmen",
  Apply: "Übernehmen",
  "Edit the selected preset": "Gewählte Voreinstellung bearbeiten",
  "Delete the selected preset": "Gewählte Voreinstellung löschen",
  "Save objective, exposure, gain, illumination and stream settings as a preset (stored in this browser)":
    "Objektiv, Belichtung, Verstärkung, Licht und Stream-Einstellungen als Voreinstellung speichern (in diesem Browser)",
  "Save current": "Aktuelle speichern",
  "Save current settings as preset": "Aktuelle Einstellungen als Voreinstellung speichern",
  "Stored locally in your browser only. The following parameters will be saved:":
    "Wird nur in diesem Browser gespeichert, und zwar:",
  "Detector: {detector}": "Kamera: {detector}",
  "(none)": "(keine)",
  "Protocol: {imageFormat}": "Protokoll: {imageFormat}",
  "JPEG quality: {quality}": "JPEG-Qualität: {quality}",
  "JPEG subsample: ×{factor}": "JPEG-Verkleinerung: ×{factor}",
  "JPEG throttle: {throttleMs}ms": "JPEG-Mindestabstand: {throttleMs} ms",
  "Codec: {algorithm} L{level}": "Codec: {algorithm} L{level}",
  "Bin subsample: ×{factor}": "Binär-Verkleinerung: ×{factor}",
  "Bin throttle: {throttleMs}ms": "Binär-Mindestabstand: {throttleMs} ms",
  "WebRTC max-w: {maxWidth}": "WebRTC-Breite: {maxWidth}",
  "WebRTC subsample: ×{subsamplingFactor}": "WebRTC-Verkleinerung: ×{subsamplingFactor}",
  "WebRTC throttle: {throttleMs}ms": "WebRTC-Mindestabstand: {throttleMs} ms",
  "Objective: {objective}": "Objektiv: {objective}",
  "Snap: {snapFormat}": "Bild: {snapFormat}",
  "Rec: {recordFormat}": "Aufnahme: {recordFormat}",
  "exposure + gain (fetched on save)": "Belichtung + Verstärkung (beim Speichern gelesen)",
  "illumination (fetched on save)": "Beleuchtung (beim Speichern gelesen)",
  "Preset name": "Name der Voreinstellung",
  "e.g. Overview 4× JPEG": "z. B. Übersicht 4× JPEG",
  "Include in preset:": "Mit speichern:",
  "Streaming / protocol": "Stream / Protokoll",
  "Exposure + gain": "Belichtung + Verstärkung",
  "Also move Z to objective preset position on apply":
    "Beim Übernehmen auch Z auf die gespeicherte Position des Objektivs fahren",
  Save: "Speichern",
  "Edit preset": "Voreinstellung bearbeiten",
  "Re-fetch live exposure / gain / illumination from the hardware and overwrite the form below":
    "Belichtung, Verstärkung und Licht neu vom Gerät lesen und die Felder unten überschreiben",
  "Capture current": "Aktuelle Werte lesen",
  "Objective slot": "Objektivplatz",
  "Move Z to objective preset position on apply":
    "Beim Übernehmen Z auf die gespeicherte Position des Objektivs fahren",
  Lasers: "Lichtquellen",
  Power: "Leistung",
  On: "An",
  "Save As New": "Als neue speichern",
  "Overwrite existing preset?": "Vorhandene Voreinstellung ersetzen?",
  "A preset named \"{name}\" already exists. Saving as new will replace it. Continue?":
    "Eine Voreinstellung „{name}“ gibt es schon. Beim Speichern wird sie ersetzt. Fortfahren?",
  Overwrite: "Ersetzen",
  "Increment exposure": "Belichtung erhöhen",
  "Decrement exposure": "Belichtung verringern",
  "Manual: you set the exposure. Auto: the camera keeps adapting it. Auto once: one adjustment, then back to manual. Gain is never auto-adjusted here.":
    "Manuell: Belichtung von Hand. Automatisch: Die Kamera passt sie laufend an. Einmal: eine Anpassung, dann wieder manuell. Die Verstärkung bleibt immer unverändert.",
  Mode: "Modus",
  "Run a single auto-exposure pass and then return to manual mode.":
    "Belichtung einmal automatisch einstellen, danach wieder manuell.",
  "Auto once": "Einmal automatisch",
  "Combines neighbouring pixels: smaller, brighter and less noisy images at lower resolution.":
    "Fasst benachbarte Pixel zusammen: kleinere, hellere und rauschärmere Bilder mit geringerer Auflösung.",
  "White balance: {message}": "Weißabgleich: {message}",
  "Put clear glass (no tissue, no pen) under the objective, then click: the colours are measured once and kept, so clear glass comes out white. {now}":
    "Klares Glas (kein Gewebe, kein Stift) unter das Objektiv bringen, dann klicken: Die Farben werden einmal gemessen und behalten, klares Glas erscheint danach weiß. {now}",
  "More white balance": "Mehr zum Weißabgleich",
  "Reset (no correction)": "Zurücksetzen (keine Korrektur)",
  "read-only": "nur lesbar",
  True: "Ja",
  False: "Nein",
  "Press Enter or click outside to apply": "Eingabetaste oder Klick daneben übernimmt den Wert",
  "Could not load camera parameters: {message}": "Kameraparameter konnten nicht geladen werden: {message}",
  "Failed to set {name}: {error}": "{name} konnte nicht gesetzt werden: {error}",
  "Failed to set {name}: {message}": "{name} konnte nicht gesetzt werden: {message}",
  "Failed to set binning: {error}": "Binning konnte nicht gesetzt werden: {error}",
  "Failed to set binning: {message}": "Binning konnte nicht gesetzt werden: {message}",
  "Camera settings": "Kameraeinstellungen",
  "Reload from camera": "Neu von der Kamera laden",
  "Live stream": "Livebild",
  "Sensor {sensorWidth} × {sensorHeight}": "Sensor {sensorWidth} × {sensorHeight}",
  "Frame {currentWidth} × {currentHeight}": "Bild {currentWidth} × {currentHeight}",
  "Pixel {pixelSizeUm} µm": "Pixel {pixelSizeUm} µm",
  Mono: "Schwarzweiß",
  Connected: "Verbunden",
  "Not connected": "Nicht verbunden",
  "Mock camera": "Simulierte Kamera",
  "Hardware/digital binning. Higher binning gives a smaller, brighter and less noisy image.":
    "Binning in der Kamera. Mehr Binning gibt ein kleineres, helleres und rauschärmeres Bild.",
  "This detector does not expose any parameters.": "Diese Kamera hat keine einstellbaren Parameter.",
  "{n} frames lost by the camera link: crop the sensor or expose longer.":
    "{n} Bilder auf dem Weg von der Kamera verloren: Sensorausschnitt verkleinern oder länger belichten.",
  "{n} frames lost because the disk is too slow: record OME-TIFF, crop or use a faster drive.":
    "{n} Bilder verloren, weil das Laufwerk zu langsam ist: als OME-TIFF aufnehmen, Ausschnitt verkleinern oder ein schnelleres Laufwerk benutzen.",
  "This camera can only be polled, so frames can be missing.":
    "Diese Kamera wird nur abgefragt, daher können Bilder fehlen.",
  "The disk falls behind: the memory buffer is {n} % full.":
    "Das Laufwerk kommt nicht nach: Der Zwischenspeicher ist zu {n} % voll.",
  ON: "AN",
  OFF: "AUS",
  "Loading laser names…": "Lädt die Lichtquellen …",
  "Failed to set bus power: {message}": "Die Busspannung konnte nicht geschaltet werden: {message}",
  "CAN Power": "CAN-Spannung",
  "E-stop": "Not-Aus",
  "Bus unavailable": "Bus nicht erreichbar",
  "Could not read Z: {message}": "Z konnte nicht gelesen werden: {message}",
  "In beam:": "Im Strahlengang:",
  "switching…": "wechselt …",
  unknown: "unbekannt",
  "Store the current Z as the focus of the objective in the beam. Do it for both objectives on the same spot of one slide.":
    "Das aktuelle Z als Fokus des Objektivs im Strahlengang speichern. Für beide Objektive an derselben Stelle eines Objektträgers machen.",
  "Store focus": "Fokus speichern",
  "Stored foci {focusPosition} / {focusPositionB} µm (difference {focusDiff} µm)":
    "Gespeicherte Fokusse {focusPosition} / {focusPositionB} µm (Differenz {focusDiff} µm)",
  "No focus stored for one of the objectives": "Für ein Objektiv ist kein Fokus gespeichert",
  "Not configured": "Nicht eingerichtet",
  "Switching…": "Wechselt …",
  "In beam": "Im Strahlengang",
  "{pixelSize} µm/px · tap to switch": "{pixelSize} µm/px · zum Wechseln tippen",
  "Tap to switch": "Zum Wechseln tippen",
  "Keep focus (Z leveling)": "Fokus halten (Z ausgleichen)",
  "moves Z, and the positions, by the focus difference":
    "verschiebt Z und die Positionen um die Fokusdifferenz",
  "Z stays where it is": "Z bleibt, wo es ist",
  "This slot is not configured yet — set its name and magnification first.":
    "Dieser Platz ist noch nicht eingerichtet: zuerst Name und Vergrößerung eintragen.",
  "This objective is already in the beam.": "Dieses Objektiv ist schon im Strahlengang.",
  "Objective switched, but some illumination values could not be restored: {errors}":
    "Objektiv gewechselt, aber einige Lichtwerte konnten nicht wiederhergestellt werden: {errors}",
  "Objective switch timed out. Check the hardware connection and try again.":
    "Der Objektivwechsel hat zu lange gedauert. Verbindung zum Gerät prüfen und erneut versuchen.",
  "Objective switch failed: {e}": "Objektivwechsel fehlgeschlagen: {e}",
  "Move {axis} failed: {e}": "Fahrt von {axis} fehlgeschlagen: {e}",
  "Position stored": "Position gespeichert",
  "Could not store the position: {e}": "Die Position konnte nicht gespeichert werden: {e}",
  "Turret homing started": "Referenzfahrt des Objektivwechslers gestartet",
  "Homing failed: {e}": "Referenzfahrt fehlgeschlagen: {e}",
  "Switch speed set to {speed}": "Wechselgeschwindigkeit: {speed}",
  "Could not set the switch speed: {e}": "Die Wechselgeschwindigkeit konnte nicht gesetzt werden: {e}",
  "Trigger Type": "Triggerart",
  "Acquire Frame": "Bild aufnehmen",
  "Hide controls": "Knöpfe ausblenden",
  "Show controls": "Knöpfe einblenden",
  "LIVE • {fps} FPS": "LIVE • {fps} Bilder/s",
  LIVE: "LIVE",
  "Exposure is {exposureMs} ms (> {longExposureThresholdMs} ms). Live streaming is disabled at this exposure — use Snap to capture single frames.":
    "Die Belichtung beträgt {exposureMs} ms (> {longExposureThresholdMs} ms). Dabei gibt es kein Livebild; „Aufnehmen“ macht Einzelbilder.",
  "LONG EXPOSURE • {exposureMs} s": "LANGZEITBELICHTUNG • {exposureMs} s",
  PAUSED: "ANGEHALTEN",
  "Last captured frame": "Zuletzt aufgenommenes Bild",
  SNAPSHOT: "EINZELBILD",
  "Zoom {zoomPercent}%": "Zoom {zoomPercent} %",
  "Reset view": "Ansicht zurücksetzen",
  "Loading image...": "Lädt das Bild …",
  "Connection failed": "Verbindung fehlgeschlagen",
  "Connecting to WebRTC stream...": "Verbindet mit dem WebRTC-Stream …",
  "Packets: {packetsReceived} (Lost: {packetsLost})": "Pakete: {packetsReceived} (verloren: {packetsLost})",
  "Frames: {framesDecoded}": "Bilder: {framesDecoded}",
  "Data: {bytesReceived} MB": "Daten: {bytesReceived} MB",
  "● LIVE (WebRTC)": "● LIVE (WebRTC)",
  "MJPEG stream not active": "MJPEG-Stream nicht aktiv",
  "MJPEG live stream": "MJPEG-Livebild",
  "XY step size": "Schrittweite XY",
  "Z step size": "Schrittweite Z",
  "Waiting for histogram data...": "Wartet auf Histogrammdaten …",
  "x: {n} bins": "x: {n} Klassen",
  "y: {n} values": "y: {n} Werte",
  "1 · Sample holder": "1 · Probenhalter",
  "Put the calibration grid (or any flat, structured sample) in the holder and focus on the centre. Turn the holder's three screws until the map is even.":
    "Das Kalibriergitter (oder eine andere flache, strukturierte Probe) in den Halter legen und auf die Mitte fokussieren. Die drei Schrauben des Halters drehen, bis die Karte gleichmäßig ist.",
  "2 · Objective": "2 · Objektiv",
  "Refocus on the centre. Turn the objective's three screws until the map is even.":
    "Neu auf die Mitte fokussieren. Die drei Schrauben des Objektivs drehen, bis die Karte gleichmäßig ist.",
  "3 · Objective mount": "3 · Objektivhalterung",
  "Refocus on the centre. Turn the mount's three screws; finish when the balance stays within ±0.1.":
    "Neu auf die Mitte fokussieren. Die drei Schrauben der Halterung drehen; fertig, wenn die Balance innerhalb von ±0,1 bleibt.",
  even: "gleichmäßig",
  "{side} sharper ({value})": "{side} schärfer ({value})",
  left: "links",
  right: "rechts",
  top: "oben",
  bottom: "unten",
  "Alignment · sharpness across the field": "Justierung · Schärfe über das Bildfeld",
  "Needs the JPEG stream (Settings → Live stream).": "Braucht den JPEG-Stream (Einstellungen → Livebild).",
  "Waiting for frames…": "Wartet auf Bilder …",
  "Left/right:": "Links/rechts:",
  "Top/bottom:": "Oben/unten:",
  Back: "Zurück",
  Next: "Weiter",
  Done: "Fertig",
  "Brightness (white) — {percent}%": "Helligkeit (weiß): {percent} %",
  "Drives all three channels together for neutral white illumination. Use the individual R/G/B sliders below to tint the illumination.":
    "Steuert alle drei Kanäle zusammen für neutrales Weiß. Mit den Reglern R/G/B darunter lässt sich das Licht färben.",
  "RGB Intensity (0–{ledFullScale})": "RGB-Intensität (0–{ledFullScale})",
  "Above {overheatFraction}% of full power ({overheatThreshold}/{ledFullScale}) the LED matrix automatically switches off after 60 s to prevent overheating. Lower the intensity for continuous illumination.":
    "Über {overheatFraction} % der vollen Leistung ({overheatThreshold}/{ledFullScale}) schaltet die LED-Matrix nach 60 s ab, damit sie nicht überhitzt. Für Dauerlicht die Intensität verringern.",
  Halves: "Hälften",
  Ring: "Ring",
  Circle: "Kreis",
  All: "Alle",
  Direction: "Richtung",
  Top: "Oben",
  Bottom: "Unten",
  "Left:": "Links:",
  "Right:": "Rechts:",
  "Set Halves": "Hälften einschalten",
  "Ring Radius": "Ringradius",
  "Set Ring": "Ring einschalten",
  "Circle Radius": "Kreisradius",
  "Set Circle": "Kreis einschalten",
  State: "Zustand",
  "Set All": "Alle setzen",
  "LED Matrix Controller": "LED-Matrix",
  "Manual stage moves are off: {reasons}. Pause or stop it to move by hand.":
    "Handfahrten sind gesperrt: {reasons}. Zum Fahren von Hand anhalten oder stoppen.",
  "Travel limits:": "Fahrbereich:",
  "Restart ImSwitch? Running scans and recordings stop; the page reconnects after about a minute.":
    "ImSwitch neu starten? Laufende Scans und Aufnahmen werden beendet; die Seite verbindet sich nach etwa einer Minute wieder.",
  "Restarting…": "Startet neu …",
  "Restart ImSwitch": "ImSwitch neu starten",
  " Recordings, saved snaps and jobs that take images are refused until then.":
    " Bis dahin werden Aufnahmen, Einzelbilder und Aufgaben mit Bildern abgelehnt.",
  "Emergency stop pressed": "Not-Aus gedrückt",
  "Bus power is off: motors, lights and lasers have no power, and the stage positions are lost.":
    "Die Busspannung ist aus: Motoren, Lichter und Laser haben keinen Strom, und die Tischpositionen sind verloren.",
  "To continue: release the button, switch the bus power on if it stays off, then home the stage.":
    "So geht es weiter: Knopf lösen, Busspannung einschalten, falls sie aus bleibt, dann eine Referenzfahrt machen.",
  Essentials: "Grundlagen",
  "Essential microscopy components": "Grundfunktionen des Mikroskops",
  "Live View": "Livebild",
  "Live View - Main microscopy control": "Livebild – Hauptbedienung des Mikroskops",
  "File Manager": "Dateien",
  "File Manager - Microscopy data management": "Dateien – Aufnahmen verwalten",
  "App Manager": "App-Manager",
  "App Manager - Customize your workspace": "App-Manager – Seitenmenü zusammenstellen",
  Apps: "Apps",
  "Microscopy Applications": "Mikroskopie-Anwendungen",
  Calibration: "Kalibrierung",
  "Hardware calibration and alignment tools": "Kalibrieren und Justieren",
  Coding: "Programmieren",
  "Development and debugging tools": "Entwickeln und Fehler suchen",
  System: "System",
  "System configuration and utilities": "Systemeinstellungen und Werkzeuge",
  "Close sidebar": "Seitenmenü einklappen",
  "Open sidebar": "Seitenmenü ausklappen",
  "Restart the software only": "Nur die Software neu starten",
  "Restart ImSwitch?": "ImSwitch neu starten?",
  "The software restarts; running scans and recordings stop. The page reconnects after about a minute.":
    "Die Software startet neu; laufende Scans und Aufnahmen werden beendet. Die Seite verbindet sich nach etwa einer Minute wieder.",
  "Restart computer": "Rechner neu starten",
  "Reboot the microscope's computer": "Den Rechner des Mikroskops neu starten",
  "Restart the computer?": "Rechner neu starten?",
  "Motors stop and lights go off, then the computer reboots. Everyone connected loses the microscope for a few minutes.":
    "Motoren halten an, Lichter gehen aus, dann startet der Rechner neu. Alle Verbundenen verlieren das Mikroskop für einige Minuten.",
  "Shut down": "Ausschalten",
  "Power off safely before unplugging": "Sicher ausschalten, bevor der Stecker gezogen wird",
  "Shut down the microscope's computer?": "Rechner des Mikroskops ausschalten?",
  "Motors stop and lights go off, then the computer powers off. Wait until its light stops blinking before you unplug it. To start it again, power-cycle it.":
    "Motoren halten an, Lichter gehen aus, dann schaltet der Rechner ab. Den Stecker erst ziehen, wenn sein Licht nicht mehr blinkt. Zum Wiedereinschalten kurz vom Strom trennen.",
  "Not possible here: {message}": "Hier nicht möglich: {message}",
  started: "gestartet",
  "request sent": "Anfrage gesendet",
  "Settings & Configuration (🔧 Developer Mode)": "Einstellungen (🔧 Entwicklermodus)",
  "Settings & Configuration": "Einstellungen",
  "settings menu": "Einstellungsmenü",
  "ImSwitch Backend": "ImSwitch-Backend",
  "API Connected": "API verbunden",
  "Connection Failed": "Verbindung fehlgeschlagen",
  "Not Configured": "Nicht eingerichtet",
  "Click \"Backend Connection\" to configure": "Zum Einrichten auf „System & Verbindung“ klicken",
  "Disk usage unavailable": "Speicherbelegung nicht verfügbar",
  "Disk usage loading...": "Lädt die Speicherbelegung …",
  "System & connection": "System & Verbindung",
  "Connection, setup file, firmware, WiFi, logs": "Verbindung, Setup-Datei, Firmware, WLAN, Protokolle",
  "Connection failed - check settings": "Verbindung fehlgeschlagen – Einstellungen prüfen",
  "Setup required": "Einrichtung nötig",
  "Motor Settings": "Motoreinstellungen",
  "Stepsize, homing, TMC config (Developer Mode)": "Schrittweite, Referenzfahrt, TMC (Entwicklermodus)",
  "Stepsize, homing, TMC config": "Schrittweite, Referenzfahrt, TMC",
  "Requires backend connection": "Braucht die Verbindung zum Backend",
  "Laser Settings": "Lasereinstellungen",
  "PWM max value, resolution, frequency": "PWM: Höchstwert, Auflösung, Frequenz",
  "Developer Mode": "Entwicklermodus",
  "Click to deactivate (🔧 Active)": "Zum Ausschalten klicken (🔧 aktiv)",
  "Start Intro Tour": "Einführung starten",
  "Replay the guided first-run tour": "Den Rundgang vom ersten Start noch einmal zeigen",
  "Desktop App": "Desktop-App",
  "Install and uninstall PWA app": "PWA installieren und entfernen",
  "About ImSwitch": "Über ImSwitch",
  "Version & information": "Version & Informationen",
  "Pages not translated yet stay in English": "Noch nicht übersetzte Seiten bleiben englisch",
  on: "an",
  off: "aus",
  "Writing for 10 s…": "Schreibt 10 s lang …",
  "Test write speed": "Schreibgeschwindigkeit testen",
  "{writeMBs} MB/s: a camera image ({imageMB} MB) takes {imageS} s, the slowest {slowestImageS} s":
    "{writeMBs} MB/s: Ein Kamerabild ({imageMB} MB) dauert {imageS} s, das langsamste {slowestImageS} s",
  ACTIVE: "AKTIV",
  "Switching...": "Wechselt …",
  SELECT: "WÄHLEN",
  "Switched to internal storage": "Speichert jetzt auf dem internen Speicher",
  "Switched to external storage": "Speichert jetzt auf dem externen Laufwerk",
  "Failed to switch drive: {err}": "Laufwerk nicht gewechselt: {err}",
  "Speed test: {err}": "Geschwindigkeitstest: {err}",
  "New drive detected: {label}": "Neues Laufwerk erkannt: {label}",
  "Storage usage {levelText} on {storageLabel} ({usageText} used).":
    "Speicherbelegung {levelText} auf {storageLabel} ({usageText} belegt).",
  "Storage Management (Backend not connected)": "Speicher (Backend nicht verbunden)",
  "Storage Management": "Speicher",
  "Select Storage": "Speicherort wählen",
  "FileManager Base Directory": "Ordner der Aufnahmen",
  "Not set": "Nicht gesetzt",
  "Free: {free}": "Frei: {free}",
  "Total: {total}": "Gesamt: {total}",
  "Before removing a drive:": "Vor dem Abziehen eines Laufwerks:",
  "Unmount it in the Admin Panel first": "Zuerst in der Verwaltung auswerfen",
  "Open Panel": "Verwaltung öffnen",
  "Internal Storage": "Interner Speicher",
  "External Drives ({externalDrives})": "Externe Laufwerke ({externalDrives})",
  "No external drives detected.": "Kein externes Laufwerk gefunden.",
  "All Apps": "Alle Apps",
  "All available applications": "Alle verfügbaren Apps",
  "Core microscopy components (always enabled)": "Grundfunktionen (immer im Menü)",
  Applications: "Anwendungen",
  "Microscopy applications and tools": "Mikroskopie-Anwendungen und Werkzeuge",
  "Keywords:": "Stichwörter:",
  "Always in the side menu": "Immer im Seitenmenü",
  "Show in the side menu": "Im Seitenmenü anzeigen",
  "Launch {name}": "{name} öffnen",
  "Customize Your Workspace": "Seitenmenü zusammenstellen",
  "Only apps that work with this microscope are listed": "Nur Apps, die mit diesem Mikroskop funktionieren",
  "{enabledAvailableCount} of {availableApps} apps in the side menu":
    "{enabledAvailableCount} von {availableApps} Apps im Seitenmenü",
  "Reset to defaults": "Auf Standard zurücksetzen",
  "Click an app to open it: it then stays in the side menu on the left. Clear its checkbox to take it out again.":
    "Eine App anklicken, um sie zu öffnen: Sie bleibt dann links im Seitenmenü. Häkchen entfernen nimmt sie wieder heraus.",
  "Search apps by name, description, or keywords...": "Apps nach Name, Beschreibung oder Stichwort suchen …",
  "Show all": "Alle anzeigen",
  "Hide all": "Alle ausblenden",
  "No apps found": "Keine App gefunden",
  "Try adjusting your search terms": "Anderen Suchbegriff probieren",
  "No apps available in this category": "In dieser Gruppe gibt es keine Apps",
  "Flash width": "Blitzdauer",
  "How long the LED is on per frame. Sets brightness and motion blur.":
    "Wie lange die LED pro Bild leuchtet. Bestimmt Helligkeit und Bewegungsunschärfe.",
  "Flash delay": "Blitzverzögerung",
  "From camera trigger to flash. Empty: near the end of the window.":
    "Vom Kamera-Trigger bis zum Blitz. Leer: nahe dem Ende des Fensters.",
  "Exposure window": "Belichtungsfenster",
  "Camera exposure during strobed sweeps. Must be longer than the sensor readout plus the flash, or no delay lights every row; calibration lengthens it when needed.":
    "Belichtung der Kamera beim geblitzten Durchlauf. Muss länger sein als das Auslesen des Sensors plus Blitz, sonst wird nie jede Zeile beleuchtet; die Kalibrierung verlängert es bei Bedarf.",
  "Shortest frame period": "Kürzester Bildabstand",
  "Set by calibration when the camera skips triggers. Empty: the camera's own frame period at this window (exposure + readout), or window + 1 ms. The prescan slows down to one field per frame.":
    "Setzt die Kalibrierung, wenn die Kamera Trigger auslässt. Leer: der eigene Bildabstand der Kamera bei diesem Fenster (Belichtung + Auslesen) oder Fenster + 1 ms. Der Vorscan wird so langsam, dass pro Bild ein Bildfeld entsteht.",
  "Trigger pulse": "Triggerpuls",
  "Width of the camera trigger pulse.": "Dauer des Kamera-Triggers.",
  "Target brightness": "Zielhelligkeit",
  "Calibration adjusts the flash width until a lit frame averages this much of full scale.":
    "Die Kalibrierung stellt die Blitzdauer so ein, dass ein beleuchtetes Bild im Mittel diesen Anteil des Vollausschlags erreicht.",
  "Calibration failed": "Kalibrierung fehlgeschlagen",
  "Flash delay {delay}": "Blitzverzögerung {delay}",
  "(all rows lit from {from} to {to})": "(alle Zeilen beleuchtet von {from} bis {to})",
  "Flash width {widthFromUs} → {widthUs} µs, brightness {level} %":
    "Blitzdauer {widthFromUs} → {widthUs} µs, Helligkeit {level} %",
  "Exposure window {from} → {to}": "Belichtungsfenster {from} → {to}",
  "(sensor readout ≈ {readout})": "(Auslesen des Sensors ≈ {readout})",
  "Could not load the strobe settings": "Die Blitzeinstellungen konnten nicht geladen werden",
  "Could not save the strobe settings": "Die Blitzeinstellungen konnten nicht gespeichert werden",
  "Strobe timing and calibration": "Blitz: Zeiten und Kalibrierung",
  "Strobe timing": "Blitzzeiten",
  "The computer triggers the camera": "Der Computer löst die Kamera aus",
  "Trigger cable missing: the board's trigger does not reach the camera. Connect the cable, or let the computer trigger the camera (strobe settings).":
    "Trigger-Kabel fehlt: Das Signal der Platine erreicht die Kamera nicht. Kabel anschließen oder den Computer die Kamera auslösen lassen (Blitz-Einstellungen).",
  "Trigger by the computer": "Computer auslösen lassen",
  "The computer triggers the camera now. Start the prescan again.":
    "Jetzt löst der Computer die Kamera aus. Prescan neu starten.",
  "For a camera without a trigger cable. The board still times the flash, so the frames are just as sharp; the prescan is a little slower.":
    "Für eine Kamera ohne Trigger-Kabel. Den Blitz steuert weiterhin das Board, die Bilder sind also genauso scharf; der Vorscan ist etwas langsamer.",
  auto: "auto",
  "Adjust flash width to target brightness": "Blitzdauer an die Zielhelligkeit anpassen",
  "The stage stays still. Finds the delay at which one flash lights every sensor row, sets the flash width, then checks that each trigger gives one evenly lit frame at the prescan's frame rate. Results are saved.":
    "Der Tisch bleibt stehen. Sucht die Verzögerung, bei der ein Blitz alle Sensorzeilen beleuchtet, stellt die Blitzdauer ein und prüft dann, dass jeder Trigger bei der Bildrate des Vorscans ein gleichmäßig beleuchtetes Bild liefert. Die Werte werden gespeichert.",
  "Calibrating…": "Kalibriert …",
  Calibrate: "Kalibrieren",
  "Skip to {group}": "Weiter zu: {group}",
  Connection: "Verbindung",
  "ImSwitch & host": "ImSwitch & Rechner",
  "Setup file": "Setup-Datei",
  "Board & firmware": "Platinen & Firmware",
  WiFi: "WLAN",
  "Lab automation": "Laborautomation",
  "LED panel": "LED-Anzeige",
  Logs: "Protokolle",
  Confirm: "Bestätigen",
  "Homing did not start.": "Die Referenzfahrt ist nicht gestartet.",
  "Homing was not stopped.": "Die Referenzfahrt wurde nicht gestoppt.",
  "Home the stage?": "Referenzfahrt machen?",
  "The stage was not homed since its motor boards started, so its positions may be wrong. Z goes to its end first, then X and Y. Make sure that nothing is in the way.":
    "Seit dem Start der Motorplatinen gab es keine Referenzfahrt, die Tischpositionen können also falsch sein. Erst fährt Z an sein Ende, dann X und Y. Sicherstellen, dass nichts im Weg ist.",
  Details: "Einzelheiten",
  "Continue without homing": "Ohne Referenzfahrt weiter",
  "Home now": "Jetzt fahren",
  "How it works": "So geht es",
  Explanation: "Erklärung",
  "Name of your macro": "Name des Makros",
  "A macro with this name exists. Replace it?": "Ein Makro mit diesem Namen gibt es schon. Ersetzen?",
  "Saved. Adapt its steps in the Aufgaben app.":
    "Gespeichert. Die Schritte lassen sich in der App „Aufgaben“ anpassen.",
  "From template": "Aus Vorlage",
  "Run anyway?": "Trotzdem ausführen?",
  "No macros yet. Start from a template, or in Aufgaben switch on \"Macro button in Live View\" in a job's Job tab and save it; it shows here as a button.":
    "Noch keine Makros. Mit einer Vorlage beginnen, oder in „Aufgaben“ beim gewünschten Ablauf „Macro button in Live View“ einschalten und speichern; er erscheint dann hier als Knopf.",
  Parameters: "Parameter",
  Run: "Ausführen",
  "cURL / Python": "cURL / Python",

  // ---- App names and descriptions (constants/appRegistry.js)
  "Main microscopy interface for real-time imaging, intensity controls, and stage movement. Essential for all microscopy operations.":
    "Hauptbedienung des Mikroskops: Livebild, Licht und Tisch.",
  "Browse, organize, and manage microscopy data files. Upload, download, and preview images and experimental data.":
    "Aufnahmen ansehen, ordnen, hoch- und herunterladen.",
  "Customize your workspace by enabling or disabling apps in the navigation drawer. Tailor ImSwitch to your specific workflow needs.":
    "Auswählen, welche Apps im Seitenmenü stehen.",
  Aufgaben: "Aufgaben",
  "Build acquisition jobs from steps (loops over positions, wells, grids and time, captures, autofocus, conditions, questions), validate them and follow the run. Writes OME-Zarr and OME-TIFF.":
    "Aufnahmen aus Schritten zusammenbauen (Schleifen über Positionen, Wells, Raster und Zeit, Bilder, Autofokus, Bedingungen, Fragen), prüfen und den Ablauf verfolgen. Schreibt OME-Zarr und OME-TIFF.",
  MMCore: "MMCore",
  "Micro-Manager (pymmcore) parameter editor and long-exposure snap-to-disk. Use for Andor and other MM-supported cameras when you need single multi-minute exposures.":
    "Parameter von Micro-Manager (pymmcore) und Langzeitbelichtung direkt auf die Platte. Für Andor- und andere von Micro-Manager unterstützte Kameras, wenn einzelne Bilder Minuten dauern.",
  "Multi-dimensional acquisition": "Mehrdimensionale Aufnahme",
  "Plan XYZ, time and channel acquisitions on well plates, slides and samples: pick wells or positions, tile, z-stack and run. Also the histology slide scanner: detect tissue, prescan, scan whole slides.":
    "Aufnahmen über XYZ, Zeit und Kanäle auf Wellplatten, Objektträgern und Proben planen: Wells oder Positionen wählen, kacheln, Z-Stapel, starten. Auch für Histologie: Gewebe finden, Vorscan, ganze Objektträger scannen.",
  "Galvo Scanner": "Galvo-Scanner",
  "High-speed laser scanning control using galvo mirrors. Configure scan patterns and parameters for advanced imaging techniques.":
    "Schnelles Laserscannen mit Galvospiegeln: Scanmuster und Parameter einstellen.",
  "SLM / DMD": "SLM / DMD",
  "Spatial light modulator or DMD on an external display conjugate to the sample: static patterns, light where you draw on the camera image, camera-display calibration and pattern sequences synchronised with the camera.":
    "Lichtmodulator (SLM) oder DMD an einem externen Bildschirmausgang: feste Muster, Licht genau dort, wo im Kamerabild gezeichnet wird, Abgleich von Kamera und Anzeige, Musterfolgen im Takt der Kamera.",
  "DMD 3D Print": "DMD-3D-Druck",
  "Micro 3D printing with the DMD: an STL part on the print field (DMD field and camera image in µm), scaled to the field, sliced and exposed layer by layer while Z steps, with the layer shown on the live camera image.":
    "Mikro-3D-Druck mit dem DMD: ein STL-Teil auf dem Druckfeld platzieren, skalieren, in Schichten zerlegen und Schicht für Schicht belichten, während Z weiterfährt. Die Schicht erscheint im Livebild.",
  "STORM / SMLM": "STORM / SMLM",
  "Single-molecule localization: records every camera frame at full speed and localizes blinking molecules meanwhile, with a live super-resolved image, density and precision, and webSMLM as a cross-check.":
    "Einzelmolekül-Lokalisierung: nimmt jedes Kamerabild in voller Geschwindigkeit auf und lokalisiert dabei blinkende Moleküle, mit laufendem hochaufgelöstem Bild, Dichte und Genauigkeit; webSMLM zum Vergleich.",
  Arkitekt: "Arkitekt",
  "Bind this microscope to an Arkitekt server (cloud or a local one, e.g. on a NAS) so notebooks, apps and workflows can drive it. Shows the login, what is offered, remote calls and the images sent.":
    "Dieses Mikroskop mit einem Arkitekt-Server verbinden (Cloud oder lokal, z. B. auf einem NAS), damit Notebooks, Apps und Abläufe es steuern können. Zeigt Anmeldung, Angebot, Aufrufe von außen und gesendete Bilder.",
  "Stage Map": "Tischkarte",
  "Google-Maps-style live sample map (like MicroMagellan): tiles are captured wherever the stage stops and stitched into a growing multi-channel overview. Export as stitched OME-TIFF.":
    "Karte der Probe zum Verschieben und Zoomen: Wo der Tisch anhält, entsteht eine Kachel, und die Übersicht wächst mit jedem Kanal. Ausgabe als zusammengesetztes OME-TIFF.",
  "Slide Scanner": "Objektträger-Scanner",
  "Histology slides, tray first: take an overview (overview camera or fast prescan), check the tissue sections found, scan them; live view and navigation in the Microscope tab.":
    "Histologie, ganzer Halter auf einmal: Übersicht aufnehmen (Übersichtskamera oder schneller Vorscan), gefundene Schnitte prüfen, scannen. Livebild und Tisch im Reiter „Mikroskop“.",
  "Demo Controller": "Demo",
  "Simulated microscopy environment for training and testing. Explore ImSwitch features without hardware.":
    "Simuliertes Mikroskop zum Üben und Testen, ohne Hardware.",
  "FRAME Settings": "FRAME-Einstellungen",
  "Comprehensive settings for FRAMEModule including pixel calibration, stage tracking, and laser configuration.":
    "Einstellungen des FRAME: Pixelkalibrierung, Tisch, Laser.",
  "FRAME Calibration": "FRAME-Kalibrierung",
  "One-button calibration with the FRAME calibration plate: homing, pixel size, rotation and shear per objective, stage offset, parfocality/parcentricity of the objectives, plate placement and overview camera.":
    "Kalibrierung auf Knopfdruck mit der FRAME-Kalibrierplatte: Referenzfahrt, Pixelgröße, Drehung und Scherung je Objektiv, Tischversatz, Fokus- und Mittenversatz der Objektive, Lage der Platte und Übersichtskamera.",
  LightSheet: "Lichtblatt",
  "Light-sheet microscopy control for 3D imaging. Optimized for large sample volumes and reduced phototoxicity.":
    "Lichtblattmikroskopie für 3D-Aufnahmen großer Proben bei wenig Lichtbelastung.",
  dvOPM: "dvOPM",
  "Oblique-plane microscope: digital twin of the launch and stages, light-sheet optics trace, and stage-scan volume acquisition with deskew.":
    "Schrägebenen-Mikroskop (OPM): digitaler Zwilling von Einkopplung und Tischen, Strahlengang des Lichtblatts, Volumenaufnahme mit Tischscan und Entzerrung.",
  Spectrometer: "Spektrometer",
  "Grating spectrometer on a camera: live spectrum in pixels, nm or cm⁻¹, dark and averaging, calibration wizard with lasers, NeoPixel LEDs or lamps, grating alignment, HDF5/CSV export.":
    "Gitterspektrometer mit Kamera: laufendes Spektrum in Pixel, nm oder cm⁻¹, Dunkelbild und Mittelung, Kalibrierung mit Lasern, NeoPixel-LEDs oder Lampen, Gitterjustierung, Ausgabe als HDF5/CSV.",
  "Flow Stop": "Flow-Stop",
  "Flow-cell imaging for plankton and particles: live preview, pump and focus control, EcoTaxa sample metadata, timed acquisition and gallery.":
    "Plankton und Partikel in der Durchflusszelle: Livebild, Pumpe und Fokus, EcoTaxa-Metadaten, Aufnahme nach Zeit und Galerie.",
  "Lepmon Controller": "Lepmon",
  "Lepmon thermal imaging and monitoring. Control thermal sensors and imaging.":
    "Lepmon: Wärmebilder und Überwachung, Sensoren steuern.",
  "Maze Game": "Labyrinthspiel",
  "Interactive game for microscope control training. Learn stage navigation through engaging gameplay.":
    "Spielerisch lernen, den Tisch zu steuern.",
  "ImJoy Integration": "ImJoy",
  "Integration with ImJoy platform for advanced image analysis. Run Python and JavaScript plugins in the browser.":
    "Bildanalyse mit ImJoy: Python- und JavaScript-Erweiterungen im Browser.",
  "Jupyter Notebook": "Jupyter Notebook",
  "Interactive development environment for Python scripting and data analysis. Execute code cells, visualize data, and create documentation.":
    "Python-Skripte schreiben und Daten auswerten.",
  "Focus Lock": "Fokushalter",
  "Hardware-based focus stabilization system. Maintains focus during long-term experiments using feedback control.":
    "Hält den Fokus bei langen Versuchen über eine Regelung mit eigener Hardware.",
  "Environmental Sensors": "Umgebungssensoren",
  "Continuously logs temperature, humidity and light from I2C sensors (SHT45, TSL2591) on the CAN GPIO slave. Live rolling plot + CSV logging.":
    "Zeichnet Temperatur, Feuchte und Licht von I2C-Sensoren (SHT45, TSL2591) auf. Laufende Kurve und CSV-Datei.",
  "Acceptance Test": "Abnahmetest",
  "Automated acceptance testing suite for system validation. Run predefined tests to verify hardware and software functionality.":
    "Automatische Prüfung von Hardware und Software mit festgelegten Tests.",
  "Hologram Processing": "Hologramm-Verarbeitung",
  "Inline hologram processing with Fresnel propagation. Real-time holographic reconstruction for quantitative phase imaging.":
    "Inline-Hologramme mit Fresnel-Propagation in Echtzeit rekonstruieren, für quantitative Phasenbilder.",
  "Off-axis hologram processing for quantitative phase imaging. Real-time reconstruction of phase gradients and amplitude.":
    "Off-Axis-Hologramme in Echtzeit rekonstruieren: Phasengradienten und Amplitude.",
  "DPC Imaging": "DPC-Bildgebung",
  "Differential Phase Contrast imaging with 4-pattern LED matrix illumination. Real-time phase gradient reconstruction for label-free imaging.":
    "Differentieller Phasenkontrast mit vier Mustern der LED-Matrix: ungefärbte Proben in Echtzeit sichtbar machen.",
  Goniometer: "Goniometer",
  "Contact angle measurement for sessile drops. Automated Canny-based analysis and manual 3-point annotation with measurement history and export.":
    "Kontaktwinkel liegender Tropfen messen: automatisch oder von Hand mit drei Punkten, mit Verlauf und Ausgabe.",
  "Serial Debug": "Serielle Fehlersuche",
  "Debug and monitor serial communication bridges. Troubleshoot hardware connections and protocol issues.":
    "Serielle Verbindungen beobachten und Fehler in Hardware und Protokoll finden.",
  "Objective Controller": "Objektivwechsler",
  "Control motorized objective turret. Switch between objectives during experiments for multi-magnification imaging.":
    "Motorischen Objektivwechsler steuern und zwischen Vergrößerungen umschalten.",
  "Stress Test": "Belastungstest",
  "System stress testing and performance monitoring. Test hardware limits and system stability.":
    "Grenzen und Stabilität des Systems unter Last prüfen.",
  "Composite Acquisition": "Kompositaufnahme",
  "Control multi-illumination composite image acquisition. Configure LED patterns and capture fused RGB images.":
    "Bilder mit mehreren Beleuchtungen zu einem RGB-Bild zusammensetzen.",
  "Composite Stream Viewer": "Komposit-Livebild",
  "View live fused RGB composite images from multi-illumination acquisition. Real-time display of MJPEG stream from backend.":
    "Zusammengesetzte RGB-Bilder aus mehreren Beleuchtungen live ansehen.",
  "Composite Component": "Komposit-Baustein",
  "Backend component for multi-illumination composite image acquisition and processing. Handles LED control and image fusion.":
    "Baustein für zusammengesetzte Bilder aus mehreren Beleuchtungen: LED-Steuerung und Zusammensetzen.",
  ShitScope: "ShitScope",
  "Dedicated tile scan for the ShitScope: live mosaic, tile registration and stitching at measured positions, placement-error report.":
    "Kachelscan für das ShitScope: wachsendes Mosaik, Zusammensetzen an den gemessenen Positionen, Bericht über Lagefehler.",
  "Socket View Controller": "Socket-Anzeige",
  "Monitor and debug WebSocket connections. View real-time communication between frontend and backend for troubleshooting.":
    "WebSocket-Nachrichten zwischen Oberfläche und Backend beobachten, zur Fehlersuche.",
  "Control detector triggering mechanisms for synchronized image acquisition. Configure external trigger signals and timing.":
    "Kamera auf externe Signale auslösen und Zeiten einstellen.",
  "Lab Automation (SiLA 2)": "Laborautomation (SiLA 2)",
  "SiLA 2 server for lab-automation workcells. Status, lock, plate hand-over and server settings.":
    "SiLA-2-Server für Laborautomaten: Zustand, Sperre, Plattenübergabe und Servereinstellungen.",
  "Advanced LED matrix controller for structured illumination. Control complex LED patterns for enhanced microscopy techniques.":
    "LED-Matrix für strukturierte Beleuchtung: Muster einstellen.",

  // ---- Welcome guide (constants/onboardingTour.js)
  Welcome: "Willkommen",
  "Welcome to your openUC2 Microscope": "Willkommen am openUC2-Mikroskop",
  "This quick tour points out the main areas of the live view. Use <b>Next</b> / <b>Back</b> to move through it, <b>Skip to …</b> to jump over a group, or the <b>✕</b> to close the tour at any time.<br/><br/>You can restart it later from the <b>⚙ Settings</b> menu (top-right).":
    "Dieser Rundgang zeigt die wichtigsten Bereiche des Livebilds. <b>Weiter</b> / <b>Zurück</b> blättert, <b>Weiter zu: …</b> überspringt eine Gruppe, <b>✕</b> beendet den Rundgang jederzeit.<br/><br/>Er lässt sich später im Menü <b>⚙ Einstellungen</b> (oben rechts) neu starten.",
  "The live camera image. The arrow buttons at its lower left move the stage, <b>+</b> and <b>−</b> zoom, and a double-click brings that spot to the middle.<br/><br/>The buttons appear while the mouse is over the image; the icon at its top left keeps them on screen.":
    "Das Livebild der Kamera. Die Pfeile unten links bewegen den Tisch, <b>+</b> und <b>−</b> zoomen, ein Doppelklick bringt die Stelle in die Mitte.<br/><br/>Die Knöpfe erscheinen, wenn die Maus über dem Bild ist; das Symbol oben links lässt sie stehen.",
  "Detector selection": "Kamera wählen",
  "If your microscope has several cameras/detectors, switch between their live streams here.":
    "Bei mehreren Kameras hier zwischen ihren Livebildern umschalten.",
  "Live View settings": "Livebild einstellen",
  "Everything that sets up the image: <b>Start</b> / <b>Stop</b> the live stream, the <b>Histogram</b> overlay, exposure, gain, binning and saved <b>presets</b>.":
    "Alles, was das Bild bestimmt: Livebild <b>starten</b> / <b>stoppen</b>, <b>Histogramm</b>, Belichtung, Verstärkung, Binning und gespeicherte <b>Voreinstellungen</b>.",
  "One dialog for every camera parameter (black level, trigger, cooling, …) and, in its <b>Live stream</b> tab, the stream format, compression and display range.":
    "Ein Fenster mit allen Kameraparametern (Schwarzwert, Trigger, Kühlung, …) und, im Reiter <b>Livebild</b>, Format, Kompression und Anzeigebereich.",
  "Snap & record": "Bild und Aufnahme",
  "Save a single snapshot or record a video/stack. Pick the file format, add an optional description and jump to the saved file with <b>Open capture folder</b>.":
    "Ein Einzelbild speichern oder ein Video/einen Stapel aufnehmen. Dateiformat wählen, bei Bedarf eine Beschreibung eintragen; <b>Ordner der Aufnahmen öffnen</b> führt zur Datei.",
  "Camera control": "Kamera",
  "Detector parameters": "Kameraparameter",
  "Exposure, exposure mode, gain and binning. Values update live and can also be driven automatically by the backend.":
    "Belichtung, Belichtungsmodus, Verstärkung und Binning. Die Werte wirken sofort; die Belichtung kann auch automatisch geregelt werden.",
  "Stage control": "Tischsteuerung",
  "Move the stage. Switch between a precise <b>Axis View</b>, a <b>Joystick</b> and a <b>Virtual Joystick</b>, set step sizes and home the axes.<br/><br/>Each panel on this side folds away with a click on its title.":
    "Den Tisch bewegen: genau über <b>Achsen</b>, mit <b>Joystick</b> oder <b>virtuellem Joystick</b>; dazu Schrittweiten und Referenzfahrt.<br/><br/>Jedes Feld auf dieser Seite klappt mit einem Klick auf seinen Titel zu.",
  "Run an automatic focus sweep. Choose the focus mode, set the Z range and resolution, then start the routine to bring the sample into focus.":
    "Automatisch scharfstellen: Verfahren wählen, Z-Bereich und Schrittweite einstellen, starten.",
  "Control lasers and LEDs: enable a source and set its intensity. Changes are applied to the sample in real time.":
    "Laser und LEDs: Lichtquelle einschalten und Intensität einstellen. Wirkt sofort auf die Probe.",
  "Switch between configured objective lenses. The pixel calibration and field of view update to match the selected objective.":
    "Zwischen den eingerichteten Objektiven wechseln. Pixelgröße und Bildfeld passen sich an.",
  Navigation: "Navigation",
  "Navigation sidebar": "Seitenmenü",
  "All tools live here, grouped into <b>Essentials</b>, <b>Apps</b>, <b>Calibration</b> and more. Click a group to expand it, then pick a tool.":
    "Hier liegen alle Werkzeuge, geordnet in <b>Grundlagen</b>, <b>Apps</b>, <b>Kalibrierung</b> und mehr. Eine Gruppe anklicken, um sie aufzuklappen, dann das Werkzeug wählen.",
  "App Manager (app store)": "App-Manager",
  "All apps that work with this microscope. An app you open stays in the side menu until you take it out here.":
    "Alle Apps, die mit diesem Mikroskop funktionieren. Eine geöffnete App bleibt im Seitenmenü, bis sie hier herausgenommen wird.",
  "Settings & connection": "Einstellungen & Verbindung",
  "Click here to unfold the settings menu: <b>System & connection</b> (backend, setup file, firmware, WiFi, logs), motor and laser settings, dark mode — and to restart this tour from <b>Start Intro Tour</b>.":
    "Hier klappt das Einstellungsmenü auf: <b>System & Verbindung</b> (Backend, Setup-Datei, Firmware, WLAN, Protokolle), Motor- und Lasereinstellungen, dunkles Design, Sprache – und <b>Einführung starten</b> für diesen Rundgang.",
  "You're all set": "Alles bereit",
  "That's the quick overview. Explore at your own pace — you can reopen this tour any time from the <b>⚙ Settings</b> menu via <b>Start Intro Tour</b>.<br/><br/>Questions? Write to support@openuc2.com.":
    "Das war der Überblick. Der Rundgang lässt sich jederzeit im Menü <b>⚙ Einstellungen</b> über <b>Einführung starten</b> wiederholen.<br/><br/>Fragen? Mail an support@openuc2.com.",
  "Capturing… {seconds} s": "Nimmt auf … {seconds} s",
  "Capturing… any moment now ({seconds} s elapsed)": "Nimmt auf … gleich fertig (seit {seconds} s)",
  "Capturing… {seconds} s remaining": "Nimmt auf … noch {seconds} s",
  "Could not move to the place in the overview picture.":
    "Die Stelle im Übersichtsbild konnte nicht angefahren werden.",
  "Now: keeps adjusting": "Jetzt: passt laufend an",
  "Now: fixed": "Jetzt: fest",
  "White balance measured and kept": "Weißabgleich gemessen und behalten",
  "White balance reset: no correction.": "Weißabgleich zurückgesetzt: keine Korrektur.",
  "{n} frames of {target}": "{n} von {target} Bildern",
  "{n} frames": "{n} Bilder",
  "{seconds} of {target} s": "{seconds} von {target} s",
  "none lost": "keine verloren",
  "Exposure is {exposureMs} ms (> {longExposureThresholdMs} ms), too long for a live stream: use Snap instead. Starting anyway works, but very slowly.":
    "Die Belichtung beträgt {exposureMs} ms (> {longExposureThresholdMs} ms), zu lang für ein Livebild: besser „Aufnehmen“ benutzen. Trotzdem starten geht, ist aber sehr langsam.",
  critical: "kritisch",
  high: "hoch",
  "active storage": "dem aktiven Speicher",
  "Range Z and Resolution Z must be valid numbers greater than 0.":
    "Bereich Z und Schrittweite Z müssen Zahlen größer als 0 sein.",
  "Failed to start autofocus: {message}": "Autofokus nicht gestartet: {message}",
  "{laserName} illumination enabled": "Beleuchtung {laserName} eingeschaltet",
  "Exposure {nextExposureMs} ms exceeds {longExposureThresholdMs} ms — live stream stopped. Use Snap to capture.":
    "Belichtung {nextExposureMs} ms liegt über {longExposureThresholdMs} ms: Livebild gestoppt. Mit „Aufnehmen“ Einzelbilder machen.",
  "Live streaming is disabled at this exposure.": "Bei dieser Belichtung gibt es kein Livebild.",
  Unknown: "Unbekannt",
  "Image saved ({label})": "Bild gespeichert ({label})",
  "Snap failed": "Aufnahme fehlgeschlagen",
  "Capture cancelled": "Aufnahme abgebrochen",
  "Could not cancel the capture": "Die Aufnahme konnte nicht abgebrochen werden",
  "Image downloaded ({label})": "Bild heruntergeladen ({label})",
  "Recording started ({label})": "Aufnahme gestartet ({label})",
  "Recording start failed: {message}": "Aufnahme nicht gestartet: {message}",
  "Stop recording failed: {status}": "Aufnahme nicht gestoppt: {status}",
  "Recording saved": "Aufnahme gespeichert",
  "Recording stop failed": "Die Aufnahme konnte nicht gestoppt werden",
  "Recording stopped, but no downloadable file was returned":
    "Aufnahme gestoppt, aber keine Datei zum Herunterladen erhalten",
  "Recording downloaded": "Aufnahme heruntergeladen",
  "Recording {seconds}s…": "Nimmt {seconds} s auf …",
  "No preset to save.": "Keine Voreinstellung zum Speichern.",
  "Name must not be empty.": "Der Name darf nicht leer sein.",
  "Exposure must be a positive number.": "Die Belichtung muss eine positive Zahl sein.",
  "Gain must be a number.": "Die Verstärkung muss eine Zahl sein.",
  "Laser \"{name}\" power must be a number.": "Die Leistung von „{name}“ muss eine Zahl sein.",
  "LED \"{name}\" intensity must be a number.": "Die Intensität von „{name}“ muss eine Zahl sein.",
  "Calibration request failed": "Die Kalibrierung konnte nicht gestartet werden",
  "No positioner reported a position": "Kein Tisch hat eine Position gemeldet",
  "Move Y up": "Y nach oben",
  "Move Y down": "Y nach unten",
  "Move X left": "X nach links",
  "Move X right": "X nach rechts",
  "Move Z up": "Z nach oben",
  "Move Z down": "Z nach unten",

  // src/axon/AxonTabComponent.js
  "WellPlate started: Live view auto-exposure has been disabled.":
    "Die Belichtungsautomatik des Livebilds wurde für die Aufnahme abgeschaltet.",
  "WellPlate started, but live view auto-exposure could not be disabled.":
    "Die Belichtungsautomatik des Livebilds ließ sich nicht abschalten.",

  // src/axon/DetectorToggle.jsx
  "Camera:": "Kamera:",

  // src/axon/Frame3DViewerPanel.jsx
  "FRAME 3D Digital Twin": "Digitaler 3D-Zwilling des FRAME",
  Base: "Basis",
  "XY Stage": "XY-Tisch",
  "Obj. Turret": "Objektivwechsler",
  "Axis Mapping Configuration": "Zuordnung der Achsen",
  "Src Axis": "Quellachse",
  "3D Axis": "3D-Achse",
  Offset: "Versatz",
  Scale: "Skalierung",

  // src/axon/OverviewCalibrationPanel.js
  "at Z {z} µm": "bei Z {z} µm",
  "Calibrated {time} with the stage": "Kalibriert: {time}, mit dem Tisch",
  "Calibrated {time}": "Kalibriert: {time}",
  "Calibrated: {rmsUm} µm rms over the picture. Take a new overview on the Plate Map.":
    "Kalibriert: {rmsUm} µm rms über das Bild. Auf der Plattenkarte eine neue Übersicht aufnehmen.",
  "Not calibrated yet.": "Noch nicht kalibriert.",
  "The overview light was changed: calibrate again.": "Das Übersichtslicht wurde geändert: neu kalibrieren.",
  "1 · Scale and lens": "1 · Maßstab und Linse",
  "With slides in the tray, the stage carries them through the camera's view over its whole X/Y range, and the camera's scale, tilt and lens distortion are fitted from what it sees move. Z stays where it is, and every overview is then taken at this Z: calibrate with the objective well away from the slides.":
    "Mit Objektträgern im Halter fährt der Tisch sie über den ganzen X/Y-Bereich durch das Bild der Kamera. Aus der Bewegung ergeben sich Maßstab, Neigung und Linsenverzeichnung. Z bleibt, wo es ist, und jede Übersicht wird danach bei diesem Z aufgenommen: mit dem Objektiv weit weg von den Objektträgern kalibrieren.",
  "Stop calibration": "Kalibrierung stoppen",
  "2 · Place on the map": "2 · Lage auf der Karte",
  "If the overview lies beside what the microscope shows, line it up: prescan or scan a part of a slide with pen marks or tissue edges, take an overview of that slide, then line up. The overview is moved onto the microscope's pictures; the stage does not move.":
    "Liegt die Übersicht neben dem, was das Mikroskop zeigt, lässt sie sich ausrichten: einen Teil eines Objektträgers mit Stiftmarken oder Gewebekanten vorscannen oder scannen, eine Übersicht davon aufnehmen, dann ausrichten. Die Übersicht wird auf die Bilder des Mikroskops geschoben; der Tisch bewegt sich nicht.",
  "Lining up…": "Wird ausgerichtet …",
  "Line up with the microscope": "Am Mikroskop ausrichten",
  "The picture's scale is calibrated, its place on the map is not yet: it may lie some mm off.":
    "Der Maßstab des Bildes ist kalibriert, seine Lage auf der Karte noch nicht: Es kann einige mm daneben liegen.",

  // src/axon/OverviewScanTab.js
  "Double-click in the overview camera's picture: the stage brings that place under the objective.":
    "Doppelklick ins Bild der Übersichtskamera: Der Tisch bringt diese Stelle unter das Objektiv.",
  "On the plate map": "Auf der Plattenkarte",
  "Show overview": "Übersicht zeigen",
  Reload: "Neu laden",
  "Opacity:": "Deckkraft:",

  // src/axon/PictureInPicture.js
  "Live Preview": "Livebild",
  "Drag the corner ◢ to resize": "An der Ecke ◢ ziehen, um die Größe zu ändern",
  "Drag to resize": "Ziehen, um die Größe zu ändern",
  "Resize live preview": "Größe des Livebilds ändern",
  "Hide Live Preview": "Livebild ausblenden",
  "Show Live Preview (PiP)": "Livebild einblenden (Bild im Bild)",

  // src/axon/PlatePlacementBar.js
  "turned {angle}°": "um {angle}° gedreht",
  "{well} at X {x}, Y {y} µm": "{well} bei X {x}, Y {y} µm",
  "not measured, where the map draws it": "nicht gemessen, liegt wie gezeichnet",
  "rim of {wells}": "Rand von {wells}",
  "SiLA origin": "SiLA-Ursprung",
  "wells within {n} µm": "Wells auf {n} µm genau",
  measured: "gemessen",
  "no stage position": "keine Tischposition",
  "Rim: ⌀ {mm} mm.": "Rand: ⌀ {mm} mm.",
  "Spacing {percent} % of the plate's.": "Gemessener Abstand: {percent} % des Sollabstands.",
  "Placed from {wells}: position and rotation.": "Eingemessen an {wells}: Lage und Drehung.",
  "Placed at {name}. Now centre a far well for the rotation, or keep the angle.":
    "Eingemessen an {name}. Jetzt für die Drehung ein entferntes Well zentrieren oder den Winkel belassen.",
  "Could not read the stage: {message}": "Tischposition nicht lesbar: {message}",
  "Rim point {pts} of 3 kept. Move along the rim of {wellA} and add the next.":
    "Randpunkt {pts} von 3 gemerkt. Am Rand von {wellA} entlangfahren und den nächsten hinzufügen.",
  "Placed from three points on the rim of {name}.": "Eingemessen aus drei Punkten am Rand von {name}.",
  "No well {name} on this plate.": "Kein Well {name} auf dieser Platte.",
  "Measurement forgotten: the plate lies where the map draws it.":
    "Messung verworfen: Die Platte liegt wie gezeichnet.",
  "Place plate": "Platte einmessen",
  "Centre a well in the camera image (Camera feed, or the picture-in-picture over the map) and press Set: that places the plate. Then centre a well far from it and press Set: that measures how the plate is turned. The map, well lists and SiLA use it.":
    "Ein Well im Kamerabild zentrieren (Tab „Kamerabild“ oder Bild im Bild über der Karte) und „Setzen“ drücken: Das legt die Lage der Platte fest. Dann ein weit entferntes Well zentrieren und „Setzen“ drücken: Das misst, wie die Platte gedreht ist. Karte, Well-Listen und SiLA verwenden es.",
  "First well": "Erstes Well",
  "Set: centred now": "Setzen: jetzt zentriert",
  "Go to": "Hinfahren",
  "Far well": "Entferntes Well",
  "Well larger than the field: put three points of the first well's rim on the image centre.":
    "Well größer als das Bildfeld: drei Punkte vom Rand des ersten Wells in die Bildmitte bringen.",
  "Rim point {rim} of 3": "Randpunkt {rim} von 3",
  "Forget measurement": "Messung verwerfen",

  // src/axon/PointListEditorComponent.js
  "Point List Editor": "Punktliste bearbeiten",
  Parameter: "Parameter",
  Name: "Name",
  Position: "Position",
  Shape: "Form",
  "delete all": "alle löschen",
  name: "Name",
  "X value": "X-Wert",
  "Y value": "Y-Wert",
  "Z value": "Z-Wert",
  Rect: "Rechteck",
  "rX:": "rX:",
  "rY:": "rY:",
  "Set Z to current stage position": "Z auf die aktuelle Tischposition setzen",
  "Set Z": "Z setzen",
  "Move to this point's XY position (Z unchanged)": "Zur XY-Position dieses Punkts fahren (Z bleibt)",
  Goto: "Hinfahren",
  "Move to this point's XYZ position (includes Z)": "Zur XYZ-Position dieses Punkts fahren (mit Z)",
  "Goto +Z": "Hinfahren +Z",
  Delete: "Löschen",

  // src/axon/TrayOverviewButton.js
  "The overview camera is not calibrated: calibrate it in the Overview tab first.":
    "Die Übersichtskamera ist nicht kalibriert: zuerst im Tab „Übersicht“ kalibrieren.",
  "A new picture of {slides} from the overview camera, shown on the map.":
    "Ein neues Bild von {slides} mit der Übersichtskamera, auf der Karte gezeigt.",
  "The other slides keep their last picture.": "Die anderen Objektträger behalten ihr letztes Bild.",
  "The stage drives to a few X/Y positions and back; Z goes to the height of the calibration (away from the objective) and back. The arrow chooses the slides.":
    "Der Tisch fährt einige X/Y-Positionen an und zurück; Z fährt auf die Höhe der Kalibrierung (weg vom Objektiv) und zurück. Der Pfeil wählt die Objektträger.",
  "Taking overview…": "Übersicht wird aufgenommen …",
  "New overview": "Neue Übersicht",
  "New overview: {slides}": "Neue Übersicht: {slides}",
  "Choose the slides": "Objektträger wählen",
  "Slides to take": "Aufzunehmende Objektträger",
  "Slide {n}": "Objektträger {n}",

  // src/axon/WellSelectorCanvas.js
  "Remove Point": "Punkt entfernen",
  "Create Point": "Punkt anlegen",
  "{wellId} is centred now: place the plate": "{wellId} ist jetzt zentriert: Platte einmessen",
  "We are here (shift stage coordinates)": "Wir sind hier (Tischkoordinaten verschieben)",
  "Overwrite stored stage offset?": "Gespeicherten Tischversatz überschreiben?",
  "About to record the current physical stage position as the layout coordinate ({x}, {y}) um. After this the stage will report exactly that coordinate at this physical place. The previously persisted offset will be overwritten, and every position stored in stage coordinates (saved points, plate placements, focus maps) then names another place. The travel limits, the loading and the transport position are kept in motor positions and stay. On a FRAME the calibration wizard measures this offset.":
    "Die aktuelle Stellung des Tischs wird als Koordinate ({x}, {y}) µm des Layouts festgelegt. Danach meldet der Tisch an dieser Stelle genau diese Koordinate. Der bisher gespeicherte Versatz wird überschrieben, und jede in Tischkoordinaten gespeicherte Position (gespeicherte Punkte, eingemessene Platten, Fokuskarten) bezeichnet dann eine andere Stelle. Fahrgrenzen, Lade- und Transportposition sind in Motorpositionen gespeichert und bleiben. An einem FRAME misst der Kalibrierassistent diesen Versatz.",
  "Failed: {message}": "Fehlgeschlagen: {message}",
  "Storing…": "Wird gespeichert …",
  "Confirm & store": "Bestätigen und speichern",

  // src/axon/WellSelectorComponent.js
  "Scan area": "Scanbereich",
  Tile: "Kachel",
  Scanned: "Gescannt",
  Tissue: "Gewebe",
  "Focus point": "Fokuspunkt",
  "×": "×",
  Glass: "Glas",
  "Plate map legend": "Legende der Karte",
  "No stage map tiles collected yet — record a scan in the Stage Map app first.":
    "Noch keine Kacheln der Tischkarte: zuerst in der App „Tischkarte“ einen Scan aufnehmen.",
  "Freehand drawing not available.": "Freihandzeichnen ist nicht verfügbar.",
  "Draw a closed freehand region first (FREEHAND mode, click+drag).":
    "Zuerst einen geschlossenen Bereich zeichnen (Werkzeug „Freihand“, klicken und ziehen).",
  "Created 1 freehand region with {positions} scan position(s).":
    "1 Freihandbereich mit {positions} Scanposition(en) angelegt.",
  "Could not load the plate: {message}": "Platte nicht geladen: {message}",
  "Could not turn the map: {message}": "Karte nicht gedreht: {message}",
  "No wells: {message}": "Keine Wells: {message}",
  "Added position: X={currentX}, Y={currentY}": "Position hinzugefügt: X={currentX}, Y={currentY}",
  "Select an area or place positions first — the prescan sweeps their bounding box.":
    "Zuerst einen Bereich wählen oder Positionen setzen: Der Vorscan überstreicht das Rechteck, das sie umschließt.",
  strobed: "geblitzt",
  "not strobed: {reason}": "nicht geblitzt: {reason}",
  "strobe unavailable": "Blitz nicht verfügbar",
  "{light} on": "{light} an",
  "lights as they are": "Licht bleibt, wie es ist",
  "live stage map stopped": "laufende Tischkarte gestoppt",
  "Prescan running — {n} line(s)": "Vorscan läuft: {n} Zeile(n)",
  "Prescan failed to start": "Vorscan nicht gestartet",
  "Prescan overlay cleared": "Vorscan-Bild gelöscht",
  "Could not clear the overlay": "Vorscan-Bild nicht gelöscht",
  "no answer": "keine Antwort",
  "{points} tissue region(s) added": "{points} Gewebebereich(e) hinzugefügt",
  "focus map on, {focusPoints} focus point(s) on the tissue":
    "Fokuskarte an, {focusPoints} Fokuspunkt(e) auf dem Gewebe",
  "no light is set under Channels: the scan keeps the light as it is now":
    "unter „Kanäle“ ist kein Licht eingestellt: Der Scan lässt das Licht, wie es jetzt ist",
  "{ink} pen mark(s) left out": "{ink} Stiftmarke(n) ausgelassen",
  "greyscale prescan: pen marks look like tissue, delete those areas":
    "Graustufen-Vorscan: Stiftmarken sehen wie Gewebe aus, diese Bereiche löschen",
  "clear glass found, for “Even brightness” in the Output step":
    "freie Stelle auf dem Glas gefunden, für „Gleichmäßige Helligkeit“ im Schritt „Ausgabe“",
  "Tissue detection failed: {message}": "Gewebesuche fehlgeschlagen: {message}",
  "Vertex at X={x}, Y={y}": "Eckpunkt bei X={x}, Y={y}",
  "Region closed — press Convert to tile it.": "Bereich geschlossen: „Umwandeln“ drücken, um ihn zu kacheln.",
  "Need at least 3 vertices to close a region.": "Zum Schließen sind mindestens 3 Eckpunkte nötig.",
  "Wrapped {n} boundary vertices around the existing positions.":
    "{n} Eckpunkte um die vorhandenen Positionen gelegt.",
  "Need at least 3 positions to wrap.": "Zum Umranden sind mindestens 3 Positionen nötig.",
  Single: "Einzeln",
  "Click the map to add an imaging position.": "Auf die Karte klicken, um eine Position hinzuzufügen.",
  Area: "Bereich",
  "Drag a rectangle to tile-scan a region.": "Ein Rechteck aufziehen, um den Bereich in Kacheln zu scannen.",
  Well: "Well",
  "Click or drag over wells: each becomes its centre, a grid of fields around it or the whole well (options under the map).":
    "Wells anklicken oder überstreichen: Jedes wird zu seiner Mitte, einem Raster von Bildfeldern darum oder dem ganzen Well (Auswahl unter der Karte).",
  Freehand: "Freihand",
  "Draw a closed region (or tap out vertices at the stage position), then Convert it to scan points.":
    "Einen geschlossenen Bereich zeichnen (oder Eckpunkte an der Tischposition setzen) und dann in Scanpunkte umwandeln.",
  Brush: "Pinsel",
  "Paint over an area: Add grows it, Erase cuts it away (Alt swaps while painting). On detected tissue you paint the tissue and the scan outline keeps its margin; painting clear of every area adds a new one.":
    "Über einen Bereich malen: „Hinzufügen“ vergrößert ihn, „Radieren“ schneidet weg (Alt tauscht beim Malen). Auf gefundenem Gewebe wird das Gewebe gemalt, und der Scanumriss behält seinen Rand; abseits aller Bereiche entsteht ein neuer.",
  Move: "Fahren",
  "Click the map to drive the stage there.": "Auf die Karte klicken: Der Tisch fährt dorthin.",
  "Pinch to zoom, two fingers to pan, long-press to remove a point or set “We are here”.":
    "Zwei Finger zoomen und verschieben; lange drücken, um einen Punkt zu entfernen oder „Wir sind hier“ zu setzen.",
  "Ctrl+wheel to zoom, Ctrl+drag to pan, right-click to remove a point or set “We are here”.":
    "Strg+Mausrad zoomt, Strg+Ziehen verschiebt, Rechtsklick entfernt einen Punkt oder setzt „Wir sind hier“.",
  "Detected tissue": "Gefundenes Gewebe",
  "Scanned tiles": "Gescannte Kacheln",
  "Stage trail": "Spur des Tischs",
  "Tile overlap": "Überlappung der Kacheln",
  "Area outlines (rectangles, circles)": "Umrisse der Bereiche (Rechtecke, Kreise)",
  "Turned round: stage origin at the bottom right": "Umgedreht: Ursprung des Tischs unten rechts",
  "Overview camera image": "Bild der Übersichtskamera",
  "Stage map / prescan tiles": "Kacheln von Tischkarte und Vorscan",
  "Map tool": "Kartenwerkzeug",
  Layout: "Layout",
  Holders: "Halter",
  Blank: "Leer",
  "4 Slide Heidstar": "Heidstar, 4 Objektträger",
  Ropod: "Ropod",
  "DEP Chip (8x6)": "DEP-Chip (8x6)",
  "Plates and slides": "Platten und Objektträger",
  Layers: "Ebenen",
  "Clear scanned tiles": "Gescannte Kacheln löschen",
  "Clear stage trail": "Spur des Tischs löschen",
  "Clear prescan tiles": "Vorscan-Kacheln löschen",
  "Overlapping areas are scanned as one, each field once:":
    "Überlappende Bereiche werden als einer gescannt, jedes Bildfeld einmal:",
  "{n} tiles": "{n} Kacheln",
  "Faster than this instrument was tested at ({instrumentSpeed})":
    "Schneller, als dieses Gerät getestet ist ({instrumentSpeed})",
  "Per well": "Pro Well",
  Centre: "Mitte",
  Grid: "Raster",
  "Whole well": "Ganzes Well",
  "Fields per side": "Bildfelder pro Seite",
  Coverage: "Abdeckung",
  "Share of each well's area to scan, centred in the well (100 % = the whole well)":
    "Anteil der Fläche jedes Wells, der gescannt wird, um seine Mitte (100 % = ganzes Well)",
  "Condition (optional)": "Bedingung (optional)",
  Wells: "Wells",
  "Add wells": "Wells hinzufügen",
  Add: "Hinzufügen",
  Erase: "Radieren",
  "Brush radius (µm)": "Pinselradius (µm)",
  "Add the current stage XY as a boundary vertex — drive to a tissue edge, tap, repeat.":
    "Die aktuelle XY-Position als Eckpunkt hinzufügen: zu einer Gewebekante fahren, tippen, wiederholen.",
  "Add vertex": "Eckpunkt setzen",
  "Close the boundary you have been tapping out.": "Den getippten Umriss schließen.",
  "Close region": "Bereich schließen",
  "Wrap the existing positions in a boundary (convex hull).":
    "Einen Umriss um die vorhandenen Positionen legen (konvexe Hülle).",
  "Wrap points": "Punkte umranden",
  "Convert the drawn freehand region into tiled scan points.":
    "Den gezeichneten Bereich in gekachelte Scanpunkte umwandeln.",
  Convert: "Umwandeln",
  "Add the position the microscope is at now (X, Y and Z) to the list.":
    "Die aktuelle Position des Mikroskops (X, Y und Z) in die Liste aufnehmen.",
  "Add current position": "Aktuelle Position hinzufügen",
  "Slide scan steps": "Schritte des Objektträger-Scans",
  "Objective for the prescan. The turret switches to it with its saved focus and camera exposure, and switches back afterwards.":
    "Objektiv für den Vorscan. Der Wechsler fährt es mit gespeichertem Fokus und gespeicherter Belichtung ein und wechselt danach zurück.",
  "Prescan with": "Vorscan mit",
  "Sweep the selected slides fast and lay the result under the map, so you can see the tissue. Lines every {prescanDy} µm at {prescanSpeed}; the first lit channel of the run is switched on for it. Objective, light and position are restored afterwards.":
    "Die gewählten Objektträger schnell überstreichen und das Ergebnis unter die Karte legen, damit das Gewebe zu sehen ist. Zeilen alle {prescanDy} µm bei {prescanSpeed}; dafür geht der erste leuchtende Kanal der Aufnahme an. Objektiv, Licht und Position werden danach wiederhergestellt.",
  "Prescan options": "Optionen des Vorscans",
  "Strobed prescan": "Vorscan mit Blitz",
  "The firmware triggers the camera and flashes the LED once per frame, so frames are sharp and placed where they were taken. Needs strobe-capable firmware; otherwise the prescan runs as usual and says why.":
    "Die Firmware löst die Kamera aus und blitzt die LED einmal pro Bild. So sind die Bilder scharf und liegen dort, wo sie entstanden sind. Braucht eine blitzfähige Firmware; sonst läuft der Vorscan wie üblich und nennt den Grund.",
  "Find the tissue on the prescanned slides and add each section as a scan area, with autofocus points on the tissue. Pen marks are left out (colour prescan), and a clear place on the glass is found for an even brightness.":
    "Das Gewebe auf den vorgescannten Objektträgern suchen und jeden Schnitt als Scanbereich hinzufügen, mit Fokuspunkten auf dem Gewebe. Stiftmarken werden ausgelassen (farbiger Vorscan), und für eine gleichmäßige Helligkeit wird eine freie Stelle auf dem Glas gesucht.",
  "Detecting…": "Wird gesucht …",
  "Detect tissue": "Gewebe finden",
  "then Start the experiment": "dann die Aufnahme starten",

  // src/axon/autofocusDefaults.js
  "{objective}: depth of field {dof} µm, so ±{range} µm in {step} µm steps.":
    "{objective}: Schärfentiefe {dof} µm, also ±{range} µm in Schritten von {step} µm.",

  // src/axon/experiment-designer/ChannelsDimension.js
  "camera exposure": "Belichtung der Kamera",
  "camera gain": "Verstärkung der Kamera",
  "r={radius} · RGB({intensityR}, {intensityG}, {intensityB}) · {exposureLabel} · {gainLabel}":
    "r={radius} · RGB({intensityR}, {intensityG}, {intensityB}) · {exposureLabel} · {gainLabel}",
  "4× halves · RGB({intensityR}, {intensityG}, {intensityB}) · {exposureLabel} · {gainLabel}":
    "4 Hälften · RGB({intensityR}, {intensityG}, {intensityB}) · {exposureLabel} · {gainLabel}",
  "{intensity} mW · {exposureLabel} · {gainLabel}": "{intensity} mW · {exposureLabel} · {gainLabel}",
  "in the scan": "im Scan",
  "not in the scan": "nicht im Scan",
  "Use this light in the scan. It does not turn it on now.":
    "Dieses Licht im Scan verwenden. Es geht dadurch jetzt nicht an.",
  "In scan": "Im Scan",
  "Illumination power in mW. Higher values give brighter images but may cause photobleaching.":
    "Lichtleistung in mW. Höhere Werte geben hellere Bilder, können die Probe aber ausbleichen.",
  "{intensity} mW": "{intensity} mW",
  "Toggle laser ON/OFF (physically enables the illumination source)":
    "Licht EIN/AUS (schaltet die Lichtquelle wirklich)",
  "{channelName} illumination enabled": "Licht {channelName} eingeschaltet",
  "Ring Radius (0–{ringMaxRadius})": "Ringradius (0–{ringMaxRadius})",
  "LED-matrix ring radius in LED units (0–{ringMaxRadius}, derived from the physical matrix size). Larger radius = more oblique illumination; r=0 = single centre LED.":
    "Radius des Rings auf der LED-Matrix in LEDs (0–{ringMaxRadius}, aus der Größe der Matrix). Größerer Radius = schrägere Beleuchtung; r=0 = nur die mittlere LED.",
  "RGB Intensity (0–255)": "RGB-Helligkeit (0–255)",
  "Per-channel RGB intensity. Keep the active channel at 255 — lower values beat with the camera's rolling shutter and the LED PWM, producing visible bands across each DPC frame.":
    "Helligkeit je Farbe. Die aktive Farbe auf 255 lassen: Kleinere Werte überlagern sich mit dem Rolling Shutter der Kamera und der LED-PWM und erzeugen sichtbare Streifen in jedem DPC-Bild.",
  "Per-channel RGB intensity for the LED matrix ring (0–255 each).":
    "Helligkeit je Farbe für den Ring der LED-Matrix (je 0–255).",
  "DPC captures 4 frames per XY position (top / bottom / left / right halves), saved as the channels":
    "DPC nimmt 4 Bilder pro XY-Position auf (obere, untere, linke, rechte Hälfte), gespeichert als die Kanäle",
  "Camera exposure time per frame. Longer exposure captures more light but slows down acquisition.":
    "Belichtungszeit der Kamera pro Bild. Länger fängt mehr Licht, macht die Aufnahme aber langsamer.",
  "Camera sensor gain (amplification). Higher gain brightens the image but increases noise.":
    "Verstärkung des Kamerasensors. Mehr Verstärkung macht das Bild heller, aber auch verrauschter.",
  "{n}/{total} channels selected": "{n}/{total} Kanäle gewählt",
  "Each light has two switches: “In scan” uses it when the scan runs. The one beside the intensity turns it on now, for the live image.":
    "Jedes Licht hat zwei Schalter: „Im Scan“ verwendet es während des Scans. Der neben der Helligkeit schaltet es jetzt ein, für das Livebild.",
  "Only available in manual detector mode": "Nur bei manueller Kameraeinstellung verfügbar",
  "Run a single auto-exposure pass and return to manual mode":
    "Belichtung einmal automatisch bestimmen und zurück auf manuell",
  "Exposing…": "Wird belichtet …",
  "Auto exposure": "Automatisch belichten",
  "Read current exposure & gain from detector and current LED intensities from live view, then apply to all channels":
    "Belichtung und Verstärkung der Kamera und die Helligkeiten aus dem Livebild lesen und für alle Kanäle übernehmen",
  "Use the live view's settings": "Werte des Livebilds übernehmen",
  "Copy settings from first channel to all others":
    "Einstellungen des ersten Kanals auf alle anderen übertragen",
  "Copy to all channels": "Auf alle Kanäle übertragen",
  "No illumination sources available.": "Keine Lichtquellen verfügbar.",
  "Connect to a microscope to see available channels.":
    "Mit einem Mikroskop verbinden, um die Kanäle zu sehen.",
  "Advanced Settings": "Erweiterte Einstellungen",
  "Illumination Mode": "Beleuchtungsmodus",
  "Controls when illumination is toggled during acquisition:\n• Auto – keeps illumination on for the entire scan when only one channel is active; toggles per-frame when multiple channels are used.\n• Always On – illumination stays on from start to finish (faster, but may cause bleaching with multiple channels).\n• Per-Frame – illumination is turned on/off around every single frame (safest for multi-channel, slowest).":
    "Bestimmt, wann das Licht während der Aufnahme schaltet:\n• Auto – bei einem einzigen Kanal bleibt das Licht den ganzen Scan an, bei mehreren schaltet es pro Bild.\n• Immer an – das Licht bleibt von Anfang bis Ende an (schneller, kann bei mehreren Kanälen ausbleichen).\n• Pro Bild – das Licht schaltet um jedes einzelne Bild (am sichersten bei mehreren Kanälen, am langsamsten).",
  "Auto (single channel → on, multi → per-frame)": "Auto (ein Kanal → an, mehrere → pro Bild)",
  "Always On": "Immer an",
  "Per-Frame Toggle": "Pro Bild schalten",
  "Illumination off between timepoints": "Licht zwischen den Zeitpunkten aus",
  "For timelapses: turn the illumination OFF during the wait between rounds, even when the mode above keeps it on within a round. Prevents the sample from being continuously exposed (photobleaching / phototoxicity) during the time-lapse period. It is automatically switched back on at the start of the next round.":
    "Für Zeitreihen: Das Licht geht in der Wartezeit zwischen den Runden AUS, auch wenn es innerhalb einer Runde an bleibt. So wird die Probe nicht dauernd beleuchtet (Ausbleichen, Phototoxizität). Zu Beginn der nächsten Runde geht es von selbst wieder an.",
  "Avoids continuous exposure during the time-lapse period.": "Vermeidet Dauerlicht während der Zeitreihe.",
  "Turn illumination off between timepoints": "Licht zwischen den Zeitpunkten ausschalten",
  "Cut CAN-bus power during exposure": "CAN-Bus während der Belichtung stromlos",
  "Turns the high-current CAN-bus power OFF around every exposure, producing complete darkness (even indicator LEDs go dark). The camera stays powered. Adds a ~2 s settle before and after each frame. Use for luminescence / very low-light long exposures. Motors keep their position across the power cycle.":
    "Schaltet den Strom des CAN-Busses um jede Belichtung AB: völlige Dunkelheit, auch die Anzeige-LEDs sind aus. Die Kamera bleibt versorgt. Kostet etwa 2 s vor und nach jedem Bild. Für Lumineszenz und sehr lichtschwache, lange Belichtungen. Die Motoren behalten ihre Position.",
  "Complete darkness for luminescence / low-light exposures.":
    "Völlige Dunkelheit für Lumineszenz und lichtschwache Aufnahmen.",
  "Advanced camera and illumination parameters will be shown here. These settings are typically configured once and rarely changed.":
    "Hier stehen die erweiterten Einstellungen von Kamera und Licht. Sie werden meist einmal eingestellt und selten geändert.",

  // src/axon/experiment-designer/DimensionBar.js
  Positions: "Positionen",
  Channels: "Kanäle",
  "Z / Focus": "Z / Fokus",
  "Focus Map": "Fokuskarte",
  Tiling: "Kacheln",
  Output: "Ausgabe",
  "Disable dimension": "Schritt abschalten",
  "Enable dimension": "Schritt einschalten",
  optional: "optional",

  // src/axon/experiment-designer/ExperimentDesigner.js
  "Stitching: {message}": "Zusammensetzen: {message}",
  "Stitching failed: {error}": "Zusammensetzen fehlgeschlagen: {error}",
  "Ashlar stitching complete": "Zusammensetzen mit Ashlar fertig",
  "This run needs about {needText} but only {freeText} is free on {name}.\n\nStart anyway?":
    "Diese Aufnahme braucht etwa {needText}, auf {name} sind aber nur {freeText} frei.\n\nTrotzdem starten?",
  "Nothing to do: no positions and no channels selected. Please enable at least one channel to run at the current position.":
    "Nichts zu tun: keine Positionen und keine Kanäle gewählt. Mindestens einen Kanal einschalten, um an der aktuellen Position aufzunehmen.",
  "No position selected — running at the current stage location instead.":
    "Keine Position gewählt: Die Aufnahme läuft an der aktuellen Stelle des Tischs.",
  "Nothing to do: turn on at least one channel first.":
    "Nichts zu tun: zuerst mindestens einen Kanal einschalten.",
  "Start Experiment failed": "Aufnahme nicht gestartet",
  "Experiment paused": "Aufnahme angehalten",
  "Pause Experiment failed": "Anhalten fehlgeschlagen",
  "Experiment resumed": "Aufnahme fortgesetzt",
  "Resume Experiment failed": "Fortsetzen fehlgeschlagen",
  "Ashlar stitching started": "Zusammensetzen mit Ashlar gestartet",
  "Could not restart stitching: {error}": "Zusammensetzen nicht neu gestartet: {error}",
  "Failed to restart Ashlar stitching": "Zusammensetzen mit Ashlar nicht neu gestartet",
  "Experiment stopped": "Aufnahme gestoppt",
  "Stop Experiment failed": "Stoppen fehlgeschlagen",
  "No position or area is checked in the position list":
    "In der Positionsliste ist keine Position und kein Bereich angekreuzt",
  "2. Channels: turn on at least one channel": "2. Kanäle: mindestens einen Kanal einschalten",
  "8. Output: choose how to save the images": "8. Ausgabe: wählen, wie die Bilder gespeichert werden",
  "Before you start: {startBlockers}": "Vor dem Start: {startBlockers}",
  "Start experiment": "Aufnahme starten",
  "A burst cannot be paused, only stopped": "Eine Bildserie lässt sich nicht anhalten, nur stoppen",
  "Pause experiment": "Aufnahme anhalten",
  "Resume experiment": "Aufnahme fortsetzen",
  "Stop experiment": "Aufnahme stoppen",
  "Before you start:": "Vor dem Start:",
  "+{n} more": "+{n} weitere",
  "Kill the running Ashlar stitching process": "Das laufende Zusammensetzen mit Ashlar abbrechen",
  "Stop Stitching": "Zusammensetzen stoppen",
  "Run Ashlar over the last experiment's tiles. It does not start on its own.":
    "Ashlar über die Kacheln der letzten Aufnahme laufen lassen. Es startet nicht von selbst.",
  "Restart Stitching": "Zusammensetzen neu starten",
  "Stitch Now": "Jetzt zusammensetzen",
  "This dimension is disabled": "Dieser Schritt ist abgeschaltet",
  "Click on the dimension tab to enable it": "Auf den Reiter klicken, um ihn einzuschalten",

  // src/axon/experiment-designer/ExperimentSummary.js
  "XY speed between tiles. Faster scans, more vibration at each stop.":
    "XY-Geschwindigkeit zwischen den Kacheln. Schnellerer Scan, mehr Vibration an jedem Halt.",
  "XY speed": "XY-Tempo",
  instrument: "Gerät",
  Summary: "Zusammenfassung",
  "Z Planes": "Z-Ebenen",
  Timepoints: "Zeitpunkte",
  "Est. Duration": "Dauer (ca.)",
  "Est. Size": "Größe (ca.)",
  "{dataSize} / {freeText} free": "{dataSize} / {freeText} frei",
  "This run needs about {dataSize}, but only {freeText} is free on {name}.":
    "Diese Aufnahme braucht etwa {dataSize}, auf {name} sind aber nur {freeText} frei.",
  "Will not fit": "Passt nicht",
  "no map": "keine Karte",
  "Focus map: {regions}/{regionsB} regions": "Fokuskarte: {regions}/{regionsB} Bereiche",
  "all frames": "alle Bilder",

  // src/axon/experiment-designer/FocusMapDimension.js
  "not validated": "nicht geprüft",
  Disabled: "Aus",
  "{readyCount}/{groupCount} groups mapped ({method})":
    "{readyCount}/{groupCount} Bereiche vermessen ({method})",
  "{rows}×{cols} grid, {method}": "Raster {rows}×{cols}, {method}",
  "Failed to compute focus map": "Fokuskarte nicht berechnet",
  "Failed to clear focus maps": "Fokuskarten nicht gelöscht",
  "Point {pointIndex}: {err}": "Punkt {pointIndex}: {err}",
  "Point {idx}: {err}": "Punkt {idx}: {err}",
  "Measure & fit failed": "Messen und Anpassen fehlgeschlagen",
  "Failed to refit focus map": "Fokuskarte nicht neu angepasst",
  "Enable Focus Mapping": "Fokuskarte verwenden",
  "Measure focus at a grid of positions per scan region, fit a Z surface, and automatically set Z during acquisition.":
    "Den Fokus an einem Raster von Punkten je Scanbereich messen, eine Z-Fläche anpassen und Z bei der Aufnahme danach stellen.",
  "A slide is never quite flat. The focus map measures the focus at a few points before the scan and works out the height in between. It is faster than an autofocus at every position, so it suits large areas.":
    "Ein Objektträger liegt nie ganz eben. Die Fokuskarte misst den Fokus vor dem Scan an einigen Stellen und berechnet die Höhe dazwischen. Das geht schneller als ein Autofokus an jeder Position und passt darum für große Bereiche.",
  "Not needed now: the autofocus of the step \"Z / Focus\" already focuses at every position.":
    "Gerade nicht nötig: Der Autofokus im Schritt „Z / Fokus“ stellt schon an jeder Position scharf.",
  "Show points on wellplate": "Punkte auf der Karte zeigen",
  "Autofocus per position is also on in the Z / Focus tab. Both together are redundant: the focus map already corrects Z at every position. Without the autofocus per position the scan is faster.":
    "Im Schritt „Z / Fokus“ ist auch der Autofokus pro Position an. Beides zusammen ist unnötig: Die Fokuskarte stellt Z schon an jeder Position. Ohne Autofokus pro Position ist der Scan schneller.",
  "Grid — measure {grid} per region": "Raster: {grid} je Bereich messen",
  "Points — measure where I put them": "Punkte: dort messen, wo ich sie setze",
  "One surface is fitted from your points and interpolated onto every region.":
    "Aus den Punkten wird eine Fläche angepasst und auf jeden Bereich übertragen.",
  "Map fitted ✓": "Karte fertig ✓",
  "No map yet": "Noch keine Karte",
  "Manual Focus Points": "Eigene Fokuspunkte",
  "{manualPoints} point(s)": "{manualPoints} Punkt(e)",
  "Pick where the focus is measured. \"Place on Map\" and then click on the plate map (any drawing mode, also with a freehand region; Shift+click works too): XY comes from the click, Z is measured by autofocus in \"Measure Z & Fit\". \"Add Current Position\" takes the stage XYZ as it is.":
    "Festlegen, wo der Fokus gemessen wird. „Auf der Karte setzen“ und dann auf die Karte klicken (mit jedem Werkzeug, auch bei einem Freihandbereich; Umschalt+Klick geht auch): XY kommt vom Klick, Z misst der Autofokus bei „Z messen und anpassen“. „Aktuelle Position hinzufügen“ nimmt XYZ des Tischs, wie es ist.",
  "Go to this position": "Zu dieser Position fahren",
  "Use current stage Z": "Aktuelles Z des Tischs verwenden",
  "Autofocus here (measure Z)": "Hier autofokussieren (Z messen)",
  "Click on the wellplate / sample map to drop focus points. Only XY is recorded — Z is measured by autofocus when you press \"Measure Z & Fit\". Click \"Stop Placing\" when done.":
    "Auf die Karte klicken, um Fokuspunkte zu setzen. Gemerkt wird nur XY; Z misst der Autofokus bei „Z messen und anpassen“. Zum Schluss „Setzen beenden“ klicken.",
  "Stop Placing": "Setzen beenden",
  "Place on Map": "Auf der Karte setzen",
  "Add Current Position": "Aktuelle Position hinzufügen",
  "Drive to each point, autofocus to measure Z, then fit and enable the manual map":
    "Jeden Punkt anfahren, Z mit dem Autofokus messen, dann die Karte anpassen und einschalten",
  "Measure Z & Fit": "Z messen und anpassen",
  "Fit using the Z values already in the table (no autofocus)":
    "Mit den Z-Werten aus der Tabelle anpassen (ohne Autofokus)",
  "Failed to fit from manual points": "Anpassen an die eigenen Punkte fehlgeschlagen",
  "Fit from Points": "Aus Punkten anpassen",
  "Clear Points": "Punkte löschen",
  "Grid Rows": "Zeilen",
  "Grid Cols": "Spalten",
  "At least 3 points are needed for a tilted plane, and they must not lie on one line — below that the map is a flat Z.":
    "Für eine geneigte Ebene sind mindestens 3 Punkte nötig, die nicht auf einer Linie liegen; mit weniger ist die Karte ein festes Z.",
  "3 points give a tilted plane; 4 or more are needed for a curved surface.":
    "3 Punkte ergeben eine geneigte Ebene; für eine gewölbte Fläche sind es 4 oder mehr.",
  "{rows} points per region — enough for a {method} surface.":
    "{rows} Punkte je Bereich: genug für eine Fläche mit {method}.",
  "Fit per region": "Je Bereich anpassen",
  "Add margin": "Rand hinzufügen",
  "Planned Grid Points": "Geplante Rasterpunkte",
  "{keptPlannedPoints} point(s)": "{keptPlannedPoints} Punkt(e)",
  "{removedPlannedCount} removed": "{removedPlannedCount} entfernt",
  "Positions \"Automatic Measure and Fit\" will visit (one {rows}×{cols} grid per scan region), shown as crosses on the plate map. Remove points that should not be measured (e.g. outside the sample) before starting the scan; a region with all points removed is skipped.":
    "Diese Punkte fährt „Automatisch messen und anpassen“ an (ein Raster {rows}×{cols} je Scanbereich); auf der Karte sind es Kreuze. Punkte, die nicht gemessen werden sollen (etwa neben der Probe), vor dem Start entfernen; ein Bereich ohne Punkte wird ausgelassen.",
  "No scan areas selected yet — select positions on the plate map first.":
    "Noch keine Scanbereiche: zuerst auf der Plattenkarte Positionen wählen.",
  Region: "Bereich",
  "Move stage to this XY": "Tisch zu diesem XY fahren",
  "Remove this point from the automatic scan": "Diesen Punkt aus der Messung nehmen",
  "Restore All ({removedPlannedCount})": "Alle zurückholen ({removedPlannedCount})",
  "Focus mapping uses the autofocus of the Z / Focus tab: range, step, algorithm and channel are set there.":
    "Die Fokuskarte nutzt den Autofokus aus dem Schritt „Z / Fokus“: Bereich, Schrittweite, Verfahren und Kanal werden dort eingestellt.",
  "Per-Channel Z Offsets": "Z-Versatz je Kanal",
  "{channelOffsetEntries} channel(s)": "Kanäle: {channelOffsetEntries}",
  "Add a Z offset per illumination channel to compensate for chromatic focal shift. The offset is added on top of the interpolated Z from the focus map.":
    "Je Lichtkanal ein Z-Versatz, um den farbabhängigen Fokus auszugleichen. Er kommt zum Z der Fokuskarte hinzu.",
  "No illumination sources detected. Start the experiment setup first.":
    "Keine Lichtquellen gefunden. Zuerst die Aufnahme einrichten.",
  "Fit Method": "Anpassung",
  Spline: "Spline",
  RBF: "RBF",
  Constant: "Konstant",
  Smoothing: "Glättung",
  "Z Offset (µm)": "Z-Versatz (µm)",
  "Settle (ms)": "Beruhigung (ms)",
  "Clamp Z": "Z begrenzen",
  "Z Min": "Z min.",
  "Z Max": "Z max.",
  "Apply Z correction during scan": "Z beim Scan nach der Karte stellen",
  "Disabled in manual map mode — use 'Fit from Points' instead":
    "Bei eigenen Punkten nicht verfügbar: „Aus Punkten anpassen“ verwenden",
  "Measuring...": "Wird gemessen …",
  "Automatic Measure and Fit": "Automatisch messen und anpassen",
  Interrupt: "Abbrechen",
  "Clear All": "Alle löschen",
  "Save all focus maps to disk (~/ ImSwitch/focus_maps). Allows reuse across sessions.":
    "Alle Fokuskarten speichern (~/ImSwitch/focus_maps), um sie später wieder zu verwenden.",
  "Saved {count} focus map(s) to {path}": "{count} Fokuskarte(n) gespeichert unter {path}",
  "Failed to save focus maps": "Fokuskarten nicht gespeichert",
  "Save Maps": "Karten speichern",
  "Load previously saved focus maps from disk (~/ ImSwitch/focus_maps).":
    "Gespeicherte Fokuskarten laden (~/ImSwitch/focus_maps).",
  "Loaded {loadedCount} focus map(s) from {path}": "{loadedCount} Fokuskarte(n) geladen aus {path}",
  "Failed to load focus maps": "Fokuskarten nicht geladen",
  "Load Maps": "Karten laden",
  "Focus Map Results": "Ergebnisse der Fokuskarte",
  "Fit Statistics": "Güte der Anpassung",
  "Method:": "Verfahren:",
  " (fallback)": " (Ersatz)",
  "Points:": "Punkte:",
  "MAE:": "Mittlerer Fehler:",
  "not enough points to validate": "zu wenige Punkte zum Prüfen",
  "Max Error:": "Größter Fehler:",
  "Z Range:": "Z-Bereich:",
  "Residuals (std):": "Abweichung (Std.):",
  "Fallback Reason:": "Grund für den Ersatz:",
  "Focus Map Preview – {groupId}": "Vorschau der Fokuskarte – {groupId}",

  // src/axon/experiment-designer/FocusMapVisualization.js
  "No focus map data to display.": "Keine Daten der Fokuskarte vorhanden.",
  "Click on the heatmap to move the stage to that XY position.":
    "Auf die Karte klicken: Der Tisch fährt zu dieser XY-Position.",
  "Z range:": "Z-Bereich:",

  // src/axon/experiment-designer/LastScanBar.js
  "1 frame in {time}": "1 Aufnahme in {time}",
  "{n} frames in {time}": "{n} Aufnahmen in {time}",
  "1 image": "1 Bild",
  "{n} images": "{n} Bilder",
  "Last scan {run}": "Letzter Scan {run}",
  "Open image": "Bild öffnen",
  "Show in File Manager": "In „Dateien“ zeigen",

  // src/axon/experiment-designer/MeasuredFocusPoints.js
  "Measured Focus Points": "Gemessene Fokuspunkte",
  "{n} point(s)": "{n} Punkt(e)",
  "Points measured by autofocus during focus map computation. Use \"Go To\" to move the stage, edit Z to fine-tune, and \"Refit\" to update the surface.":
    "Vom Autofokus für die Fokuskarte gemessene Punkte. Den Tisch hinfahren lassen, Z von Hand verfeinern und mit „Neu anpassen“ die Fläche erneuern.",
  "{pts} pts": "{pts} Pkt.",
  Refit: "Neu anpassen",
  Actions: "Aktionen",
  "Move stage to this XYZ position": "Tisch zu dieser XYZ-Position fahren",
  "Run autofocus at this XY, update Z": "An diesem XY autofokussieren und Z übernehmen",
  "Step Z up (+5 µm)": "Z erhöhen (+5 µm)",
  "Step Z down (−5 µm)": "Z verringern (−5 µm)",
  "Set this point's Z to current stage Z": "Z dieses Punkts auf das aktuelle Z setzen",
  "Set this point's XYZ to current stage position": "XYZ dieses Punkts auf die aktuelle Tischposition setzen",
  "Delete this point and refit the surface from the remaining points":
    "Diesen Punkt löschen und die Fläche aus den übrigen neu anpassen",
  "Showing {maxVisible} of {pts} points": "{maxVisible} von {pts} Punkten",
  "Show More": "Mehr zeigen",
  Collapse: "Einklappen",

  // src/axon/experiment-designer/ObjectiveDimension.js
  "slot {n}": "Platz {n}",
  "Objective Lens": "Objektiv",
  "The channels have an exposure of their own for this objective ({exposures} ms). It is kept for this one only.":
    "Die Kanäle haben für dieses Objektiv eine eigene Belichtung ({exposures} ms). Sie gilt nur für dieses.",
  "Each objective was last used at: {list}.": "Zuletzt verwendet: {list}.",
  "Follow the objective": "Dem Objektiv folgen",
  "The channels follow the objective: each one is imaged with the exposure and gain it was last used with":
    "Die Kanäle folgen dem Objektiv: Jedes nimmt mit der Belichtung und Verstärkung auf, mit der es zuletzt benutzt wurde",

  // src/middleware/changeLens.js
  "{lens}: the acquisition channels are back at the exposure set for this lens, {now} ms.":
    "{lens}: Die Kanäle der Aufnahme haben wieder die Belichtung für dieses Objektiv, {now} ms.",
  "{lens}: the acquisition channels now follow the camera's exposure. The {before} ms were set for the other lens.":
    "{lens}: Die Kanäle der Aufnahme folgen jetzt der Belichtung der Kamera. Die {before} ms galten für das andere Objektiv.",
  "{lens}: the acquisition channels now follow the camera, last used with this lens at {last} ms. The {before} ms were set for the other lens.":
    "{lens}: Die Kanäle der Aufnahme folgen jetzt der Kamera, mit diesem Objektiv zuletzt {last} ms. Die {before} ms galten für das andere Objektiv.",

  // src/utils/lazyPage.jsx
  "This page could not be loaded: ImSwitch does not answer, or the web app was updated meanwhile.":
    "Diese Seite konnte nicht geladen werden: ImSwitch antwortet nicht, oder die Web-App wurde inzwischen aktualisiert.",

  // src/axon/experiment-designer/OutputDimension.js
  "Individual TIFFs": "Einzelne TIFFs",
  "Stitched OME-TIFF": "Zusammengesetztes OME-TIFF",
  Active: "Aktiv",
  "Trigger Mode": "Auslöser",
  Recommended: "Empfohlen",
  "Pixel Size": "Pixelgröße",
  "Maximum Shift": "Größte Verschiebung",
  "Align Channel": "Kanal zum Ausrichten",
  Metadata: "Metadaten",

  // src/axon/experiment-designer/PositionsDimension.js
  "{checkedCount} of {pointCount} positions": "{checkedCount} von {pointCount} Positionen",
  "1 position": "1 Position",
  "Added position: X={x}, Y={y}": "Position hinzugefügt: X={x}, Y={y}",
  "Moving stage to {name} (incl. Z)": "Tisch fährt zu {name} (mit Z)",
  position: "Position",
  "Moving stage to {name} (XY only)": "Tisch fährt zu {name} (nur XY)",
  "All positions cleared": "Alle Positionen gelöscht",
  "No positions to save": "Keine Positionen zum Speichern",
  "Saved {pointList} positions to CSV": "{pointList} Positionen als CSV gespeichert",
  "CSV file is empty or has no data rows": "Die CSV-Datei ist leer oder enthält keine Datenzeilen",
  "CSV must have 'x' and 'y' columns": "Die CSV-Datei braucht die Spalten „x“ und „y“",
  "Imported {newPoints} position(s) — appended to {pointList} existing.":
    "{newPoints} Position(en) importiert und an {pointList} vorhandene angehängt.",
  "Failed to parse CSV file": "CSV-Datei nicht lesbar",
  "Select positions on the Plate Map. They appear here at once: edit the name and X/Y/Z below, or drive the stage to a row. Only checked rows are scanned.":
    "Positionen auf der Plattenkarte wählen. Sie erscheinen sofort hier: Name und X/Y/Z unten ändern oder den Tisch zu einer Zeile fahren. Gescannt werden nur angekreuzte Zeilen.",
  "Add Current Stage Position": "Aktuelle Tischposition hinzufügen",
  "Export all positions to a CSV file on disc": "Alle Positionen als CSV-Datei speichern",
  "Export (CSV)": "Exportieren (CSV)",
  "Import positions from a CSV file and append them to the current list":
    "Positionen aus einer CSV-Datei lesen und an die Liste anhängen",
  "Import (append)": "Importieren (anhängen)",
  "{checkedCount} of {pointList} to scan": "{checkedCount} von {pointList} werden gescannt",
  "Even brightness: picture of clear glass before the scan, at X {x}, Y {y} µm (9 fields)":
    "Gleichmäßige Helligkeit: Bild von klarem Glas vor dem Scan, bei X {x}, Y {y} µm (9 Bildfelder)",
  "Move the stage to the glass spot (XY)": "Tisch zur Glasstelle fahren (XY)",
  "the glass spot": "der Glasstelle",
  "Take the glass spot here, where the stage is": "Glasstelle hier nehmen, wo der Tisch steht",
  "Forget the glass spot": "Glasstelle verwerfen",
  "Scan all / none": "Alle / keine scannen",
  "Scan all or none": "Alle oder keine scannen",
  "Scan {name}": "{name} scannen",
  "row {idx}": "Zeile {idx}",
  "Move stage here — XY only (keeps current focus)": "Tisch hierher fahren, nur XY (Fokus bleibt)",
  "Move stage here — including Z": "Tisch hierher fahren, mit Z",
  "Remove position": "Position entfernen",
  "Clear all positions?": "Alle Positionen löschen?",
  "This removes all {pointList} positions and areas from the experiment. This cannot be undone.":
    "Das entfernt alle {pointList} Positionen und Bereiche aus der Aufnahme. Es lässt sich nicht rückgängig machen.",
  "Don't ask me again": "Nicht mehr fragen",

  // src/axon/experiment-designer/RunProgress.js
  "{done} / {totalSteps} steps": "{done} / {totalSteps} Schritte",

  // src/axon/experiment-designer/TilingDimension.js
  "X/Y Overlap {overlapPercent}%": "X/Y-Überlappung {overlapPercent} %",
  "Tile Overlap": "Überlappung der Kacheln",
  "Set the overlap between adjacent tiles. Higher overlap improves stitching quality but increases acquisition time.":
    "Überlappung benachbarter Kacheln. Mehr Überlappung verbessert das Zusammensetzen, verlängert aber die Aufnahme.",
  "Minimal (10%)": "Wenig (10 %)",
  "Standard (20%)": "Standard (20 %)",
  "High (30%)": "Viel (30 %)",
  "Scan Pattern": "Scanmuster",
  Raster: "Zeilenweise",
  "Same direction each row": "Jede Zeile in gleicher Richtung",
  Snake: "Schlange",
  "Alternating direction (faster)": "Wechselnde Richtung (schneller)",
  "Stage & Z Behaviour": "Verhalten von Tisch und Z",
  "Return to origin after scan": "Nach dem Scan zum Anfang zurück",
  "When the scan finishes, move the stage back to the XYZ position it was at before the scan started.":
    "Nach dem Scan fährt der Tisch zu der XYZ-Position zurück, an der er vor dem Start stand.",
  "Override per-group Z with current Z": "Aktuelles Z statt des Z der Bereiche",
  "Disabled while a focus map is active – the focus map drives Z.":
    "Aus, solange eine Fokuskarte aktiv ist: Sie stellt Z.",
  "Ignore each area's stored Z and use the microscope's current Z for every position (e.g. after re-focusing).":
    "Das gespeicherte Z der Bereiche ignorieren und überall das aktuelle Z des Mikroskops nehmen (etwa nach neuem Fokussieren).",
  Stitching: "Zusammensetzen",
  "Pixel Size (µm/px)": "Pixelgröße (µm/px)",
  "Independent X/Y overlap (advanced)": "Überlappung für X und Y getrennt (erweitert)",
  "Width Overlap": "Überlappung in der Breite",
  "Horizontal overlap between adjacent tiles. Negative values create gaps, positive values overlap for stitching.":
    "Waagerechte Überlappung benachbarter Kacheln. Negative Werte lassen Lücken, positive überlappen zum Zusammensetzen.",
  "Negative = gap, Positive = overlap": "Negativ = Lücke, positiv = Überlappung",
  "Height Overlap": "Überlappung in der Höhe",
  "Vertical overlap between adjacent tiles. Negative values create gaps, positive values overlap for stitching.":
    "Senkrechte Überlappung benachbarter Kacheln. Negative Werte lassen Lücken, positive überlappen zum Zusammensetzen.",
  "XY Speed": "XY-Geschwindigkeit",
  "Speed of XY stage movement between tiles. Lower speeds reduce vibration but increase total scan time.":
    "Geschwindigkeit des Tischs zwischen den Kacheln. Langsamer gibt weniger Vibration, aber einen längeren Scan.",
  "This instrument ({instrumentSpeed})": "Dieses Gerät ({instrumentSpeed})",
  "⚠ Faster than this instrument was tested at ({instrumentSpeed}): the stage may lose steps and positioning accuracy.":
    "⚠ Schneller, als dieses Gerät getestet ist ({instrumentSpeed}): Der Tisch kann Schritte und Genauigkeit verlieren.",
  "Z Speed": "Z-Geschwindigkeit",
  "Speed of Z stage movement during focus steps. Use lower values to minimize mechanical vibration.":
    "Geschwindigkeit von Z bei Fokusschritten. Kleinere Werte geben weniger Vibration.",
  "XY Acceleration": "XY-Beschleunigung",
  "Acceleration of the XY stage. Lower values ramp the stage up/down more gently, reducing vibration at the cost of slightly longer moves.":
    "Beschleunigung des XY-Tischs. Kleinere Werte fahren sanfter an und ab: weniger Vibration, etwas längere Fahrten.",
  "Z Acceleration": "Z-Beschleunigung",
  "Acceleration of the Z stage during focus moves. Lower values reduce mechanical vibration before exposure.":
    "Beschleunigung von Z beim Fokussieren. Kleinere Werte geben weniger Vibration vor der Belichtung.",

  // src/axon/experiment-designer/TimeDimension.js
  "Max speed": "So schnell wie möglich",
  "until stopped": "bis Stopp",
  "Single timepoint": "Ein Zeitpunkt",
  "Period {interval}s · {count} timepoints": "Alle {interval} s · {count} Zeitpunkte",
  "0 (max speed)": "0 (so schnell wie möglich)",
  "Estimated minimum duration:": "Geschätzte Mindestdauer:",
  "(Actual scan may take longer due to stage movement, autofocus, and acquisition time)":
    "(Durch Tischbewegung, Autofokus und Aufnahmezeit kann es länger dauern)",
  "Period (time between acquisitions)": "Abstand (Zeit zwischen den Aufnahmen)",
  Period: "Abstand",
  seconds: "Sekunden",
  "Time between the start of one acquisition and the start of the next. If the acquisition takes longer than the period, the next one starts immediately.":
    "Zeit vom Beginn einer Aufnahme bis zum Beginn der nächsten. Dauert eine Aufnahme länger, beginnt die nächste sofort.",
  "Record every camera frame": "Jedes Kamerabild aufnehmen",
  "When to stop": "Ende",
  "Until stopped": "Bis Stopp",
  Seconds: "Sekunden",
  "One position, one plane and one channel: the camera runs at full speed into one file and the light stays on meanwhile. A shorter exposure and a smaller camera region give more frames per second; OME-TIFF (Output) keeps up with faster cameras than OME-Zarr. With several positions, planes or channels, \"Frames\" takes them one by one as before; the other two need a single one.":
    "Eine Position, eine Ebene und ein Kanal: Die Kamera läuft mit vollem Tempo in eine Datei, und das Licht bleibt an. Kürzere Belichtung und ein kleinerer Kameraausschnitt geben mehr Bilder pro Sekunde; OME-TIFF (Ausgabe) hält mit schnelleren Kameras mit als OME-Zarr. Bei mehreren Positionen, Ebenen oder Kanälen nimmt „Bilder“ sie wie bisher nacheinander auf; die beiden anderen brauchen genau eine.",
  "Number of Timepoints": "Zahl der Zeitpunkte",
  "Duration Calculator": "Dauer berechnen",
  "First acquisition": "Erste Aufnahme",
  "Last acquisition": "Letzte Aufnahme",
  "Total frames": "Bilder insgesamt",
  "Autofocus every N rounds": "Autofokus alle N Runden",
  "Run autofocus only every Nth timepoint/round to correct focus drift during long time-lapses (1 = every round). Skipped rounds reuse the last measured focus offset. Requires autofocus to be enabled in the Z/Focus dimension.":
    "Autofokus nur in jeder N-ten Runde, um die Fokusdrift bei langen Zeitreihen auszugleichen (1 = jede Runde). Dazwischen gilt der zuletzt gemessene Versatz. Dafür muss der Autofokus im Schritt „Z / Fokus“ an sein.",
  "Run autofocus at this round interval": "Autofokus in diesem Rundenabstand",
  "Drift Correction": "Driftkorrektur",
  "Compensate for XY drift between timepoints (coming soon)":
    "XY-Drift zwischen den Zeitpunkten ausgleichen (kommt noch)",
  "Channel-specific Timing": "Zeiten je Kanal",
  "Different intervals per channel (coming soon)": "Verschiedene Abstände je Kanal (kommt noch)",

  // src/axon/experiment-designer/WriterStatusLine.js
  "Imaging waits: free memory is below the {reserve} MB reserve until the writer catches up ({n} frames queued).":
    "Die Aufnahme wartet, bis das Schreiben aufgeholt hat: Der freie Arbeitsspeicher liegt unter der Reserve von {reserve} MB ({n} Bilder in der Warteschlange).",
  "{n} frames{size} wait in memory to be written to disk.":
    "{n} Bilder{size} warten im Arbeitsspeicher auf das Schreiben.",
  "now {what}": "jetzt {what}",
  "Writing {n} stitched images in the background{now}. You can start the next run meanwhile.":
    "{n} zusammengesetzte Bilder werden im Hintergrund geschrieben{now}. Die nächste Aufnahme kann schon starten.",
  "Writing 1 stitched image in the background{now}. You can start the next run meanwhile.":
    "1 zusammengesetztes Bild wird im Hintergrund geschrieben{now}. Die nächste Aufnahme kann schon starten.",
  "{time} for the disk": "{time} auf das Laufwerk",
  "{time} for the writer": "{time} auf das Schreiben",
  "{time} for free memory": "{time} auf freien Arbeitsspeicher",
  "Imaging waited {waits} in this run.": "In diesem Lauf wartete die Aufnahme {waits}.",
  and: "und",
  "The disk is slower than the camera, so the stage waits. Fewer outputs (one format) or a USB SSD as data folder keep it moving.":
    "Das Laufwerk ist langsamer als die Kamera, deshalb wartet der Tisch. Mit nur einem Format oder einer USB-SSD als Datenordner bleibt er in Bewegung.",
  "Stitched image failed: {error}": "Zusammengesetztes Bild fehlgeschlagen: {error}",

  // src/axon/experiment-designer/ZFocusDimension.js
  "Single Z": "Ein Z",
  "Autofocus (HW)": "Autofokus (Hardware)",
  "Autofocus (SW)": "Autofokus (Software)",
  "Z-Stack ({zStackSteps} planes)": "Z-Stapel ({zStackSteps} Ebenen)",
  "Z-Stack + AF ({zStackSteps} planes)": "Z-Stapel + AF ({zStackSteps} Ebenen)",
  "Failed to get current focus value. Make sure FocusLock measurement is running.":
    "Aktueller Fokuswert nicht lesbar. Läuft die Messung des Fokushalters?",
  "The focus map is on: it already corrects Z at every XY position, so autofocus per position on top is redundant. \"Single Z\" or \"Z-Stack\" is enough.":
    "Die Fokuskarte ist an und stellt Z schon an jeder XY-Position; ein zusätzlicher Autofokus pro Position ist unnötig. „Ein Z“ oder „Z-Stapel“ genügt.",
  "Select Offset": "Z bei der Aufnahme",
  "Acquire at current Z position only": "Nur beim aktuellen Z aufnehmen",
  "Find optimal focus before each acquisition": "Vor jeder Aufnahme den besten Fokus suchen",
  "Z-Stack": "Z-Stapel",
  "Acquire multiple Z planes": "Mehrere Z-Ebenen aufnehmen",
  "Z-Stack + Autofocus": "Z-Stapel + Autofokus",
  "Autofocus, then acquire Z-stack at each position": "An jeder Position erst Autofokus, dann Z-Stapel",
  "Z-Stack Settings": "Einstellungen des Z-Stapels",
  "First/Last are shown as absolute Z once anchored (see below), but always count as offsets from each tile's own Z.":
    "Nach dem Verankern (siehe unten) stehen „Erste“ und „Letzte“ als absolutes Z da, zählen aber immer als Versatz zum Z jeder Kachel.",
  " With Focus Map enabled, this offset is applied on top of the per-position interpolated Z.":
    " Mit Fokuskarte kommt dieser Versatz zum Z der Karte an jeder Position hinzu.",
  " The stack is centred on the Z origin at each scan position.":
    " Der Stapel liegt mittig um das Z jeder Scanposition.",
  "{n} planes": "{n} Ebenen",
  "Range:": "Bereich:",
  "Step:": "Schritt:",
  "Autofocus Settings": "Einstellungen des Autofokus",
  "Software: Z-sweep autofocus (scans through Z positions). Hardware: One-shot autofocus using FocusLock controller.":
    "Software: Autofokus mit Z-Durchlauf. Hardware: einmaliger Autofokus mit dem Fokushalter (FocusLock).",
  Software: "Software",
  "Hardware (FocusLock One-Shot)": "Hardware (FocusLock, einmalig)",
  "Autofocus every N positions": "Autofokus alle N Positionen",
  "1 = autofocus at every XY position (most accurate, slowest, most photobleaching). Higher values autofocus at every Nth position and reuse the last measured Z offset in between — best when drift is slow or global (e.g. thermal). Set it above the total number of positions to autofocus only once per round.":
    "1 = Autofokus an jeder XY-Position (am genauesten, am langsamsten, bleicht am meisten aus). Bei höheren Werten nur an jeder N-ten Position; dazwischen gilt der zuletzt gemessene Z-Versatz. Gut, wenn die Drift langsam oder überall gleich ist (etwa durch Wärme). Größer als die Zahl der Positionen: nur einmal pro Runde.",
  "Apply focus result as global Z offset": "Fokus als Z-Versatz für alle übernehmen",
  "When on, the measured focus updates the Z reference for the acquired frames. Turn off to only move the stage during autofocus without shifting the acquisition Z.":
    "An: Der gemessene Fokus gilt als neues Z für die Aufnahmen. Aus: Z bewegt sich nur für den Autofokus, das Z der Aufnahme bleibt.",
  "Software Method": "Verfahren (Software)",
  "Z-Sweep: scans through a range of Z positions and fits a Gaussian. Hill Climbing: iteratively searches for peak contrast by gradient ascent (faster, fewer images).":
    "Z-Durchlauf: fährt einen Z-Bereich ab und passt eine Gaußkurve an. Schrittweise zum Maximum: sucht in kleinen Schritten den höchsten Kontrast (schneller, weniger Bilder).",
  "Max Attempts": "Höchstzahl Versuche",
  "Maximum number of hardware autofocus attempts before giving up. Increase if your sample has weak reflections.":
    "So oft versucht es der Hardware-Autofokus, bevor er aufgibt. Erhöhen, wenn die Probe schwach reflektiert.",
  "Target Focus Setpoint": "Sollwert des Fokus",
  "Enter the target focus value manually or poll the current value from FocusLock controller":
    "Den Sollwert eintragen oder den aktuellen Wert des Fokushalters holen",
  "📊 Poll Current": "📊 Aktuellen holen",
  "Illumination Channel": "Lichtkanal",
  "Select which illumination source to use during autofocus. 'Auto' uses the currently active channel.":
    "Lichtquelle für den Autofokus. „Auto“ nimmt den gerade aktiven Kanal.",
  "Auto (use active channel)": "Auto (aktiver Kanal)",
  "Crop Size (px)": "Ausschnitt (px)",
  "Static Offset (μm)": "Fester Versatz (µm)",
  "Range and step from the objective": "Bereich und Schrittweite nach dem Objektiv",
  "Range (±μm)": "Bereich (±µm)",
  "Resolution (μm)": "Schrittweite (µm)",
  "Initial Step (μm)": "Erster Schritt (µm)",
  "Min Step (μm)": "Kleinster Schritt (µm)",
  "Step Reduction Factor": "Verkleinerungsfaktor",
  "💡 Note: the scan pattern (snake or raster) is set in the Tiling step.":
    "💡 Das Scanmuster (Schlange oder zeilenweise) wird im Schritt „Kacheln“ eingestellt.",

  // src/axon/experiment-designer/ZStackPanel.js
  "Anchored @ {anchorZ} µm": "Verankert bei {anchorZ} µm",
  "Not yet anchored": "Noch nicht verankert",
  "Anchor First/Last/slices to the current stage Z, preserving today's absolute positions.":
    "Erste, Letzte und Ebenen am aktuellen Z des Tischs verankern; die absoluten Positionen bleiben.",
  "Re-anchor to current Z": "Am aktuellen Z neu verankern",
  "Global Z Offset": "Z-Versatz für alle",
  "Shift stack down {nudgeStep} µm": "Stapel um {nudgeStep} µm nach unten schieben",
  "Shift stack up {nudgeStep} µm": "Stapel um {nudgeStep} µm nach oben schieben",
  "Shifts First/Last (and any individual slices) together — use if the sample has moved in Z.":
    "Verschiebt Erste und Letzte (und einzelne Ebenen) gemeinsam, wenn sich die Probe in Z bewegt hat.",
  "\"Override per-group Z with current Z\" is enabled (Tiling tab). This range is still applied as an offset — it will be centred on whatever Z each position is overridden to.":
    "„Aktuelles Z statt des Z der Bereiche“ ist an (Schritt „Kacheln“). Dieser Bereich gilt weiter als Versatz, nun um das aktuelle Z.",
  Range: "Bereich",
  "Individual Slices": "Einzelne Ebenen",
  Table: "Tabelle",
  "First (µm)": "Erste (µm)",
  "Set First": "Erste setzen",
  "Last (µm)": "Letzte (µm)",
  "Set Last": "Letzte setzen",
  Slices: "Ebenen",
  "Interval (µm)": "Abstand (µm)",
  "Keep fixed when First/Last change": "Bleibt gleich, wenn Erste/Letzte sich ändern",
  Interval: "Abstand",
  "Position (µm)": "Position (µm)",
  "Add current Z as slice": "Aktuelles Z als Ebene hinzufügen",
  "No slices yet — move the stage and click \"Add current Z as slice\".":
    "Noch keine Ebenen: Z verfahren und „Aktuelles Z als Ebene hinzufügen“ klicken.",
  "Offset (µm)": "Versatz (µm)",
  "Absolute (µm)": "Absolut (µm)",
  "No slices yet — use \"Add row\" below.": "Noch keine Ebenen: unten „Zeile hinzufügen“.",
  "Add row": "Zeile hinzufügen",

  // src/axon/experiment-designer/ZStackVisualization.js
  "Z-stack focus position within the sample": "Lage des Z-Stapels in der Probe",
  First: "Erste",
  Last: "Letzte",

  // src/axon/useTrayOverview.js
  "slide {n}": "Objektträger {n}",
  "slides {n}": "Objektträger {n}",
  "Overview of {slides}": "Übersicht von {slides}",
  "{what} taken from 1 stage position in {seconds} s.":
    "{what} aus 1 Tischposition in {seconds} s aufgenommen.",
  "{what} taken from {n} stage positions in {seconds} s.":
    "{what} aus {n} Tischpositionen in {seconds} s aufgenommen.",
  "{n} % of the slides never lie on lit background and stay black.":
    "{n} % der Fläche liegen nie vor hellem Hintergrund und bleiben schwarz.",
  prescan: "Vorscan",
  "last scan": "letzten Scan",
  "The overview already lies on the microscope's {what} ({n} µm off).":
    "Die Übersicht liegt schon auf dem {what} des Mikroskops (Abstand {n} µm).",
  "The overview was {n} mm off the microscope's {what} and now lies on it (moved X {x}, Y {y}). New overviews are placed the same way.":
    "Die Übersicht lag {n} mm neben dem {what} des Mikroskops und liegt jetzt darauf (verschoben um X {x}, Y {y}). Neue Übersichten werden genauso gelegt.",
  "The overview picture failed.": "Das Übersichtsbild ist fehlgeschlagen.",
  "Lining up the overview failed.": "Das Ausrichten der Übersicht ist fehlgeschlagen.",

  // src/axon/wellplate2/WellPlateWorkspace.jsx
  "WellPlate workspace": "Arbeitsbereich der Aufnahme",
  "<b>One viewport at a time</b> (plate map, camera, overview, 3D twin) next to the <b>experiment</b>, so you configure while you watch the sample. On small screens the switch at the top flips between the two.":
    "<b>Immer eine Ansicht</b> (Plattenkarte, Kamera, Übersicht, 3D-Zwilling) neben der <b>Aufnahme</b>: einstellen und dabei die Probe sehen. Auf kleinen Bildschirmen wechselt der Schalter oben zwischen beiden.",
  Viewports: "Ansichten",
  "Switch the left side here: plate map, camera feed, stitched overview, or the 3D stage twin.":
    "Hier wechselt die linke Seite: Plattenkarte, Kamerabild, Übersicht oder 3D-Zwilling des Tischs.",
  "Plate Map": "Plattenkarte",
  "Select positions, draw scan areas and move the camera. Selections appear in the experiment's <b>Positions</b> list instantly — no tab switching.":
    "Positionen wählen, Scanbereiche zeichnen und die Kamera bewegen. Die Auswahl steht sofort in der Liste <b>Positionen</b> der Aufnahme.",
  "Camera feed": "Kamerabild",
  "The live <b>widefield</b> camera — auto-selected when you open this tab.":
    "Das Livebild der <b>Mikroskopkamera</b>; sie wird beim Öffnen dieses Tabs von selbst gewählt.",
  "The <b>overview camera</b> live, its calibration, and lining it up with the microscope. <b>New overview</b> under the Plate Map takes the picture of the slides.":
    "Die <b>Übersichtskamera</b> live, ihre Kalibrierung und das Ausrichten am Mikroskop. <b>Neue Übersicht</b> unter der Plattenkarte nimmt das Bild der Objektträger auf.",
  "3D Twin": "3D-Zwilling",
  "A live 3D model of the stage position.": "Ein 3D-Modell, das die Tischposition live zeigt.",
  Experiment: "Aufnahme",
  "Channels, Z, time, tiling, output — and <b>Start / Stop</b>. Always visible so the map and the parameters stay side by side.":
    "Kanäle, Z, Zeit, Kacheln, Ausgabe und <b>Start / Stopp</b>. Immer sichtbar, damit Karte und Einstellungen nebeneinander stehen.",
  "You're set": "Fertig",
  "Explore at your own pace — reopen this tour any time from the <b>ⓘ</b> button.":
    "Jetzt in Ruhe ausprobieren. Der Rundgang lässt sich mit <b>ⓘ</b> jederzeit wieder öffnen.",
  "Pan/zoom plate map. Select positions, draw scan areas, move the camera — selections flow straight into the experiment on the right.":
    "Karte zum Verschieben und Zoomen. Positionen wählen, Scanbereiche zeichnen, die Kamera bewegen; die Auswahl geht direkt in die Aufnahme rechts.",
  "Live widefield camera (auto-selected here) and capture controls.":
    "Livebild der Mikroskopkamera (hier von selbst gewählt) und Aufnahmetasten.",
  "The overview camera live (double-click to go there), its calibration, and lining it up with the microscope. \"New overview\" under the Plate Map takes the picture of the slides.":
    "Die Übersichtskamera live (Doppelklick fährt hin), ihre Kalibrierung und das Ausrichten am Mikroskop. „Neue Übersicht“ unter der Plattenkarte nimmt das Bild der Objektträger auf.",
  "FRAME digital twin: live XYZA stage readout, layer toggles and axis mapping.":
    "Digitaler Zwilling des FRAME: Tischposition XYZA live, Ebenen und Achsenzuordnung.",
  "Focus lock mini-controller (hold focus during long acquisitions).":
    "Fokushalter (hält den Fokus bei langen Aufnahmen).",
  "Connection settings and live camera/stage position readout.":
    "Verbindung und aktuelle Position von Kamera und Tisch.",
  "Take a quick tour of the WellPlate workspace": "Kurzer Rundgang durch den Arbeitsbereich",
  "Workspace pane": "Teil des Arbeitsbereichs",

  // src/components/FocusLockMiniController.js
  "Focus Status": "Fokusstatus",
  "Current Focus: {currentFocusValue}": "Aktueller Fokus: {currentFocusValue}",
  "Status: {status}": "Status: {status}",
  Setpoint: "Sollwert",
  "Set Setpoint": "Sollwert setzen",
  "Use Current Focus as Setpoint": "Aktuellen Fokus als Sollwert",
  "Current SetPoint: {setPoint}": "Aktueller Sollwert: {setPoint}",
  "Latest Image": "Letztes Bild",
  "Loading...": "Wird geladen …",
  "Load Last Image": "Letztes Bild laden",
  focus: "Fokus",
  "No Image Loaded": "Kein Bild geladen",
  "Z Movement": "Z-Bewegung",

  // src/components/LiveViewerGL.js
  "Reset View (1:1)": "Ansicht zurücksetzen (1:1)",

  // src/axon/experiment-designer/measureFocusAt.js
  "Autofocus was stopped.": "Der Autofokus wurde gestoppt.",
  "Autofocus failed: no picture could be judged.":
    "Autofokus fehlgeschlagen: Kein Bild ließ sich beurteilen.",
  "No focus within the search range: it lies above or below. Focus by hand nearby first, or widen the autofocus range.":
    "Kein Fokus im Suchbereich: Er liegt darüber oder darunter. Zuerst von Hand in die Nähe fokussieren oder den Bereich des Autofokus vergrößern.",
  "No focus found: nothing sharp to see here (bare glass, or no light?).":
    "Kein Fokus gefunden: Hier ist nichts Scharfes zu sehen (leeres Glas oder kein Licht?).",
  "Autofocus did not start.": "Der Autofokus ist nicht gestartet.",
  "The stage did not report its Z.": "Der Tisch hat sein Z nicht gemeldet.",
  "the active drive": "dem aktiven Laufwerk",

  // src/state/slices/ExperimentUISlice.js, ExperimentStatusSlice.js: summaries and states shown in the acquisition app
  "No channels selected": "Keine Kanäle gewählt",
  "{n}/{total} channels": "{n}/{total} Kanäle",
  "{n} seconds": "{n} Sekunden",
  "{n} minutes": "{n} Minuten",
  idle: "bereit",
  paused: "angehalten",
  stopping: "wird gestoppt",

  // src/components/FRAMESettings/CollisionDetectionTab.js
  "Switched to MANUAL (fixed reference + threshold)": "Auf MANUELL umgestellt (feste Referenz + Schwelle)",
  "Switched to AUTO (adaptive, parameter-free)": "Auf AUTOMATISCH umgestellt (passt sich an, ohne Parameter)",
  "Reference calibrated to current mean": "Referenz auf den aktuellen Mittelwert gesetzt",
  "Threshold set to {n} counts": "Schwelle auf {n} Zählwerte gesetzt",
  "Sensitivity set to {n} samples": "Empfindlichkeit auf {n} Messwerte gesetzt",
  "Not armed: {reason}": "Nicht scharf geschaltet: {reason}",
  "Auto-stop ARMED — a collision cuts bus power and stops all motors":
    "Not-Stopp SCHARF: Eine Kollision schaltet die Busspannung ab und stoppt alle Motoren",
  "Auto-stop disarmed": "Not-Stopp ausgeschaltet",
  "Collision alarm reset — bus power restored. Run safe frame homing next.":
    "Kollisionsalarm zurückgesetzt, Busspannung ist wieder an. Als Nächstes die sichere Referenzfahrt machen.",
  "Safe homing confirmed — collision recovery complete":
    "Sichere Referenzfahrt bestätigt, die Kollision ist abgeschlossen",
  "Resistive collision sensor on the CAN GPIO node. In Automatic mode the detector tracks the (slowly drifting) idle level itself and trips on a fast deflection — no calibration required.":
    "Resistiver Kollisionssensor am CAN-GPIO-Knoten. Im Automatikbetrieb folgt er selbst dem (langsam driftenden) Ruhewert und löst bei einem schnellen Ausschlag aus; eine Kalibrierung ist nicht nötig.",
  "Collision Detection": "Kollisionserkennung",
  "HOMING DONE": "REFERENZFAHRT ERLEDIGT",
  "Safe homing required": "Sichere Referenzfahrt nötig",
  "A collision invalidated the stage position. Run “Frame Homing & Transport”, then confirm here to complete recovery.":
    "Nach der Kollision stimmt die Tischposition nicht mehr. „Referenzfahrt & Transport“ ausführen und dann hier bestätigen.",
  "RESET ALARM": "ALARM ZURÜCKSETZEN",
  "Collision detected (sensor value {value}).": "Kollision erkannt (Sensorwert {value}).",
  "Collision detected.": "Kollision erkannt.",
  "Bus power cut, motors stopped.": "Busspannung abgeschaltet, Motoren gestoppt.",
  "Auto-stop was NOT armed.": "Der Not-Stopp war NICHT scharf.",
  "Inspect the stage, clear the obstruction, then reset (restores power).":
    "Den Tisch prüfen, das Hindernis entfernen, dann zurücksetzen (schaltet die Spannung wieder ein).",
  "Sensor currently out of band": "Sensorwert gerade außerhalb des Ruhebereichs",
  "No collision — sensor within idle band": "Keine Kollision, Sensorwert im Ruhebereich",
  "Automatic (recommended)": "Automatisch (empfohlen)",
  "Live sensor values": "Sensorwerte live",
  "Poll failed: {pollError}": "Abfrage fehlgeschlagen: {pollError}",
  "Filtered:": "Gefiltert:",
  "Adaptive baseline (tracks slow drift)": "Mitlaufender Ruhewert (folgt langsamer Drift)",
  "Rolling mean — calibration source": "Gleitender Mittelwert, Quelle der Kalibrierung",
  Baseline: "Ruhewert",
  Mean: "Mittelwert",
  "Deviation:": "Abweichung:",
  "Robust noise scale (sigma). Trip band = max(10·sigma, 40).":
    "Robustes Maß für das Rauschen (Sigma). Auslöseband = max(10·Sigma, 40).",
  "Noise σ:": "Rauschen σ:",
  "Reference:": "Referenz:",
  "E-stop:": "Not-Aus:",
  PRESSED: "GEDRÜCKT",
  released: "gelöst",
  "Pause polling": "Abfrage anhalten",
  "Calibrate — use current mean ({mean}) as reference":
    "Kalibrieren: aktuellen Mittelwert ({mean}) als Referenz nehmen",
  "Automatic mode needs no calibration — the baseline and noise scale adapt continuously; the threshold caps the trip band.":
    "Der Automatikbetrieb braucht keine Kalibrierung: Ruhewert und Rauschmaß passen sich laufend an; die Schwelle begrenzt das Auslöseband.",
  Protection: "Schutz",
  "Detection settings": "Einstellungen der Erkennung",
  "Threshold (ADC counts)": "Schwelle (ADC-Zählwerte)",
  "The trip band stays between half of this and this (6σ in between). Raise it if moving the turret trips":
    "Das Auslöseband bleibt zwischen der Hälfte dieses Werts und diesem Wert (dazwischen 6σ). Erhöhen, wenn schon der Objektivwechsler auslöst",
  "Allowed deviation from the reference": "Erlaubte Abweichung von der Referenz",
  "Sensitivity (samples)": "Empfindlichkeit (Messwerte)",
  "Consecutive readings (50/s) beyond the band to trip: a brief jolt, e.g. the turret starting, does not count":
    "So viele Messwerte in Folge (50/s) müssen außerhalb des Bands liegen: Ein kurzer Ruck, z. B. beim Anfahren des Objektivwechslers, zählt nicht",
  "Arm auto-stop: a collision cuts bus power and stops ALL motors":
    "Not-Stopp scharf schalten: Eine Kollision schaltet die Busspannung ab und stoppt ALLE Motoren",
  "The CAN master's own stop: not in this firmware (ImSwitch stops alone).":
    "Eigener Stopp des CAN-Masters: nicht in dieser Firmware (nur ImSwitch stoppt).",
  "The CAN master stops on its own too, without waiting for ImSwitch.":
    "Der CAN-Master stoppt auch selbst, ohne auf ImSwitch zu warten.",
  "The CAN master's own stop is off (it follows this switch).":
    "Der eigene Stopp des CAN-Masters ist aus (er folgt diesem Schalter).",
  "Crash detected": "Kollision erkannt",
  "The collision sensor detected a crash (sensor value {value}).":
    "Der Kollisionssensor hat einen Zusammenstoß erkannt (Sensorwert {value}).",
  "The collision sensor detected a crash.": "Der Kollisionssensor hat einen Zusammenstoß erkannt.",
  "Bus power was cut and all motors stopped.": "Die Busspannung wurde abgeschaltet, alle Motoren stehen.",
  "Auto-stop was not armed — check the stage immediately.":
    "Der Not-Stopp war nicht scharf: den Tisch sofort prüfen.",
  "Recovery: inspect the microscope and remove the obstruction, then reset the alarm (this restores bus power). Afterwards run a safe “Frame Homing & Transport” — motor positions are no longer trustworthy after a crash.":
    "So geht es weiter: das Mikroskop prüfen und das Hindernis entfernen, dann den Alarm zurücksetzen (schaltet die Busspannung wieder ein). Danach die sichere „Referenzfahrt & Transport“ ausführen: Die Motorpositionen stimmen nach einem Zusammenstoß nicht mehr.",
  "Situation cleared — reset & restore power": "Alles frei: zurücksetzen und Spannung einschalten",

  // src/components/FRAMESettings/CollisionProbePanel.js
  "Sensor deviation over travel": "Abweichung des Sensors über den Weg",
  "travel {maxX} µm": "Weg {maxX} µm",
  counts: "Zählwerte",
  "Status: {message}": "Status: {message}",
  "The probe did not start": "Die Messung ist nicht gestartet",
  "Start: {message}": "Start: {message}",
  "Threshold set to {recommendedThreshold} counts on the board":
    "Schwelle auf der Platine auf {recommendedThreshold} Zählwerte gesetzt",
  "Threshold: {message}": "Schwelle: {message}",
  "Sensor re-zeroed at its current level": "Sensor auf den aktuellen Wert genullt",
  "Re-zero failed": "Nullen fehlgeschlagen",
  "Re-zero: {message}": "Nullen: {message}",
  "Setting: {message}": "Einstellung: {message}",
  "Contact probe": "Kontaktmessung",
  "Moves one axis in small steps towards a boundary (Z: the slide or stage plate; X/Y: the side of the stage) and reads the sensor after every step. At contact it pushes a few µm further to measure the sensor's answer, then returns to the start.":
    "Fährt eine Achse in kleinen Schritten an eine Grenze (Z: Objektträger oder Tischplatte; X/Y: Seite des Tischs) und liest nach jedem Schritt den Sensor. Bei Kontakt drückt sie einige µm weiter, um die Antwort des Sensors zu messen, und fährt dann zum Start zurück.",
  experimental: "experimentell",
  "Use it with a protective cap on the objective, slowly, and watch the stage.":
    "Nur mit Schutzkappe auf dem Objektiv verwenden, langsam, und dabei den Tisch beobachten.",
  "The auto-stop is armed: if the board trips during the probe, bus power is cut and the stage stays at the contact until you reset the alarm.":
    "Der Not-Stopp ist scharf: Löst die Platine während der Messung aus, wird die Busspannung abgeschaltet und der Tisch bleibt am Kontakt stehen, bis der Alarm zurückgesetzt wird.",
  Axis: "Achse",
  Towards: "Richtung",
  "Max travel (µm)": "Größter Weg (µm)",
  "Push past contact (µm)": "Nach dem Kontakt weiterdrücken (µm)",
  "The objective has its protective cap on": "Die Schutzkappe ist auf dem Objektiv",
  "Start probe": "Messung starten",
  "Re-zero sensor": "Sensor nullen",
  "Rest {rest} counts, noise {noise}, contact level {level}":
    "Ruhewert {rest} Zählwerte, Rauschen {noise}, Kontaktwert {level}",
  "contact after {travel} µm ({axis} = {position} µm)": "Kontakt nach {travel} µm ({axis} = {position} µm)",
  "{n} counts/µm": "{n} Zählwerte/µm",
  "Recommended threshold:": "Empfohlene Schwelle:",
  "counts (half the {counts} counts {um} µm past contact)":
    "Zählwerte (die Hälfte der {counts} Zählwerte {um} µm hinter dem Kontakt)",
  "Arm the auto-stop whenever ImSwitch starts (experimental, saved in the setup)":
    "Not-Stopp bei jedem Start von ImSwitch scharf schalten (experimentell, wird im Setup gespeichert)",

  // src/components/FRAMESettings/CollisionTracePlot.js
  "Sensor signal (last {windowS} s, 5 readings/s)": "Sensorsignal (letzte {windowS} s, 5 Messwerte/s)",
  "{v} min": "{v} min",
  "Waiting for the sensor…": "Wartet auf den Sensor …",
  "Top: raw (grey), filtered (blue), rest level (dashed: AUTO baseline or MANUAL reference). Bottom: deviation from the rest level (blue), trip limit (red) and clear limit (dashed); red background: the board reports a collision.":
    "Oben: Rohwert (grau), gefiltert (blau), Ruhewert (gestrichelt: mitlaufend bei AUTOMATISCH, Referenz bei MANUELL). Unten: Abweichung vom Ruhewert (blau), Auslösegrenze (rot) und Rückkehrgrenze (gestrichelt); roter Hintergrund: Die Platine meldet eine Kollision.",

  // src/components/FRAMESettings/EncoderAxesTab.js
  "Steps are the position, as without an encoder.": "Die Schritte sind die Position, wie ohne Encoder.",
  "Moves open loop, compares with the encoder and reports a deviation. Never corrects.":
    "Fährt gesteuert, vergleicht mit dem Encoder und meldet Abweichungen. Korrigiert nie.",
  "Moves open loop, checks the end position and corrects within bounds; adopts the encoder.":
    "Fährt gesteuert, prüft die Endposition und korrigiert innerhalb von Grenzen; übernimmt den Encoderwert.",
  "A control loop drives the axis to the target in encoder counts.":
    "Ein Regelkreis fährt die Achse in Encoderzählwerten ans Ziel.",
  "{axis} calibrated: {counts} counts/step, backlash {steps} steps":
    "{axis} kalibriert: {counts} Zählwerte/Schritt, Umkehrspiel {steps} Schritte",
  "Encoder axes": "Achsen mit Encoder",
  "For motor axes whose driver reads an encoder (CAN nodes A=10, X=11, Y=12, Z=13 unless the setup says otherwise). Axes without an encoder stay open loop. Homing pauses the feedback in every mode and starts the encoder again at the new zero (firmware from 2026-11-30).":
    "Für Motorachsen, deren Treiber einen Encoder liest (CAN-Knoten A=10, X=11, Y=12, Z=13, wenn das Setup nichts anderes sagt). Achsen ohne Encoder bleiben gesteuert. Die Referenzfahrt pausiert die Rückmeldung in jedem Modus und startet den Encoder am neuen Nullpunkt wieder (Firmware ab 30.11.2026).",
  "Calibrate an axis before setting CORRECT or SERVO.":
    "Eine Achse erst kalibrieren, dann CORRECT oder SERVO einstellen.",
  "Error (steps)": "Fehler (Schritte)",
  "Health / fault": "Zustand / Fehler",
  Calibrated: "Kalibriert",
  "node {n}": "Knoten {n}",
  "{countsPerStep} counts/step": "{countsPerStep} Zählwerte/Schritt",
  no: "nein",
  "{axis} reset ({policy})": "{axis} zurückgesetzt ({policy})",
  "Refresh all": "Alle neu abfragen",
  "Reset trusts": "Zurücksetzen vertraut",
  "Latest faults": "Letzte Fehler",
  "None since ImSwitch started.": "Keine seit dem Start von ImSwitch.",
  "Axis / node": "Achse / Knoten",
  Fault: "Fehler",
  "Calibrate the {axis} encoder?": "Den Encoder von {axis} kalibrieren?",
  "Set {axis} to {name}?": "{axis} auf {name} stellen?",
  "The axis moves back and forth (several mm) to measure counts per step and backlash. Make sure it is free to move.":
    "Die Achse fährt einige mm hin und her und misst Zählwerte pro Schritt und Umkehrspiel. Sicherstellen, dass sie frei fahren kann.",
  "In this mode the board moves the axis on its own to correct it. Use it only with a calibrated encoder.":
    "In diesem Modus bewegt die Platine die Achse von selbst, um sie zu korrigieren. Nur mit kalibriertem Encoder verwenden.",
  "Set mode": "Modus setzen",

  // src/components/FRAMESettings/FrameHomingTab.js
  "Starting safe global homing...": "Sichere Referenzfahrt aller Achsen startet …",
  "Failed to start homing: {message}": "Die Referenzfahrt ist nicht gestartet: {message}",
  "Cancelling homing...": "Referenzfahrt wird abgebrochen …",
  "Failed to cancel homing: {message}": "Die Referenzfahrt ließ sich nicht abbrechen: {message}",
  "Moving to transport position...": "Fährt in die Transportposition …",
  "Move to transport position started": "Fahrt in die Transportposition gestartet",
  "Failed to move to transport position: {message}":
    "Die Fahrt in die Transportposition ist fehlgeschlagen: {message}",
  "Saving current position as transport position...":
    "Aktuelle Position wird als Transportposition gespeichert …",
  "Transport position saved to config": "Transportposition in der Konfiguration gespeichert",
  "Failed to save transport position: {message}":
    "Die Transportposition ließ sich nicht speichern: {message}",
  "Stopping all axes...": "Alle Achsen werden gestoppt …",
  "All axes stopped": "Alle Achsen gestoppt",
  "Failed to stop all axes: {message}": "Die Achsen ließen sich nicht stoppen: {message}",
  "Homes Z first and lifts it clear of the bottom before homing X and Y, so the stage cannot drive the objective into the sample.":
    "Erst fährt Z an sein Ende und hebt vom Boden ab, dann X und Y. So kann der Tisch das Objektiv nicht in die Probe fahren.",
  "Safe Global Homing": "Sichere Referenzfahrt aller Achsen",
  "Start Homing": "Referenzfahrt starten",
  "Per-axis progress": "Stand je Achse",
  "Phase:": "Phase:",
  "Move the stage to the stored pose so the locking blocks can be bolted on for transport. Save the current pose to store it in the config.":
    "Den Tisch in die gespeicherte Stellung fahren, damit die Transportsicherungen angeschraubt werden können. Die aktuelle Stellung speichern, um sie in die Konfiguration zu übernehmen.",
  "Kept as motor positions (µm from the home corner), like the loading position: measuring the stage offset again does not move it, and the numbers differ from the stage position shown elsewhere by that offset. Save it again after the home corner was changed.":
    "Gespeichert als Motorpositionen (µm ab der Referenzecke), wie die Ladeposition: Eine neue Messung des Tischversatzes verschiebt sie nicht, und die Zahlen weichen um diesen Versatz von der sonst angezeigten Tischposition ab. Nach einem Wechsel der Referenzecke neu speichern.",
  "Transportation Position": "Transportposition",
  "Move to Transport Position": "In die Transportposition fahren",
  "Save Current as Transport Position": "Aktuelle Position als Transportposition speichern",
  "Stop All Axes": "Alle Achsen stoppen",

  // src/components/FRAMESettings/ManualPixelCalibrationTab.js
  "Backlash pre-move: {backlashDistanceUm} µm along X…":
    "Vorfahrt gegen das Umkehrspiel: {backlashDistanceUm} µm in X …",
  "Backlash done. Click a recognisable feature in the image.":
    "Umkehrspiel ausgeglichen. Im Bild eine gut erkennbare Stelle anklicken.",
  "Backlash move failed: {message}": "Vorfahrt fehlgeschlagen: {message}",
  "Flip reset. Click a recognisable feature in the image.":
    "Spiegelung zurückgesetzt. Im Bild eine gut erkennbare Stelle anklicken.",
  "Backlash pre-move: {backlashDistanceUm} µm along Y…":
    "Vorfahrt gegen das Umkehrspiel: {backlashDistanceUm} µm in Y …",
  "P1 marked at ({pixelX}, {pixelY}). Now move stage in X.":
    "P1 bei ({pixelX}, {pixelY}) markiert. Jetzt den Tisch in X bewegen.",
  "P2 marked. X-axis done. Now click a feature for the Y-axis measurement.":
    "P2 markiert. X-Achse fertig. Jetzt eine Stelle für die Messung der Y-Achse anklicken.",
  "P3 marked at ({pixelX}, {pixelY}). Now move stage in Y.":
    "P3 bei ({pixelX}, {pixelY}) markiert. Jetzt den Tisch in Y bewegen.",
  "P4 marked. Ready to calculate the full affine calibration.":
    "P4 markiert. Bereit zum Berechnen der affinen Kalibrierung.",
  "Moving stage {movementDistanceXUm} µm along X…": "Tisch fährt {movementDistanceXUm} µm in X …",
  "Stage moved in X. Click the SAME feature again.":
    "Tisch in X bewegt. DIESELBE Stelle noch einmal anklicken.",
  "X stage move failed: {message}": "Fahrt in X fehlgeschlagen: {message}",
  "Moving stage {movementDistanceYUm} µm along Y…": "Tisch fährt {movementDistanceYUm} µm in Y …",
  "Stage moved in Y. Click the SAME feature again.":
    "Tisch in Y bewegt. DIESELBE Stelle noch einmal anklicken.",
  "Y stage move failed: {message}": "Fahrt in Y fehlgeschlagen: {message}",
  "Computing full affine calibration…": "Affine Kalibrierung wird berechnet …",
  "Calibration computed. Review the results below, then Accept or Discard.":
    "Kalibrierung berechnet. Die Ergebnisse unten prüfen, dann übernehmen oder verwerfen.",
  "Calibration failed: {message}": "Kalibrierung fehlgeschlagen: {message}",
  "Calibration applied and saved to detector.": "Kalibrierung übernommen und für die Kamera gespeichert.",
  "Failed to apply calibration": "Die Kalibrierung ließ sich nicht übernehmen",
  "Failed to apply calibration: {message}": "Die Kalibrierung ließ sich nicht übernehmen: {message}",
  "Calibration discarded. You can re-run the workflow.":
    "Kalibrierung verworfen. Der Ablauf kann neu gestartet werden.",
  "Backlash compensation in X": "Umkehrspiel in X ausgleichen",
  "Mark feature (P1 before X move)": "Stelle markieren (P1, vor der Fahrt in X)",
  "Move stage in X": "Tisch in X bewegen",
  "Mark same feature (P2 after X move)": "Dieselbe Stelle markieren (P2, nach der Fahrt in X)",
  "Backlash compensation in Y (optional)": "Umkehrspiel in Y ausgleichen (optional)",
  "Mark feature (P3 before Y move)": "Stelle markieren (P3, vor der Fahrt in Y)",
  "Move stage in Y": "Tisch in Y bewegen",
  "Mark same feature (P4 after Y move)": "Dieselbe Stelle markieren (P4, nach der Fahrt in Y)",
  "Compute affine calibration": "Affine Kalibrierung berechnen",
  "Review & accept": "Prüfen & übernehmen",
  "Detector Camera": "Kamera",
  "Click on a feature in the image (X-axis measurement)":
    "Im Bild eine Stelle anklicken (Messung der X-Achse)",
  "Click on a feature in the image (Y-axis measurement)":
    "Im Bild eine Stelle anklicken (Messung der Y-Achse)",
  "Live preview": "Livebild",
  "ΔX = {d} sensor px": "ΔX = {d} Sensorpixel",
  "ΔY = {d} sensor px": "ΔY = {d} Sensorpixel",
  "Subsampling ×{subsamplingFactor}": "Verkleinert ×{subsamplingFactor}",
  "This calibration measures both stage axes to compute a full affine matrix — encoding pixel size, rotation and flip, just like the automatic calibration.":
    "Diese Kalibrierung misst beide Tischachsen und berechnet eine affine Matrix mit Pixelgröße, Drehung und Spiegelung, wie die automatische Kalibrierung.",
  "X-axis:": "X-Achse:",
  "Mark a feature (P1), move stage in X, mark it again (P2).":
    "Eine Stelle markieren (P1), Tisch in X bewegen, noch einmal markieren (P2).",
  "Y-axis:": "Y-Achse:",
  "Mark a feature (P3), move stage in Y, mark it again (P4).":
    "Eine Stelle markieren (P3), Tisch in Y bewegen, noch einmal markieren (P4).",
  "The live preview is subsampled by ×{subsamplingFactor}. Coordinates are automatically scaled to full sensor resolution.":
    "Das Livebild ist ×{subsamplingFactor} verkleinert. Die Koordinaten werden automatisch auf die volle Sensorauflösung umgerechnet.",
  "Calibration Parameters": "Parameter der Kalibrierung",
  "(no detectors)": "(keine Kameras)",
  "X Movement Distance (µm)": "Fahrweg in X (µm)",
  "Known stage travel along X": "Bekannter Tischweg in X",
  "Y Movement Distance (µm)": "Fahrweg in Y (µm)",
  "Known stage travel along Y": "Bekannter Tischweg in Y",
  Current: "Aktuell",
  "Objective 0": "Objektiv 0",
  "Objective 1": "Objektiv 1",
  "Active objective:": "Aktives Objektiv:",
  "— Pixel size: {availableObjectivePixelSizes} µm/px": "· Pixelgröße: {availableObjectivePixelSizes} µm/px",
  "(NA {availableObjectiveNAs})": "(NA {availableObjectiveNAs})",
  "Edit Calibration": "Kalibrierung bearbeiten",
  "Current: {detectorName} @ {objectiveId}": "Aktuell: {detectorName} @ {objectiveId}",
  "No calibration stored for {name}": "Keine Kalibrierung für {name} gespeichert",
  "Pixel size must be positive": "Die Pixelgröße muss größer als null sein",
  "Calibration saved": "Kalibrierung gespeichert",
  "Save failed": "Speichern fehlgeschlagen",
  "Save failed: {message}": "Speichern fehlgeschlagen: {message}",
  "Four-Point Calibration Workflow": "Kalibrierung mit vier Punkten",
  "After you mark the first point of an axis, the stage moves automatically by the configured distance so you can immediately mark the same feature again. Turn off to move the stage manually.":
    "Nach dem ersten Punkt einer Achse fährt der Tisch von selbst um den eingestellten Weg, sodass dieselbe Stelle gleich noch einmal markiert werden kann. Ausschalten, um den Tisch von Hand zu fahren.",
  "Auto-move stage": "Tisch automatisch fahren",
  "Move stage {um} µm along X to compensate backlash.":
    "Den Tisch {um} µm in X fahren, um das Umkehrspiel auszugleichen.",
  "Backlash (µm)": "Umkehrspiel (µm)",
  "Moving…": "Fährt …",
  "Click on a clearly identifiable feature in the live image.":
    "Im Livebild eine gut erkennbare Stelle anklicken.",
  "Move stage {um} µm along X.": "Den Tisch {um} µm in X fahren.",
  "Move {movementDistanceXUm} µm X": "{movementDistanceXUm} µm in X fahren",
  "Click the same feature you marked before the X move (P1).":
    "Dieselbe Stelle anklicken wie vor der Fahrt in X (P1).",
  "Move stage {um} µm along Y to compensate backlash.":
    "Den Tisch {um} µm in Y fahren, um das Umkehrspiel auszugleichen.",
  "Click a feature for the Y-axis measurement (can be the same or a different one).":
    "Eine Stelle für die Messung der Y-Achse anklicken (dieselbe oder eine andere).",
  "Move stage {um} µm along Y.": "Den Tisch {um} µm in Y fahren.",
  "Move {movementDistanceYUm} µm Y": "{movementDistanceYUm} µm in Y fahren",
  "Click the same feature you marked before the Y move (P3).":
    "Dieselbe Stelle anklicken wie vor der Fahrt in Y (P3).",
  "Review the four points, then compute the affine calibration. Nothing is saved until you accept in the next step.":
    "Die vier Punkte prüfen, dann die affine Kalibrierung berechnen. Gespeichert wird erst beim Übernehmen im nächsten Schritt.",
  "Computing…": "Berechnet …",
  "Compute calibration": "Kalibrierung berechnen",
  "Verify the computed values below. Nothing is applied to the detector until you press “Accept & Save”.":
    "Die berechneten Werte unten prüfen. Die Kamera übernimmt sie erst mit „Übernehmen & speichern“.",
  "Pixel size:": "Pixelgröße:",
  "Scale X:": "Maßstab X:",
  " (flipped)": " (gespiegelt)",
  "Scale Y:": "Maßstab Y:",
  "Rotation: {rotationDeg}°": "Drehung: {rotationDeg}°",
  "Condition number: {conditionNumber}": "Konditionszahl: {conditionNumber}",
  "Accept & Save": "Übernehmen & speichern",
  Discard: "Verwerfen",
  "Affine calibration applied and saved!": "Affine Kalibrierung übernommen und gespeichert!",
  "Reset / Start Over": "Zurücksetzen / neu beginnen",
  Result: "Ergebnis",
  "Movement: {movementDistanceXUm} µm X, {movementDistanceYUm} µm Y":
    "Fahrweg: {movementDistanceXUm} µm X, {movementDistanceYUm} µm Y",
  "Objective: {objectiveId}": "Objektiv: {objectiveId}",

  // src/components/FRAMESettings/OpticalFlowTab.js
  "Start failed": "Start fehlgeschlagen",
  "Failed to start measurement: {message}": "Die Messung ist nicht gestartet: {message}",
  "Failed to abort measurement: {message}": "Die Messung ließ sich nicht abbrechen: {message}",
  "Time (s)": "Zeit (s)",
  "Flow angle (°)": "Winkel des Bildflusses (°)",
  "Moves the stage in a straight line at a constant slow velocity and reports the angle between the stage axis and the apparent motion seen by the camera. Rotate the camera until the mean angle is ~0° so stitching does not need to compensate for rotation. Use a feature-rich sample for stable tracking and make sure the camera delivers at least 5 fps at the chosen speed.":
    "Fährt den Tisch langsam und gleichmäßig geradeaus und misst den Winkel zwischen der Tischachse und der Bewegung im Kamerabild. Die Kamera drehen, bis der mittlere Winkel etwa 0° ist; dann muss das Zusammensetzen keine Drehung ausgleichen. Eine Probe mit viel Struktur verwenden; die Kamera sollte bei der gewählten Geschwindigkeit mindestens 5 Bilder/s liefern.",
  "Camera ↔ Stage Rotation Alignment": "Drehung zwischen Kamera und Tisch",
  "Configure your illumination (laser / LED / brightfield) manually before starting — this controller does not toggle any light source. The camera must show a high-contrast, feature-rich image throughout the sweep for the optical flow to lock on.":
    "Die Beleuchtung (Laser / LED / Hellfeld) vor dem Start von Hand einstellen: Hier wird kein Licht geschaltet. Die Kamera muss während der ganzen Fahrt ein kontrastreiches Bild mit viel Struktur zeigen, sonst findet die Messung keinen Halt.",
  "Distance (µm)": "Weg (µm)",
  "Speed (µm/s)": "Geschwindigkeit (µm/s)",
  "Warmup frames": "Bilder beim Anfahren",
  "Frames skipped after move start": "Bilder, die nach dem Start der Fahrt ausgelassen werden",
  "Min displ. (px)": "Mindestverschiebung (px)",
  "Rolling-mean window (samples)": "Gleitender Mittelwert (Bilder)",
  Abort: "Abbrechen",
  "State: {state}": "Zustand: {state}",
  "Mean angle:": "Mittlerer Winkel:",
  "({n}/{total} samples)": "({n}/{total} Messwerte)",
  "Plot will appear here once the first samples arrive.":
    "Die Kurve erscheint hier mit den ersten Messwerten.",

  // src/components/FRAMESettings/PixelCalibrationTab.js
  "Calibration failed: {error}": "Kalibrierung fehlgeschlagen: {error}",
  "Calibration complete – please review and apply.": "Kalibrierung fertig: bitte prüfen und übernehmen.",
  "Calibration stopped.": "Kalibrierung gestoppt.",
  "Please enter a detector name.": "Bitte einen Kameranamen eingeben.",
  "Calibration started in background – polling for result…":
    "Kalibrierung läuft im Hintergrund, wartet auf das Ergebnis …",
  "Calibration could not be started.": "Die Kalibrierung ließ sich nicht starten.",
  "Failed to start calibration: {message}": "Die Kalibrierung ist nicht gestartet: {message}",
  "Stopping calibration…": "Kalibrierung wird gestoppt …",
  "Failed to stop: {message}": "Stoppen fehlgeschlagen: {message}",
  "Please select a detector.": "Bitte eine Kamera wählen.",
  "Measuring {blAxis} backlash — the stage will scan back and forth…":
    "Umkehrspiel in {blAxis} wird gemessen: Der Tisch fährt hin und her …",
  "Backlash measurement failed.": "Die Messung des Umkehrspiels ist fehlgeschlagen.",
  "Measured {axis} backlash: {backlashUm} µm": "Umkehrspiel in {axis} gemessen: {backlashUm} µm",
  "Failed to measure backlash: {message}": "Das Umkehrspiel ließ sich nicht messen: {message}",
  "Affine matrix is not valid JSON: {message}": "Die affine Matrix ist kein gültiges JSON: {message}",
  "Calibration applied to detector.": "Kalibrierung für die Kamera übernommen.",
  "Pending calibration discarded.": "Wartende Kalibrierung verworfen.",
  "Failed to discard calibration: {message}": "Die Kalibrierung ließ sich nicht verwerfen: {message}",
  "Live view of the active detector. Flip / pixel-size are applied automatically once a calibration is approved.":
    "Livebild der aktiven Kamera. Spiegelung und Pixelgröße gelten automatisch, sobald eine Kalibrierung übernommen ist.",
  "Detector Live View": "Livebild der Kamera",
  "Stage moves through the chosen pattern.": "Der Tisch fährt das gewählte Muster ab.",
  "Pixel shifts are measured per move.": "Zu jeder Fahrt wird die Verschiebung in Pixeln gemessen.",
  "An affine matrix and pixel size are computed.":
    "Daraus werden eine affine Matrix und die Pixelgröße berechnet.",
  "The result waits as “pending” for your review.": "Das Ergebnis wartet als „ausstehend“ auf die Prüfung.",
  "Apply pushes flip + pixel size to the detector and saves to disk.":
    "„Übernehmen“ gibt Spiegelung und Pixelgröße an die Kamera und speichert sie.",
  "Calibrates the camera ↔ stage transform for one detector.":
    "Kalibriert die Umrechnung zwischen Kamera und Tisch für eine Kamera.",
  "Stage / Camera Affine Calibration": "Affine Kalibrierung von Tisch und Kamera",
  "(no detectors available)": "(keine Kameras vorhanden)",
  "Step size (µm)": "Schrittweite (µm)",
  Pattern: "Muster",
  "Cross (4 points)": "Kreuz (4 Punkte)",
  "Grid (NxN points)": "Gitter (N×N Punkte)",
  Star: "Stern",
  "Number of steps": "Anzahl der Schritte",
  "Backlash compensation (µm)": "Ausgleich des Umkehrspiels (µm)",
  "Pre-move distance in X and Y to eliminate backlash (0 = disabled)":
    "Vorfahrt in X und Y gegen das Umkehrspiel (0 = aus)",
  "Start calibration": "Kalibrierung starten",
  "Stopping…": "Stoppt …",
  "Step {n}/{total}": "Schritt {n}/{total}",
  "Camera-tracked reversing scan to measure one axis' backlash. The value is only shown; it changes no move.":
    "Misst das Umkehrspiel einer Achse: Der Tisch fährt hin und her, die Kamera verfolgt ihn. Der Wert wird nur angezeigt und ändert keine Fahrt.",
  Backlash: "Umkehrspiel",
  "Steps / dir": "Schritte / Richtung",
  "Measuring…": "Misst …",
  "Measure backlash": "Umkehrspiel messen",
  "{axis} backlash: {backlashUm} µm": "Umkehrspiel in {axis}: {backlashUm} µm",
  "Scale {scale} px/µm · residual {before}→{after} px · min corr {quality}":
    "Maßstab {scale} px/µm · Rest {before}→{after} px · kleinste Korrelation {quality}",
  "Review pending calibration": "Ausstehende Kalibrierung prüfen",
  "Verify the values below. Nothing is applied to the detector until you press “Apply”.":
    "Die Werte unten prüfen. Die Kamera übernimmt sie erst mit „Übernehmen“.",
  "Quality check failed: {reason}.": "Qualitätsprüfung nicht bestanden: {reason}.",
  "low-quality calibration": "Kalibrierung von schlechter Qualität",
  "The pixel size may be unreliable — consider re-running with more contrast/exposure or a larger step size.":
    "Die Pixelgröße ist womöglich ungenau. Am besten mit mehr Kontrast, mehr Belichtung oder größerer Schrittweite wiederholen.",
  "Quality check passed (mean correlation {value}).":
    "Qualitätsprüfung bestanden (mittlere Korrelation {value}).",
  "Quality check passed.": "Qualitätsprüfung bestanden.",
  "Pixel size X (µm)": "Pixelgröße X (µm)",
  "Pixel size Y (µm)": "Pixelgröße Y (µm)",
  "Image flip (measured by calibration):": "Spiegelung des Bilds (von der Kalibrierung gemessen):",
  flipped: "gespiegelt",
  normal: "normal",
  "Flip is calibration-owned and applied automatically on Apply.":
    "Die Spiegelung gehört zur Kalibrierung und gilt automatisch beim Übernehmen.",
  "Affine matrix (editable JSON)": "Affine Matrix (JSON, änderbar)",
  "Raw metrics": "Rohe Kennzahlen",

  // src/components/FRAMESettings/ReadNoiseCalibrationTab.js
  "Brightness bins": "Helligkeitsklassen",
  "Gain fit": "Fit der Verstärkung",
  Error: "Fehler",
  "Error (lower)": "Fehler (unten)",
  Dark: "Dunkel",
  Bright: "Hell",
  "Photon transfer curve": "Photonentransferkurve",
  "Pixel brightness / ADU": "Pixelhelligkeit / ADU",
  "Pixel variance / ADU²": "Pixelvarianz / ADU²",
  "Deviation from linearity": "Abweichung von der Linearität",
  Deviation: "Abweichung",
  "Deviation / %": "Abweichung / %",
  "Dark & bright histograms": "Histogramme dunkel & hell",
  "Signal intensity / ADU": "Signalstärke / ADU",
  "Counts / frame": "Anzahl / Bild",
  "Waiting for camera frames…": "Wartet auf Kamerabilder …",
  "Pixel value / ADU": "Pixelwert / ADU",
  Count: "Anzahl",
  "min {min}": "min {min}",
  "mean {mean}": "Mittel {mean}",
  "max {max}": "max {max}",
  "std {std}": "Std. {std}",
  "saturated {satPct}%": "{satPct} % gesättigt",
  "{satPct}% of pixels are saturated — reduce exposure or gain so the bright peak stays below the detector maximum.":
    "{satPct} % der Pixel sind gesättigt: Belichtung oder Verstärkung verringern, damit der helle Gipfel unter dem Höchstwert der Kamera bleibt.",
  "Could not set {name}: {message}": "{name} ließ sich nicht setzen: {message}",
  "Could not start session": "Die Messreihe ließ sich nicht starten",
  "Could not start session: {message}": "Die Messreihe ließ sich nicht starten: {message}",
  "Starting…": "Startet …",
  "Capture failed": "Aufnahme fehlgeschlagen",
  "Capture failed: {message}": "Aufnahme fehlgeschlagen: {message}",
  "Could not switch the light: {message}": "Das Licht ließ sich nicht schalten: {message}",
  "Computation failed": "Berechnung fehlgeschlagen",
  "Computation failed: {message}": "Berechnung fehlgeschlagen: {message}",
  "Could not save note: {message}": "Die Notiz ließ sich nicht speichern: {message}",
  "Could not delete: {message}": "Löschen fehlgeschlagen: {message}",
  "Read Noise Calibration": "Ausleserauschen kalibrieren",
  "The ReadNoiseCalibrationController is not available on this backend. Make sure the server was started with this controller registered.":
    "Der ReadNoiseCalibrationController ist auf diesem Server nicht vorhanden. Prüfen, ob der Server mit diesem Controller gestartet wurde.",
  "Characterise the camera by fitting a photon-transfer curve: capture a series of bright frames spanning the gray range plus a series of dark frames, then derive the gain (e⁻/ADU), the read noise (e⁻ RMS) and the offset (ADU). To convert images to photoelectrons later: (image − offset) × gain.":
    "Die Kamera mit einer Photonentransferkurve vermessen: eine Reihe heller Bilder über den ganzen Graubereich und eine Reihe dunkler Bilder aufnehmen. Daraus folgen Verstärkung (e⁻/ADU), Ausleserauschen (e⁻ RMS) und Offset (ADU). Bilder später in Photoelektronen umrechnen: (Bild − Offset) × Verstärkung.",
  "Pick the camera to calibrate and how many frames to average. ~20 bright and ~20 dark frames are recommended. All images and results are stored under recordings/readnoise_calibration/.":
    "Die Kamera wählen und wie viele Bilder gemittelt werden. Empfohlen sind etwa 20 helle und 20 dunkle Bilder. Alle Bilder und Ergebnisse liegen unter recordings/readnoise_calibration/.",
  "Session name (optional)": "Name der Messreihe (optional)",
  "Added to the folder name, e.g. tritium_1s_gain20":
    "Wird an den Ordnernamen angehängt, z. B. tritium_1s_gain20",
  "Bright frames": "Helle Bilder",
  "Dark frames": "Dunkle Bilder",
  "Histogram bins": "Klassen im Histogramm",
  "Start session": "Messreihe starten",
  "Adjust exposure / gain so the live histogram spreads across the range (ideally many gray levels populated) without saturating the bright peak. Use a smooth, slightly out-of-focus bright scene. Then capture the bright stack.":
    "Belichtung / Verstärkung so einstellen, dass das Live-Histogramm den ganzen Bereich nutzt (möglichst viele Graustufen), ohne den hellen Gipfel zu sättigen. Am besten eine gleichmäßige, leicht unscharfe helle Stelle zeigen. Dann den hellen Stapel aufnehmen.",
  "Bright pixel value / ADU": "Pixelwert hell / ADU",
  "Capture {nBright} bright frames": "{nBright} helle Bilder aufnehmen",
  "{brightCount} bright frames captured": "{brightCount} helle Bilder aufgenommen",
  "Next: dark frames": "Weiter: dunkle Bilder",
  "Switch off all illumination and confirm the histogram collapses to a narrow peak near the offset, then capture the dark stack with the same exposure and gain.":
    "Alle Lichtquellen ausschalten und prüfen, dass das Histogramm zu einem schmalen Gipfel nahe am Offset zusammenfällt. Dann den dunklen Stapel mit derselben Belichtung und Verstärkung aufnehmen.",
  "Turn off illumination": "Beleuchtung ausschalten",
  "Restore illumination": "Beleuchtung wieder einschalten",
  "Dark pixel value / ADU": "Pixelwert dunkel / ADU",
  "The dark frame still shows a wide spread (std {std}). Make sure every light source is off and the path is covered.":
    "Das dunkle Bild streut noch stark (Std. {std}). Prüfen, dass jede Lichtquelle aus und der Strahlengang abgedeckt ist.",
  "Capture {nDark} dark frames": "{nDark} dunkle Bilder aufnehmen",
  "{darkCount} dark frames captured": "{darkCount} dunkle Bilder aufgenommen",
  "Next: compute": "Weiter: berechnen",
  "Run the photon-transfer analysis on the captured stacks. Optional advanced settings let you override the histogram bins or restrict the fit range (in ADU).":
    "Die Photonentransferanalyse der aufgenommenen Stapel starten. In den erweiterten Einstellungen lassen sich die Histogrammklassen ändern oder der Fitbereich (in ADU) einschränken.",
  "Bins (override)": "Klassen (ändern)",
  "Fit from (ADU)": "Fit ab (ADU)",
  "Fit to (ADU)": "Fit bis (ADU)",
  "Saturation metrics": "Kennzahlen der Sättigung",
  "Gain {gain} e−/ADU": "Verstärkung {gain} e−/ADU",
  "Read noise {readnoise} e−": "Ausleserauschen {readnoise} e−",
  "Offset {offset} ADU": "Offset {offset} ADU",
  "Next: notes": "Weiter: Notizen",
  "Add any notes about this calibration (conditions, sample, light source). They are saved to comment.txt in the session folder.":
    "Notizen zu dieser Kalibrierung (Bedingungen, Probe, Lichtquelle). Sie stehen in comment.txt im Ordner der Messreihe.",
  Notes: "Notizen",
  "Save note": "Notiz speichern",
  Saved: "Gespeichert",
  Finish: "Fertigstellen",
  "Previous calibrations": "Frühere Kalibrierungen",
  "No stored calibrations yet.": "Noch keine Kalibrierungen gespeichert.",
  Session: "Messreihe",
  "Read noise": "Ausleserauschen",
  "{created} · {brightCount}/{darkCount} frames": "{created} · {brightCount}/{darkCount} Bilder",
  Hide: "Ausblenden",
  "results.txt": "results.txt",
  "This session has no computed result.": "Diese Messreihe hat kein berechnetes Ergebnis.",

  // src/components/FRAMESettings/SetLasersTab.js
  "Failed to load laser names": "Die Lasernamen ließen sich nicht laden",
  "Overview stream started": "Übersichtsbild gestartet",
  "Overview stream stopped": "Übersichtsbild gestoppt",
  "Failed to toggle overview stream: {message}": "Das Übersichtsbild ließ sich nicht schalten: {message}",
  "LED matrix enabled": "LED-Matrix eingeschaltet",
  "LED matrix disabled": "LED-Matrix ausgeschaltet",
  "Failed to toggle LED: {message}": "Die LED ließ sich nicht schalten: {message}",
  "Please enter a laser name": "Bitte einen Lasernamen eingeben",
  "Laser \"{laserName}\" mapped to channel {channelIndex}":
    "Laser „{laserName}“ liegt auf Kanal {channelIndex}",
  "Failed to set laser channel: {message}": "Der Laserkanal ließ sich nicht setzen: {message}",
  "Laser Control": "Lasersteuerung",
  "LED Matrix": "LED-Matrix",
  "Enable LED Matrix": "LED-Matrix einschalten",
  "Turn off LED matrix when testing lasers": "Beim Prüfen der Laser die LED-Matrix ausschalten",
  "Laser Channel Mapping": "Zuordnung der Laserkanäle",
  "Associate laser names with channel indices (Becomes available after restarting ImSwitch)":
    "Lasernamen den Kanalnummern zuordnen (gilt nach einem Neustart von ImSwitch)",
  "Laser Name": "Lasername",
  "No lasers available": "Keine Laser vorhanden",
  "Channel Index": "Kanalnummer",
  "Set Laser Channel": "Laserkanal setzen",
  "Overview Camera Stream": "Bild der Übersichtskamera",
  "Wide field view to see laser illumination pattern":
    "Großes Bildfeld, um die Ausleuchtung durch den Laser zu sehen",
  "Stop Overview Stream": "Übersichtsbild stoppen",
  "Start Overview Stream": "Übersichtsbild starten",
  "Overview Camera": "Übersichtskamera",
  "Waiting for image...": "Wartet auf ein Bild …",
  "Detector Stream": "Bild der Hauptkamera",
  "High-resolution view to verify laser illumination and channel mapping":
    "Hoch aufgelöstes Bild, um Laserlicht und Kanalzuordnung zu prüfen",

  // src/components/FRAMESettings/VerifyCalibrationTab.js
  "Marked ({pixelX}, {pixelY}). Nudge the stage to check the calibration.":
    "Bei ({pixelX}, {pixelY}) markiert. Den Tisch ein Stück fahren, um die Kalibrierung zu prüfen.",
  "Stage moved. Compare the feature to the predicted marker / ring.":
    "Tisch bewegt. Die Stelle mit der vorhergesagten Marke / dem Ring vergleichen.",
  "Stage move failed: {message}": "Fahrt fehlgeschlagen: {message}",
  "Returned to the marked position.": "Zurück an der markierten Position.",
  "Nudge the stage and watch the feature vs. the yellow ring/marker.":
    "Den Tisch ein Stück fahren und die Stelle mit dem gelben Ring / der Marke vergleichen.",
  "Click a recognisable feature to mark it.": "Eine gut erkennbare Stelle anklicken, um sie zu markieren.",
  "Mark: ({x}, {y})": "Marke: ({x}, {y})",
  "Net move: X {dx} µm, Y {dy} µm": "Fahrweg gesamt: X {dx} µm, Y {dy} µm",
  "Expected shift: {radius} px": "Erwartete Verschiebung: {radius} px",
  "A visual sanity check of the stored pixel size: mark a feature, move the stage a known distance, and confirm the feature lands on the predicted marker (yellow) and the expected-distance ring.":
    "Eine Sichtprüfung der gespeicherten Pixelgröße: eine Stelle markieren, den Tisch um einen bekannten Weg fahren und prüfen, ob die Stelle auf der vorhergesagten Marke (gelb) und dem Ring des erwarteten Abstands liegt.",
  "Verify Calibration": "Kalibrierung prüfen",
  "Pixel size to verify:": "Zu prüfende Pixelgröße:",
  "Calibration found but has no pixel size.": "Kalibrierung gefunden, aber ohne Pixelgröße.",
  "No calibration stored for this detector / objective — run a calibration first.":
    "Für diese Kamera / dieses Objektiv ist keine Kalibrierung gespeichert: zuerst kalibrieren.",
  "Move distance (µm)": "Fahrweg (µm)",
  "Move −{um} µm in Y": "{um} µm in −Y fahren",
  "Move +{um} µm in X": "{um} µm in +X fahren",
  "Move −{um} µm in X": "{um} µm in −X fahren",
  "Move +{um} µm in Y": "{um} µm in +Y fahren",
  "Return to start": "Zurück zum Start",
  "Clear mark": "Marke löschen",
  "How to read it": "So wird es gelesen",
  "Cyan crosshair = where you marked the feature.": "Türkises Kreuz = hier wurde die Stelle markiert.",
  "Yellow ring = expected distance for the move (= move ÷ pixel size).":
    "Gelber Ring = erwarteter Abstand nach der Fahrt (= Fahrweg ÷ Pixelgröße).",
  "Yellow crosshair = predicted feature position (direction from the affine).":
    "Gelbes Kreuz = vorhergesagte Lage der Stelle (Richtung aus der affinen Matrix).",
  "If the calibration is correct, after the move the feature sits on the yellow marker. If it falls short / overshoots the ring, the pixel size is off; if it lands off-axis, the rotation/flip is off.":
    "Stimmt die Kalibrierung, liegt die Stelle nach der Fahrt auf der gelben Marke. Liegt sie vor oder hinter dem Ring, stimmt die Pixelgröße nicht; liegt sie seitlich daneben, stimmt die Drehung oder Spiegelung nicht.",

  // src/components/FRAMESettings/ZLiftLevelingPanel.js
  "no result": "kein Ergebnis",
  "The sample plate rides on two lifts 178 mm apart along Y, driven together. When one loses steps the plate tilts along Y and the focus changes over the slide. Measure a focus map that spans the slide in Y (at least 3 points, not on one line), then read the tilt here. Above 50 µm run the Z-Stage Sync above and measure again; what stays is adjusted by hand on one side.":
    "Die Probenplatte liegt auf zwei Hubeinheiten, 178 mm auseinander in Y, gemeinsam angetrieben. Verliert eine Schritte, kippt die Platte in Y und der Fokus ändert sich über den Objektträger. Eine Fokuskarte messen, die den Objektträger in Y überspannt (mindestens 3 Punkte, nicht auf einer Linie), dann hier die Kippung lesen. Über 50 µm die Z-Synchronisierung oben ausführen und neu messen; was bleibt, wird auf einer Seite von Hand eingestellt.",
  "Lift leveling from the focus map": "Höhenabgleich der Hubeinheiten aus der Fokuskarte",
  "Adjustment pitch (µm/turn)": "Steigung der Einstellschraube (µm/Umdrehung)",
  "Read tilt": "Kippung lesen",
  "Focus slope {slopeYUmPerMm} µm/mm along Y, {slopeXUmPerMm} µm/mm along X ({n} points over {spanXMm} × {spanYMm} mm, residual {rmsUm} µm).":
    "Gefälle des Fokus: {slopeYUmPerMm} µm/mm in Y, {slopeXUmPerMm} µm/mm in X ({n} Punkte auf {spanXMm} × {spanYMm} mm, Restfehler {rmsUm} µm).",
  "The lifts differ by {um} µm; the {lift} lift stands higher ({turns} turns at {pitch} µm/turn).":
    "Die Hubeinheiten unterscheiden sich um {um} µm; höher steht: {lift} ({turns} Umdrehungen bei {pitch} µm/Umdrehung).",

  // src/components/FRAMESettings/ZStageSyncTab.js
  "Disable Z limit switch": "Z-Endschalter abschalten",
  "Drive Z into the mechanical stop": "Z an den mechanischen Anschlag fahren",
  "Move Z back by half": "Z um die Hälfte zurückfahren",
  "Re-enable Z limit switch": "Z-Endschalter wieder einschalten",
  "Re-home Z": "Referenzfahrt in Z",
  "Return to previous Z position": "Zur vorherigen Z-Position zurück",
  "Starting Z-stage synchronisation...": "Z-Synchronisierung startet …",
  "Failed to start Z-stage sync: {message}": "Die Z-Synchronisierung ist nicht gestartet: {message}",
  "Stopping Z-stage sync...": "Z-Synchronisierung wird gestoppt …",
  "Failed to stop Z-stage sync: {message}": "Die Z-Synchronisierung ließ sich nicht stoppen: {message}",
  "The Z stage is driven by two stepper motors. If one loses steps they desync. This drives Z into the mechanical end-stop so both motors realign, backs off by half, re-homes Z, then returns to the current Z position.":
    "Den Z-Tisch bewegen zwei Schrittmotoren. Verliert einer Schritte, laufen sie auseinander. Hier fährt Z an den mechanischen Anschlag, damit beide Motoren wieder gleich stehen, dann um die Hälfte zurück, macht eine Referenzfahrt und fährt zur aktuellen Z-Position.",
  "Z-Stage Synchronisation": "Z-Synchronisierung",
  "The Z limit switch is temporarily disabled and Z is driven into the mechanical stop. Make sure the stage is clear before starting.":
    "Der Z-Endschalter wird vorübergehend abgeschaltet und Z fährt an den mechanischen Anschlag. Vor dem Start sicherstellen, dass der Tisch frei ist.",
  "Travel (µm)": "Fahrweg (µm)",
  "How far to drive Z out (e.g. 10000 µm). Z then moves back by half.":
    "Wie weit Z hinausfährt (z. B. 10000 µm). Danach fährt Z um die Hälfte zurück.",
  "Start Sync": "Synchronisierung starten",
  Progress: "Fortschritt",

  // src/components/FRAMESettingsController.js
  "Automatic Pixel Calibration": "Pixelgröße automatisch kalibrieren",
  "Manual Pixel Calibration": "Pixelgröße von Hand kalibrieren",
  "Set Lasers": "Laser zuordnen",
  "Frame Homing & Transport": "Referenzfahrt & Transport",
  "Z-Stage Sync": "Z-Synchronisierung",
  "Optical Flow Alignment": "Kameradrehung (Bildfluss)",
  "Encoder Axes": "Achsen mit Encoder",

  // src/components/FrameCalibrationApp.jsx
  "Move to {name} failed: {message}": "Fahrt zu {name} fehlgeschlagen: {message}",
  "Go to (X/Y only, Z stays). Pinholes numbered from the top of the map.":
    "Fahren nach (nur X/Y, Z bleibt). Die Lochblenden sind von oben auf der Karte gezählt.",
  "Report figures not available: {message}": "Die Bilder des Berichts sind nicht verfügbar: {message}",
  "No figures yet - they appear while the calibration runs.":
    "Noch keine Bilder; sie erscheinen während der Kalibrierung.",
  "Expected: {expected}": "Erwartet: {expected}",
  "Measured: {measured}": "Gemessen: {measured}",
  "No calibration stored yet.": "Noch keine Kalibrierung gespeichert.",
  "Objective {slot}": "Objektiv {slot}",
  "{x} × {y} µm/px, rotation {rotation}°, shear {shear}°, residual {residual} px, focus Z {z} µm":
    "{x} × {y} µm/px, Drehung {rotation}°, Scherung {shear}°, Restfehler {residual} px, Fokus Z {z} µm",
  "Stage offset": "Tischversatz",
  Placement: "Lage der Platte",
  "rotation {deg}°": "Drehung {deg}°",
  "rect hole {w} × {h} µm": "Rechteckloch {w} × {h} µm",
  "stage scale over 90 mm {scale}": "Maßstab des Tischs über 90 mm {scale}",
  "Slide in slot {slot}": "Objektträger auf Platz {slot}",
  "0.2 mm pinhole towards {end} (top of the map), rotation in the slot {deg}°":
    "0,2-mm-Loch in Richtung {end} (oben auf der Karte), Drehung auf dem Platz {deg}°",
  "0.2 mm pinhole towards {end} (bottom of the map), rotation in the slot {deg}°":
    "0,2-mm-Loch in Richtung {end} (unten auf der Karte), Drehung auf dem Platz {deg}°",
  "X {x} µm, Y {y} µm (measured, not applied)": "X {x} µm, Y {y} µm (gemessen, nicht übernommen)",
  "Z tilt": "Z-Kippung",
  "slope X {x}, Y {y} µm/mm; Z lifts {um} µm apart":
    "Gefälle X {x}, Y {y} µm/mm; Hubeinheiten {um} µm auseinander",
  "after the Z-Stage Sync (before {um} µm)": "nach der Z-Synchronisierung (vorher {um} µm)",
  "Parfocal offset": "Fokusversatz",
  "{um} µm, both objectives focused at ({x}, {y}) µm": "{um} µm, beide Objektive scharf bei ({x}, {y}) µm",
  Parcentricity: "Mittenversatz",
  "homography from {n} points, residual {px} px": "Homographie aus {n} Punkten, Restfehler {px} px",
  "Re-find via": "Loch wiedergefunden",
  "{um} µm from image centre": "{um} µm neben der Bildmitte",
  "Z direction": "Z-Richtung",
  "towards the sample: {direction} ({source})": "zur Probe: {direction} ({source})",
  "target: {name}": "Vorlage: {name}",
  "Backend not reachable: {message}": "Server nicht erreichbar: {message}",
  "FrameCalibrationController not available: {message}":
    "FrameCalibrationController nicht vorhanden: {message}",
  "Could not save setting: {message}": "Die Einstellung ließ sich nicht speichern: {message}",
  "Download failed": "Herunterladen fehlgeschlagen",
  "Download failed: {message}": "Herunterladen fehlgeschlagen: {message}",
  "Put the 4-slide insert in the stage with a pinhole slide in the leftmost (1) and the rightmost (4) slot, pushed against the stops, and press Start. The microscope homes, finds slot 1's middle (0.3 mm) pinhole, calibrates pixel size, rotation and shear of the camera for each objective, the stage offset and the offset between the objectives, checks the insert rotation and the stage scale with the other pinholes, and stores everything in the setup file. The overview camera is not calibrated with the slides.":
    "Den Einsatz für 4 Objektträger in den Tisch legen, mit je einem Lochblenden-Objektträger ganz links (Platz 1) und ganz rechts (Platz 4), an die Anschläge geschoben, dann „Kalibrierung starten“. Das Mikroskop macht eine Referenzfahrt, sucht das mittlere Loch (0,3 mm) auf Platz 1, kalibriert für jedes Objektiv Pixelgröße, Drehung und Scherung der Kamera, dazu den Tischversatz und den Versatz zwischen den Objektiven, prüft mit den anderen Löchern die Drehung des Einsatzes und den Maßstab des Tischs und speichert alles in der Setup-Datei. Die Übersichtskamera wird mit den Objektträgern nicht kalibriert.",
  "Put the FRAME calibration plate in the holder — well-label side up, A1 notch in the stage-origin corner — and press Start. The microscope homes, finds the plate, calibrates pixel size, rotation and shear of the camera for each objective, the stage offset, the offset between the objectives and the overview camera, and stores everything in the setup file.":
    "Die FRAME-Kalibrierplatte in den Halter legen, die beschriftete Seite nach oben, die A1-Kerbe in die Ecke mit dem Nullpunkt des Tischs, dann „Kalibrierung starten“. Das Mikroskop macht eine Referenzfahrt, sucht die Platte, kalibriert für jedes Objektiv Pixelgröße, Drehung und Scherung der Kamera, dazu den Tischversatz, den Versatz zwischen den Objektiven und die Übersichtskamera, und speichert alles in der Setup-Datei.",
  "report:": "Bericht:",
  "Calibration target": "Kalibriervorlage",
  "Ask which way Z moves": "Nach der Richtung von Z fragen",
  "Without an overview camera": "Ohne Übersichtskamera",
  Always: "Immer",
  "Never (the focus sweep measures it)": "Nie (der Fokusdurchlauf misst sie)",
  "Stage X {x} · Y {y} · Z {z} µm": "Tisch X {x} · Y {y} · Z {z} µm",
  "Plate map (stage = plate coordinates, µm)": "Plattenkarte (Tisch = Plattenkoordinaten, µm)",
  "Red cross: where the objective looks now. Dots: blue search tiles, yellow via found, orange hole edges, purple overview-camera positions. Orange/green outline: measured plate pose.":
    "Rotes Kreuz: dorthin schaut das Objektiv gerade. Punkte: blau Suchkacheln, gelb gefundenes Loch, orange Lochränder, violett Positionen der Übersichtskamera. Umriss in Orange/Grün: gemessene Lage der Platte.",
  "Grey dots: nominal pinholes; green circles: measured ones, with 0.2/0.4 at the ends where the 0.2 mm and 0.4 mm pinholes were found (the slides work either way round).":
    "Graue Punkte: Sollpositionen der Löcher; grüne Kreise: gemessene, mit 0.2/0.4 an den Enden, wo das 0,2-mm- und das 0,4-mm-Loch gefunden wurden (die Objektträger gehen in beiden Richtungen).",
  "Live view:": "Livebild:",
  "Set by the calibration": "Von der Kalibrierung gesetzt",
  "Last run": "Letzter Lauf",
  "exposure {ms} ms, gain {db} dB": "Belichtung {ms} ms, Verstärkung {db} dB",
  Steps: "Schritte",
  "waiting for you": "wartet auf Eingabe",
  Continue: "Weiter",
  "Stored calibration": "Gespeicherte Kalibrierung",
  "Settings (saved in the setup file)": "Einstellungen (in der Setup-Datei gespeichert)",
  "Report: what was expected (yellow), what was measured (green)":
    "Bericht: erwartet (gelb), gemessen (grün)",
  "Download PDF": "PDF herunterladen",
  "Download raw data (ZIP)": "Rohdaten herunterladen (ZIP)",

  // src/components/LaserSettingsController.jsx
  "Could not load lasers: {message}": "Die Laser ließen sich nicht laden: {message}",
  "Could not set PWM for {name}: {message}": "Die PWM für {name} ließ sich nicht setzen: {message}",
  "PWM parameters reported by the firmware. Max value = 2^resolution (fully on). Applying new PWM settings switches the laser off; CAN lasers are read-only.":
    "PWM-Werte, wie sie die Firmware meldet. Höchstwert = 2^Auflösung (ganz an). Neue PWM-Werte schalten den Laser aus; Laser am CAN-Bus sind nur lesbar.",
  Laser: "Laser",
  "ImSwitch range": "Bereich in ImSwitch",
  Value: "Wert",
  Max: "Max.",
  "Resolution (bit)": "Auflösung (Bit)",
  "Frequency (Hz)": "Frequenz (Hz)",
  "Not reported (non-ESP32 laser or old firmware/uc2rest)":
    "Nicht gemeldet (kein ESP32-Laser oder alte Firmware/uc2rest)",

  // src/components/ObjectiveController.js
  "Could not read the stage position: {message}": "Die Tischposition ließ sich nicht lesen: {message}",
  "Store turret position for {slotLabel}?": "Position des Objektivwechslers für {slotLabel} speichern?",
  "The current revolver position A = {value} µm becomes the position that puts {slotLabel} in the beam.":
    "Die aktuelle Stellung A = {value} µm wird die Position, die {slotLabel} in den Strahl bringt.",
  "Store A": "A speichern",
  "Store focus for {slotLabel}?": "Fokus für {slotLabel} speichern?",
  "The current Z = {value} µm becomes the par-focal focus of {slotLabel}. With Z leveling on, switching objectives moves Z by the difference between the two stored foci.":
    "Das aktuelle Z = {value} µm wird der Fokus von {slotLabel}. Mit Z-Ausgleich fährt Z beim Objektivwechsel um den Unterschied der beiden gespeicherten Fokuswerte.",
  "Store Z": "Z speichern",
  "Home the objective turret?": "Referenzfahrt des Objektivwechslers?",
  "The revolver (A axis) drives to its endstop and re-references its position. Make sure nothing obstructs the turret.":
    "Der Objektivwechsler (Achse A) fährt an seinen Endschalter und setzt seine Position neu. Sicherstellen, dass nichts im Weg ist.",
  "Home turret": "Referenzfahrt des Wechslers",
  "Switching to slot {pendingSlot}…": "Wechselt auf Platz {pendingSlot} …",
  "{label} in beam · {currentSlot}": "{label} im Strahl · {currentSlot}",
  "Objective unknown": "Objektiv unbekannt",
  "Calibration wizard": "Kalibrierassistent",
  "Two objectives sit on a motorised revolver. Switching slides the revolver along its A axis to the slot's stored turret position; with Z leveling on, the focus also moves by the difference between the two stored par-focal Z values, so the sample stays in focus. To set them: switch to a slot, centre it with the turret controls, focus on the sample, then press “Use current” for A and Z on that slot's card — or let the calibration wizard walk you through it.":
    "Zwei Objektive sitzen auf einem motorischen Wechsler. Beim Umschalten fährt er entlang seiner Achse A an die gespeicherte Position des Platzes; mit Z-Ausgleich fährt auch der Fokus um den Unterschied der beiden gespeicherten Z-Werte, und die Probe bleibt scharf. So werden sie gesetzt: auf einen Platz umschalten, mit der Steuerung des Wechslers zentrieren, auf die Probe scharfstellen und auf der Karte dieses Platzes bei A und Z „Aktuellen Wert“ drücken. Oder den Kalibrierassistenten verwenden, der Schritt für Schritt hindurchführt.",
  Turret: "Objektivwechsler",
  "Live view": "Livebild",
  "Re-reference the revolver against its endstop, e.g. after a power cycle or a stall.":
    "Den Objektivwechsler am Endschalter neu referenzieren, z. B. nach dem Einschalten oder wenn er stecken geblieben ist.",
  "steps/s": "Schritte/s",
  "steps/s²": "Schritte/s²",

  // src/components/ObjectiveCalibrationWizard.js
  "Setup Instructions": "Vorbereitung",
  "Calibrate Slot 1 (X0)": "Platz 1 kalibrieren (X0)",
  "Calibrate Slot 2 (X1)": "Platz 2 kalibrieren (X1)",
  "Calibrate Focus Z0": "Fokus Z0 kalibrieren",
  "Calibrate Focus Z1": "Fokus Z1 kalibrieren",
  Complete: "Fertig",
  "Objective Calibration Wizard": "Kalibrierassistent für die Objektive",

  // src/components/ObjectiveTurretView.jsx
  "between slots": "zwischen den Plätzen",
  "(not confirmed by the backend)": "(vom Server nicht bestätigt)",
  "(backend: {name})": "(Server: {name})",
  "no motor": "kein Motor",
  "no stored focus": "kein Fokus gespeichert",
  "at stored focus": "am gespeicherten Fokus",
  "{dz} µm from stored focus": "{dz} µm neben dem gespeicherten Fokus",
  "Objective turret. In beam: {beamText}. A {aText}. Z {zText}.":
    "Objektivwechsler. Im Strahl: {beamText}. A {aText}. Z {zText}.",

  // src/components/objective/ObjectiveJogPanel.jsx
  "Turret (A)": "Wechsler (A)",
  "slides the revolver": "verschiebt den Objektivwechsler",
  "Move turret by {um} µm": "Objektivwechsler um {um} µm bewegen",
  "Focus (Z)": "Fokus (Z)",
  "+ moves towards the sample": "+ fährt zur Probe hin",
  "Move focus by {um} µm": "Fokus um {um} µm bewegen",
  "Stored focus": "Gespeicherter Fokus",
  "moves with Z, and the Z limit with it": "geht mit Z mit, und die Z-Grenze auch",
  "first go to Z {z} µm": "zuerst auf Z {z} µm fahren",
  "Move stored focus by {um} µm": "Gespeicherten Fokus um {um} µm verschieben",

  // src/components/objective/ObjectiveSlotCard.jsx
  "Save {label}": "{label} speichern",
  "Use current": "Aktuellen Wert",
  "Edit {label}": "{label} bearbeiten",
  Edit: "Bearbeiten",
  Magnification: "Vergrößerung",
  NA: "NA",
  "The pixel size drives stitching, tiling and click-to-move — keep it in sync with the mounted objective.":
    "Mit der Pixelgröße rechnen Zusammensetzen, Kacheln und Klick-Fahrten: Sie muss zum eingesetzten Objektiv passen.",
  "Stored positions": "Gespeicherte Positionen",
  "Revolver A position that puts this objective under the optical axis.":
    "Stellung der Achse A, die dieses Objektiv auf die optische Achse bringt.",
  "Z at which this objective is in focus. With Z leveling on, switching moves Z by the difference between the two stored foci.":
    "Z, bei dem dieses Objektiv scharf ist. Mit Z-Ausgleich fährt Z beim Umschalten um den Unterschied der beiden gespeicherten Fokuswerte.",

  // src/components/wizard-steps/WizardStep1.js
  "Welcome to the Objective Calibration Wizard": "Willkommen beim Kalibrierassistenten für die Objektive",
  "This wizard will guide you through calibrating the objective positions for slots 1 and 2, including both the switching positions (X0, X1) and focus positions (Z0, Z1).":
    "Der Assistent führt durch das Kalibrieren der Plätze 1 und 2: die Umschaltpositionen (X0, X1) und die Fokuspositionen (Z0, Z1).",
  "Before You Begin - Setup Requirements": "Bevor es losgeht: Vorbereitung",
  "Remove Objective Lenses": "Objektive herausnehmen",
  "Carefully unscrew and remove both objective lenses from slots 1 and 2":
    "Beide Objektive vorsichtig aus den Plätzen 1 und 2 herausschrauben",
  "Remove Camera": "Kamera abnehmen",
  "Unscrew and remove the camera from the C-mount": "Die Kamera vom C-Mount abschrauben",
  "Insert Calibration Piece": "Kalibrierstück einsetzen",
  "Insert the calibration piece into the C-mount slot and light it up":
    "Das Kalibrierstück in den C-Mount einsetzen und beleuchten",
  "Insert RMS Crosshair": "RMS-Fadenkreuz einsetzen",
  "Insert the RMS threaded crosshair into one of the objective slots":
    "Das Fadenkreuz mit RMS-Gewinde in einen der Objektivplätze schrauben",
  "📷 Setup Reference Image Placeholder": "📷 Platzhalter für das Referenzbild",
  "(Image showing calibration piece and crosshair setup will be displayed here)":
    "(Hier kommt ein Bild vom Kalibrierstück und dem Fadenkreuz)",
  "What This Wizard Will Do": "Was der Assistent macht",
  "Steps 2-3:": "Schritte 2–3:",
  "Calibrate the X0 and X1 positions (objective switching positions)":
    "Die Positionen X0 und X1 kalibrieren (Umschalten der Objektive)",
  "Steps 4-5:": "Schritte 4–5:",
  "Calibrate the Z0 and Z1 positions (focus positions for each objective)":
    "Die Positionen Z0 und Z1 kalibrieren (Fokus je Objektiv)",
  "Step 6:": "Schritt 6:",
  "Complete the calibration and return to normal operation":
    "Die Kalibrierung abschließen und zum normalen Betrieb zurückkehren",
  "Important:": "Wichtig:",
  "Make sure you have completed all setup steps above before proceeding. The live view will be available in the next steps to help guide the calibration process.":
    "Erst alle Vorbereitungen oben abschließen, dann weiter. In den nächsten Schritten hilft das Livebild beim Kalibrieren.",

  // src/components/wizard-steps/WizardStep2.js
  "Save X0 position as {currentPosition}?": "Position X0 als {currentPosition} speichern?",
  "Invalid position value": "Ungültiger Positionswert",
  "Step 2: Calibrate Slot 1 (X0 Position)": "Schritt 2: Platz 1 kalibrieren (Position X0)",
  "Home the objective lens and then move to slot 1 position. Adjust the position to center the beam spot with the crosshair center, then save the X0 position.":
    "Eine Referenzfahrt des Wechslers machen und auf Platz 1 fahren. Die Position so einstellen, dass der Strahlfleck in der Mitte des Fadenkreuzes liegt, dann X0 speichern.",
  "1. Home the Objective": "1. Referenzfahrt des Objektivwechslers",
  "Homed ✓": "Referenzfahrt erledigt ✓",
  "Home Objective": "Referenzfahrt starten",
  "2. Move to Slot 1 or Custom Position": "2. Auf Platz 1 oder eine eigene Position fahren",
  "Move to Slot 1 Again": "Noch einmal auf Platz 1 fahren",
  "Move to Slot 1": "Auf Platz 1 fahren",
  "Custom Position": "Eigene Position",
  Go: "Los",
  "3. Adjust Position": "3. Position einstellen",
  "Current Position:": "Aktuelle Position:",
  "Use the buttons below to align the beam spot with the crosshair center:":
    "Mit den Tasten unten den Strahlfleck in die Mitte des Fadenkreuzes bringen:",
  "4. Save X0 Position": "4. Position X0 speichern",
  "Save Current Position as X0": "Aktuelle Position als X0 speichern",
  "Objective 1 Information": "Angaben zu Objektiv 1",
  "Commit Changes": "Änderungen übernehmen",

  // src/components/wizard-steps/WizardStep3.js
  "Save X1 position as {currentPosition}?": "Position X1 als {currentPosition} speichern?",
  "Moved to custom position: {pos}": "An die eigene Position gefahren: {pos}",
  "Step 3: Calibrate Slot 2 (X1 Position)": "Schritt 3: Platz 2 kalibrieren (Position X1)",
  "The objective will now move to slot 2 position. Adjust the position to center the beam spot with the crosshair center, then save the X1 position.":
    "Der Wechsler fährt jetzt auf Platz 2. Die Position so einstellen, dass der Strahlfleck in der Mitte des Fadenkreuzes liegt, dann X1 speichern.",
  "1. Move to Slot 2 or Custom Position": "1. Auf Platz 2 oder eine eigene Position fahren",
  "Move to Slot 2 Again": "Noch einmal auf Platz 2 fahren",
  "Move to Slot 2": "Auf Platz 2 fahren",
  "2. Adjust Position": "2. Position einstellen",
  "3. Save X1 Position": "3. Position X1 speichern",
  "Save Current Position as X1": "Aktuelle Position als X1 speichern",
  "Objective 2 Information": "Angaben zu Objektiv 2",

  // src/components/wizard-steps/WizardStep4.js
  "Save Z0 focus position as {zVal}?": "Fokusposition Z0 als {zVal} speichern?",
  "Step 4: Calibrate Focus Position Z0": "Schritt 4: Fokusposition Z0 kalibrieren",
  "Insert objectives into slots 1 and 2, add a sample, switch to objective 1, find a feature to focus on, and save the Z0 focus position.":
    "Die Objektive in die Plätze 1 und 2 einsetzen, eine Probe auflegen, auf Objektiv 1 umschalten, auf eine Struktur scharfstellen und Z0 speichern.",
  "Live View with XYZ Controls": "Livebild mit XYZ-Steuerung",
  "1. Hardware Setup": "1. Aufbau",
  "Insert objective lenses into slots 1 and 2": "Objektive in die Plätze 1 und 2 einsetzen",
  "Screw in both objectives securely": "Beide Objektive fest einschrauben",
  "Insert a sample": "Eine Probe auflegen",
  "Place a sample with visible features under the objectives":
    "Eine Probe mit sichtbarer Struktur über die Objektive legen",
  "Setup Complete ✓": "Aufbau fertig ✓",
  "Mark Setup Complete": "Aufbau ist fertig",
  "2. Switch to Objective 1": "2. Auf Objektiv 1 umschalten",
  "On Objective 1 ✓": "Objektiv 1 aktiv ✓",
  "Switch to Objective 1": "Auf Objektiv 1 umschalten",
  "3. Find Focus": "3. Fokus suchen",
  "Use the XYZ joystick controls below the live view to:": "Mit der XYZ-Steuerung unter dem Livebild:",
  "• Move X/Y to find a feature on your sample": "• X/Y fahren, bis eine Struktur der Probe zu sehen ist",
  "Use the arrow buttons for X/Y movement": "Für X/Y die Pfeiltasten verwenden",
  "• Adjust Z to achieve sharp focus": "• Z einstellen, bis das Bild scharf ist",
  "Use the +/- buttons for Z movement (focus)": "Für Z (Fokus) die Tasten +/− verwenden",
  "4. Save Z0 Focus Position": "4. Fokusposition Z0 speichern",
  "Current Positions:": "Aktuelle Positionen:",
  "Save Current Z as Z0": "Aktuelles Z als Z0 speichern",
  "Tip:": "Tipp:",
  "Once you have a sharp focus on a feature, click “Save Current Z as Z0” to store this focus position for objective 1.":
    "Sobald eine Struktur scharf ist, „Aktuelles Z als Z0 speichern“ drücken. Das ist die Fokusposition für Objektiv 1.",

  // src/components/wizard-steps/WizardStep5.js
  "Save Z1 focus position as {zVal}?": "Fokusposition Z1 als {zVal} speichern?",
  "Step 5: Calibrate Focus Position Z1": "Schritt 5: Fokusposition Z1 kalibrieren",
  "Switch to objective 2, find the same feature (or a similar one), achieve sharp focus, and save the Z1 focus position.":
    "Auf Objektiv 2 umschalten, dieselbe (oder eine ähnliche) Struktur suchen, scharfstellen und Z1 speichern.",
  "1. Switch to Objective 2": "1. Auf Objektiv 2 umschalten",
  "Switch to the second objective to calibrate its focus position.":
    "Auf das zweite Objektiv umschalten, um seine Fokusposition zu kalibrieren.",
  "On Objective 2 ✓": "Objektiv 2 aktiv ✓",
  "Switch to Objective 2": "Auf Objektiv 2 umschalten",
  "2. Find Focus": "2. Fokus suchen",
  "Use the XYZ joystick controls to:": "Mit der XYZ-Steuerung:",
  "• Navigate to the same feature you used for Z0 calibration (or a similar feature)":
    "• Zu derselben Struktur fahren wie bei Z0 (oder zu einer ähnlichen)",
  "• Adjust the Z position to achieve sharp focus with objective 2":
    "• Z einstellen, bis das Bild mit Objektiv 2 scharf ist",
  "• The focus position may be different due to objective variations":
    "• Die Fokusposition kann abweichen, weil sich die Objektive unterscheiden",
  "3. Save Z1 Focus Position": "3. Fokusposition Z1 speichern",
  "Save Current Z as Z1": "Aktuelles Z als Z1 speichern",
  "Calibration Summary": "Zusammenfassung der Kalibrierung",
  "X0 (Slot 1):": "X0 (Platz 1):",
  "X1 (Slot 2):": "X1 (Platz 2):",
  "Z0 (Focus 1):": "Z0 (Fokus 1):",
  "Z1 (Focus 2):": "Z1 (Fokus 2):",
  "Almost Done!": "Fast fertig!",
  "Once you save the Z1 position, you'll have completed the full objective calibration process.":
    "Mit dem Speichern von Z1 ist die Kalibrierung der Objektive abgeschlossen.",

  // src/components/wizard-steps/WizardStep6.js
  "Calibration Complete!": "Kalibrierung fertig!",
  "🎉 Congratulations! You have successfully calibrated all objective positions. Your microscope is now ready for use with automatic objective switching and focus.":
    "🎉 Alle Positionen der Objektive sind kalibriert. Das Mikroskop kann jetzt Objektive samt Fokus automatisch umschalten.",
  "⚠️ Some calibration values may be missing. Please review the summary below and consider re-running the calibration for any missing values.":
    "⚠️ Einige Werte fehlen womöglich. Bitte die Zusammenfassung unten prüfen und die Kalibrierung für fehlende Werte wiederholen.",
  "X0 Position (Objective Slot 1)": "Position X0 (Objektivplatz 1)",
  "Value: {value}": "Wert: {value}",
  "Not calibrated": "Nicht kalibriert",
  "X1 Position (Objective Slot 2)": "Position X1 (Objektivplatz 2)",
  "Z0 Position (Focus for Objective 1)": "Position Z0 (Fokus für Objektiv 1)",
  "Z1 Position (Focus for Objective 2)": "Position Z1 (Fokus für Objektiv 2)",
  "What's Next?": "Wie geht es weiter?",
  "Your objective calibration is now complete. You can:": "Die Objektive sind jetzt kalibriert. Damit geht:",
  "• Use automatic objective switching": "• Objektive automatisch umschalten",
  "The system will now automatically move to the correct position when switching objectives":
    "Beim Umschalten fährt das System jetzt von selbst an die richtige Position",
  "• Benefit from automated focus": "• Fokus automatisch mitführen",
  "The system will automatically adjust focus when switching between objectives":
    "Beim Umschalten zwischen den Objektiven stellt das System den Fokus nach",
  "• Return to normal operation": "• Zum normalen Betrieb zurückkehren",
  "Close this wizard to return to the main objective controller interface":
    "Den Assistenten schließen, um zur Steuerung des Objektivwechslers zurückzukehren",
  "Return to Main Controller": "Zurück zum Objektivwechsler",
  "Restart Calibration": "Kalibrierung neu starten",
  "💡 Tips for Best Results": "💡 Tipps für gute Ergebnisse",
  "Regular Recalibration:": "Regelmäßig kalibrieren:",
  "Consider re-running this calibration if you change objectives or notice focus drift.":
    "Die Kalibrierung wiederholen, wenn Objektive gewechselt werden oder der Fokus wandert.",
  "Fine Adjustments:": "Feineinstellung:",
  "You can still make manual adjustments in the main controller if needed.":
    "Von Hand lässt sich beim Objektivwechsler weiterhin alles nachstellen.",
  "Backup Settings:": "Werte notieren:",
  "Consider noting down these calibration values for future reference.":
    "Die Kalibrierwerte am besten aufschreiben.",

  // FrameCalibrationApp.jsx: settings
  "Search radius (µm)": "Suchradius (µm)",
  "Search radius 2nd objective (µm)": "Suchradius 2. Objektiv (µm)",
  "Focus search from home (µm)": "Fokussuche ab Referenz (µm)",
  "Focus step (µm)": "Fokusschritt (µm)",
  "Via exposure (× live exposure)": "Belichtung am Loch (× Livebild)",
  "Shortest exposure (ms; less gain below)": "Kürzeste Belichtung (ms; darunter weniger Verstärkung)",
  "Z tilt: focus window per point (± µm)": "Z-Kippung: Fokusfenster je Punkt (± µm)",
  "Light source": "Lichtquelle",
  "Light value (0 = keep)": "Lichtwert (0 = so lassen)",
  "Light for overview camera (room light)": "Licht für die Übersichtskamera (Raumlicht)",
  "Overview exposure at full light (ms)": "Belichtung der Übersicht bei vollem Licht (ms)",
  "Travel probe: max distance from home (µm)": "Fahrwegmessung: größter Abstand von der Referenz (µm)",
  "Travel limit margin inside the end switch (µm)": "Abstand der Fahrgrenze zum Endschalter (µm)",
  "Z direction check: move off the end switch (µm)": "Prüfung der Z-Richtung: Weg vom Endschalter (µm)",
  "Maximum camera gain during the run": "Höchste Kameraverstärkung während der Kalibrierung",
  "Set the camera exposure automatically": "Belichtung der Kamera automatisch einstellen",
  "Measure X/Y travel range (drives to the far end switches)":
    "Fahrbereich X/Y messen (fährt an die hinteren Endschalter)",
  "Second objective": "Zweites Objektiv",
  "Placement check": "Lage der Platte prüfen",
  "Z tilt: measure the focus plane, re-sync the Z lifts if > 50 µm apart":
    "Z-Kippung: Fokusebene messen, Hubeinheiten ab 50 µm Unterschied synchronisieren",
  "Ask me when autofocus fails": "Nachfragen, wenn der Autofokus scheitert",

  // FrameCalibrationController.py: steps, states, questions
  "Preflight: cameras, light, stage": "Vorprüfung: Kameras, Licht, Tisch",
  "Home Z, X, Y and turret (verified)": "Referenzfahrt Z, X, Y und Objektivwechsler (geprüft)",
  "Z direction towards the sample": "Z-Richtung zur Probe",
  "Travel range X/Y (end switches)": "Fahrbereich X/Y (Endschalter)",
  "Motion directions (overview camera)": "Fahrtrichtungen (Übersichtskamera)",
  "First objective: find via, focus, affine": "Erstes Objektiv: Loch suchen, Fokus, affine Matrix",
  "Stage offset: stage = plate coordinates": "Tischversatz: Tisch = Plattenkoordinaten",
  "Plate placement in the holder": "Lage der Platte im Halter",
  "Z tilt: focus plane, Z-lift sync": "Z-Kippung: Fokusebene, Synchronisierung der Hubeinheiten",
  "Backlash X/Y": "Umkehrspiel X/Y",
  "Second objective: focus, parcentricity, affine": "Zweites Objektiv: Fokus, Mittenversatz, affine Matrix",
  "Overview camera mapping": "Zuordnung der Übersichtskamera",
  "Verify and save": "Prüfen und speichern",
  warn: "Hinweis",
  pending: "offen",
  aborted: "abgebrochen",
  skipped: "ausgelassen",
  "Calibration complete": "Kalibrierung fertig",
  "Calibration complete (with warnings)": "Kalibrierung fertig (mit Hinweisen)",
  "Aborted by user": "Abgebrochen",
  "No clear focus found. Focus on the plate (the rays around the centre via) with the Z buttons, then press Continue.":
    "Kein klarer Fokus gefunden. Mit den Z-Tasten auf die Platte scharfstellen (die Strahlen um das mittlere Loch), dann „Weiter“.",
  "No clear focus found. Focus on the pinhole of the slide in slot 1 with the Z buttons, then press Continue.":
    "Kein klarer Fokus gefunden. Mit den Z-Tasten auf das Loch des Objektträgers auf Platz 1 scharfstellen, dann „Weiter“.",
  "Z moved {um} µm off its end switch ({direction}). Look at the objective: did it move towards the sample holder (up on the inverted FRAME) or away from it?":
    "Z ist {um} µm vom Endschalter weggefahren ({direction}). Auf das Objektiv schauen: Hat es sich zum Probenhalter hin bewegt (beim inversen FRAME nach oben) oder von ihm weg?",
  "towards the sample": "zur Probe hin",
  "away from the sample": "von der Probe weg",
  "FRAME calibration plate Rev E": "FRAME-Kalibrierplatte Rev E",
  "4-slide insert with pinhole slides in slots 1 and 4":
    "Einsatz für 4 Objektträger, Lochblenden auf Platz 1 und 4",

  // CollisionProbePanel.js: states
  "Measuring the rest level…": "Ruhewert wird gemessen …",
  "Approaching…": "Fährt heran …",
  "Contact — measuring the response…": "Kontakt: Antwort des Sensors wird gemessen …",
  "Moving back…": "Fährt zurück …",
  "Contact found": "Kontakt gefunden",
  "No contact": "Kein Kontakt",
  "The board tripped": "Die Platine hat ausgelöst",

  // ReadNoiseCalibrationTab.js: steps
  Setup: "Einrichten",
  Compute: "Berechnen",

  // homing and Z sync: states and messages of the stage
  homing: "läuft",
  done: "fertig",
  cancelled: "abgebrochen",
  deviation: "Abweichung",
  "Homing Z axis": "Referenzfahrt in Z",
  "Lifting Z to safe height": "Z fährt auf eine sichere Höhe",
  "Homing X axis": "Referenzfahrt in X",
  "Homing Y axis": "Referenzfahrt in Y",
  "Moving to safe XY position": "Fährt an eine sichere X/Y-Position",
  "Restoring Z position": "Z fährt zurück",
  "Frame homing complete": "Referenzfahrt fertig",
  "Frame homing cancelled": "Referenzfahrt abgebrochen",
  "Z-stage sync cancelled": "Z-Synchronisierung abgebrochen",
  "Z-stage synchronisation complete": "Z-Synchronisierung fertig",

  // FrameCalibrationApp.jsx: places to go to
  "Centre via": "Mittleres Loch",
  "Round hole": "Rundes Loch",
  "Rect hole": "Rechteckloch",
  nominal: "Sollwert",

  // App.jsx: buttons in messages
  "See the result": "Ergebnis ansehen",
  "Show the files": "Dateien zeigen",

  // RunNotifier.jsx, RunPanel.jsx: start and end of a scan, in any app
  "Imaging started.": "Die Aufnahme läuft.",
  "Your imaging is finished. Do you want to see the result?": "Die Aufnahme ist fertig. Ergebnis ansehen?",
  "Your imaging is finished.": "Die Aufnahme ist fertig.",
  "Imaging ended early. {reason}": "Die Aufnahme wurde vorzeitig beendet. {reason}",
  "Imaging finished. The stitched image is still being written; a message comes when it is ready.":
    "Die Aufnahme ist fertig. Das Gesamtbild wird noch geschrieben; eine Meldung kommt, sobald es bereit ist.",
  "The scan ended early": "Der Scan wurde vorzeitig beendet",
  "The image is still being written. It appears here when it is ready.":
    "Das Bild wird noch geschrieben. Es erscheint hier, sobald es fertig ist.",
  "The camera sends no pictures. Check its cable, then restart ImSwitch.":
    "Die Kamera sendet keine Bilder. Kabel prüfen, dann ImSwitch neu starten.",
  "The camera sent no pictures: it gets no trigger signal. Check the trigger cable, or turn performance mode off.":
    "Die Kamera hat keine Bilder geliefert: Bei ihr kommt kein Triggersignal an. Triggerkabel prüfen oder den Schnellmodus ausschalten.",
  "No pictures were taken: the stage controller sends no trigger messages. Update its firmware, or turn performance mode off.":
    "Es wurden keine Bilder aufgenommen: Die Tischsteuerung sendet keine Triggermeldungen. Ihre Firmware aktualisieren oder den Schnellmodus ausschalten.",

  // experimentSteps.js, ExperimentSummary.js
  "to fill in": "noch offen",
  "only the current place": "nur die aktuelle Stelle",
  "{n} positions": "{n} Positionen",
  "{n} channels": "{n} Kanäle",
  "At the pace of the last scan ({move} s to the next field, {image} s per image).":
    "Im Tempo des letzten Scans ({move} s bis zum nächsten Bildfeld, {image} s je Bild).",
  "A rough guess: no scan was timed on this microscope yet.":
    "Grob geschätzt: An diesem Mikroskop wurde noch kein Scan gemessen.",
  "With {n} focus points of about {s} s.": "Mit {n} Fokuspunkten zu je etwa {s} s.",
  "Large images are written for a while afterwards, in the background.":
    "Große Bilder werden danach noch eine Weile im Hintergrund geschrieben.",
  "Ashlar stitching stopped": "Zusammensetzen mit Ashlar gestoppt",
  "No stitching process running": "Es wird gerade nichts zusammengesetzt",
  "Failed to stop Ashlar stitching": "Ashlar ließ sich nicht stoppen",

  // OutputDimension.js: what is saved and how
  autofocus: "Autofokus",
  "focus map": "Fokuskarte",
  "even brightness": "gleichmäßige Helligkeit",
  "Save the images as": "Bilder speichern als",
  "One image per slide or area, all fields put together. Opens in the viewer here, in Fiji and in QuPath.":
    "Ein Bild je Objektträger oder Bereich, alle Bildfelder zusammengesetzt. Öffnet sich im Bildbetrachter hier, in Fiji und in QuPath.",
  "Compressed, with pixel size, channels, Z and time in the file. It is written after the scan, in the background: minutes for a whole slide. The next scan can start meanwhile.":
    "Komprimiert, mit Pixelgröße, Kanälen, Z und Zeit in der Datei. Es wird nach dem Scan im Hintergrund geschrieben: Minuten für einen ganzen Objektträger. Der nächste Scan kann in der Zeit schon starten.",
  "The same image as a folder of many small files, ready when the scan ends. Opens in the viewer here and in napari.":
    "Dasselbe Bild als Ordner mit vielen kleinen Dateien, fertig mit dem Ende des Scans. Öffnet sich im Bildbetrachter hier und in napari.",
  "For very large images and for servers: a program reads only the part it shows. Compressed while the scan runs.":
    "Für sehr große Bilder und für Server: Ein Programm liest nur den Teil, den es zeigt. Wird schon während des Scans komprimiert.",
  "Every field as a file of its own, just as the camera took it.":
    "Jedes Bildfeld als eigene Datei, genau wie von der Kamera aufgenommen.",
  "For your own analysis, or to put the fields together later. The position is in the file name. Not compressed, so they take the most space.":
    "Für eigene Auswertungen oder um die Bildfelder später zusammenzusetzen. Die Position steht im Dateinamen. Nicht komprimiert, daher der größte Platzbedarf.",
  "Smaller copies for smooth zooming": "Kleinere Kopien für flüssiges Zoomen",
  "Adds the image in 1/2, 1/4 and 1/8 of its size, for programs that zoom slowly without them.":
    "Legt das Bild auch in 1/2, 1/4 und 1/8 seiner Größe ab, für Programme, die sonst langsam zoomen.",
  "Also called a resolution pyramid. It is made after the scan, for a whole slide this takes minutes. The viewer here works without it.":
    "Auch Auflösungspyramide genannt. Sie entsteht nach dem Scan, bei einem ganzen Objektträger dauert das Minuten. Der Bildbetrachter hier kommt ohne sie aus.",
  "Nothing is chosen: the images would not be saved.": "Nichts gewählt: Die Bilder würden nicht gespeichert.",
  "Every field is written twice, as a file and into the whole image. The disk sets the pace of a scan: one of the two is faster.":
    "Jedes Bildfeld wird zweimal geschrieben, als Datei und ins Gesamtbild. Der Datenträger bestimmt das Tempo eines Scans: Mit nur einem von beiden geht es schneller.",
  "Improve the whole image": "Gesamtbild verbessern",
  "Even brightness": "Gleichmäßige Helligkeit",
  "Brightens the darker corners of each field, so that no grid shows in the whole image. The colours stay natural: the middle of each field stays as the camera took it.":
    "Hellt die dunkleren Ecken jedes Bildfelds auf, damit im Gesamtbild kein Raster zu sehen ist. Die Farben bleiben natürlich: Die Mitte jedes Bildfelds bleibt so, wie die Kamera sie aufgenommen hat.",
  "Each field is divided by a picture of clear glass (shading or flat-field correction), each colour for itself, so the seams have no colour cast. For transmitted light. Individual TIFFs stay as they were taken, and the picture of the glass is saved with the run.":
    "Jedes Bildfeld wird durch ein Bild von klarem Glas geteilt (Shading- oder Flat-Field-Korrektur), jede Farbe für sich, damit die Nähte keinen Farbstich haben. Für Durchlicht. Einzelne TIFFs bleiben wie aufgenommen, und das Bild vom Glas wird mit dem Lauf gespeichert.",
  "Only for the whole image: choose OME-TIFF or OME-Zarr too.":
    "Nur für das Gesamtbild: Auch OME-TIFF oder OME-Zarr wählen.",
  "The scan first takes a picture of clear glass at X {x}, Y {y} µm.":
    "Der Scan nimmt zuerst ein Bild von klarem Glas bei X {x}, Y {y} µm auf.",
  "Uses the picture of clear glass stored for this objective. Without one, nothing is corrected. “Detect tissue” also finds a clear place.":
    "Verwendet das gespeicherte Bild von klarem Glas für dieses Objektiv. Ohne ein solches wird nichts korrigiert. „Gewebe finden“ findet auch eine freie Stelle.",
  "The glass is clear here": "Hier ist das Glas frei",
  "Use the stored picture": "Gespeichertes Bild verwenden",
  "Fine stitching (Ashlar)": "Genaues Zusammensetzen (Ashlar)",
  "Fits the fields together by what they show where they overlap, like the pictures of a panorama. For when the edges do not match.":
    "Setzt die Bildfelder nach dem zusammen, was sie dort zeigen, wo sie überlappen, wie die Bilder eines Panoramas. Für den Fall, dass die Kanten nicht zusammenpassen.",
  "Otherwise the fields are placed where the stage was. Ashlar is a separate program that moves each field by a few µm until the overlaps match. It needs individual TIFFs and fields that overlap (Tiling step, about 10 %).":
    "Sonst liegen die Bildfelder dort, wo der Tisch stand. Ashlar ist ein eigenes Programm, das jedes Bildfeld um einige µm verschiebt, bis die Überlappungen passen. Es braucht einzelne TIFFs und Bildfelder, die überlappen (Schritt „Kacheln“, etwa 10 %).",
  "It does not start on its own: press “Stitch Now” at the top when the scan is done. It takes minutes.":
    "Startet nicht von selbst: nach dem Scan oben auf „Jetzt zusammensetzen“ drücken. Das dauert Minuten.",
  "The fields do not overlap yet: set about 10 % in the Tiling step.":
    "Die Bildfelder überlappen noch nicht: im Schritt „Kacheln“ etwa 10 % einstellen.",
  "Turns the stage positions into pixels. It is set from the objective.":
    "Rechnet die Tischpositionen in Pixel um. Wird vom Objektiv übernommen.",
  "How far a field may be moved at most.": "Wie weit ein Bildfeld höchstens verschoben werden darf.",
  "The channel to compare the fields by, counted from 0. Take one that shows a lot everywhere.":
    "Der Kanal, in dem die Bildfelder verglichen werden, gezählt ab 0. Am besten einer, der überall viel zeigt.",
  Speed: "Tempo",
  "Wait after each move": "Warten nach jeder Bewegung",
  "The stage still shakes a little when it stops. Blurred fields: wait longer. In a hurry: try less.":
    "Der Tisch schwingt nach dem Anhalten noch etwas nach. Unscharfe Bildfelder: länger warten. Wenn es schnell gehen soll: weniger versuchen.",
  "Performance mode": "Schnellmodus",
  "The stage controller moves, switches the light and triggers the camera on its own, without waiting for the computer. Faster for large areas. Not sure? Leave it off.":
    "Die Tischsteuerung fährt, schaltet das Licht und löst die Kamera selbst aus, ohne auf den Computer zu warten. Schneller bei großen Bereichen. Im Zweifel ausgeschaltet lassen.",
  "Also called hardware triggering. While such a scan runs, the live image stands still. Each area is scanned as its full rectangle, all of it at one height, unless the scan is strobed. Lights with different exposures, planes at uneven distances and patterns of the LED matrix need the computer: such a scan runs in the normal mode, and a message says so.":
    "Auch Hardware-Trigger genannt. Während eines solchen Scans steht das Livebild still. Jeder Bereich wird als volles Rechteck aufgenommen, ganz in einer Höhe, außer der Scan ist geblitzt. Lichter mit verschiedenen Belichtungszeiten, Ebenen mit ungleichen Abständen und Muster der LED-Matrix brauchen den Computer: Ein solcher Scan läuft im normalen Modus, und eine Meldung sagt das.",
  "Not used in performance mode: {what}.": "Im Schnellmodus nicht verwendet: {what}.",
  "At each field": "An jedem Bildfeld",
  "The stage stops": "Der Tisch hält an",
  "The stage keeps moving, a flash takes the picture (strobed scan)":
    "Der Tisch fährt weiter, ein Blitz nimmt das Bild auf (geblitzter Scan)",
  "Strobed, the stage travels through each line of fields without a stop. The flash is so short that the pictures are sharp. Every line has the height of the focus map there. A long scan is as fast as the drive saves the images.":
    "Geblitzt fährt der Tisch ohne Halt durch jede Zeile von Bildfeldern. Der Blitz ist so kurz, dass die Bilder scharf sind. Jede Zeile hat die Höhe der Fokuskarte an dieser Stelle. Ein langer Scan ist so schnell, wie das Laufwerk die Bilder speichert.",
  "For one light. The length of its flash sets the brightness, not the exposure time. Calibrate the flash with the objective of the scan:":
    "Für ein einziges Licht. Die Länge seines Blitzes bestimmt die Helligkeit, nicht die Belichtungszeit. Den Blitz mit dem Objektiv des Scans kalibrieren:",
  "Camera trigger": "Auslösen der Kamera",
  "By cable from the controller": "Per Kabel von der Steuerung",
  "By the computer, no cable needed": "Vom Computer, ohne Kabel",
  "By cable is the most exact. Without a cable the controller tells the computer at each field, and the computer triggers the camera: a little slower.":
    "Per Kabel ist es am genauesten. Ohne Kabel meldet die Steuerung jedes Bildfeld an den Computer, und der löst die Kamera aus: etwas langsamer.",
  "Time for each image": "Zeit je Bild",
  "From the trigger until the stage moves on. It waits longer when the camera needs longer.":
    "Vom Auslösen bis zur Weiterfahrt. Braucht die Kamera länger, wartet der Tisch länger.",

  // TilingDimension.js: what becomes of the fields
  "The fields are saved one by one, not put together.":
    "Die Bildfelder werden einzeln gespeichert, nicht zusammengesetzt.",
  "The fields are put together with Ashlar: it needs an overlap of about 10 %.":
    "Die Bildfelder werden mit Ashlar zusammengesetzt: Dafür müssen sie etwa 10 % überlappen.",
  "The fields are put together into one image, each where the stage was.":
    "Die Bildfelder werden zu einem Bild zusammengesetzt, jedes dort, wo der Tisch stand.",
  "Change this in “Output”": "In „Ausgabe“ ändern",

  // ExtendedLEDMatrixController.jsx: halves
  "Left side": "Links",
  "Right side": "Rechts",

  // VizarrViewer.jsx: the image viewer
  "All apps": "Alle Apps",
  "Clear the search": "Suche leeren",
  "Image Viewer": "Bildbetrachter",
  "Image Viewer - your scans and stacks, OME-TIFF and OME-Zarr":
    "Bildbetrachter: die eigenen Scans und Stapel, OME-TIFF und OME-Zarr",
  "Your scans and stacks, up to whole slides: opens OME-TIFF and OME-Zarr, without an internet connection.":
    "Die eigenen Scans und Stapel bis zum ganzen Objektträger: öffnet OME-TIFF und OME-Zarr, ohne Internetverbindung.",
  "No image here: not an OME-Zarr store, or a TIFF layout the viewer cannot read.":
    "Hier ist kein Bild: kein OME-Zarr oder ein TIFF, das der Bildbetrachter nicht lesen kann.",
  "Not an OME-NGFF image or plate.": "Kein OME-NGFF-Bild und keine OME-NGFF-Platte.",
  "Not an OME-NGFF image.": "Kein OME-NGFF-Bild.",
  "Could not list the images: {error}": "Die Bilder ließen sich nicht auflisten: {error}",
  "Could not open {name}: {error}": "{name} ließ sich nicht öffnen: {error}",
  "Could not read a part of the image: {error}": "Ein Teil des Bildes ließ sich nicht lesen: {error}",
  "Scan or recording": "Aufnahme",
  "Reload list": "Liste neu laden",
  "No images in the data folder yet.": "Noch keine Bilder im Datenordner.",
  "Fields ({n})": "Bildfelder ({n})",
  "{n} level(s)": "{n} Auflösungsstufe(n)",
  "{n} Z planes": "{n} Z-Ebenen",
  "{n} time points": "{n} Zeitpunkte",
  "Deconvolve: preview on a crop, then the whole stack":
    "Entfalten: erst ein Ausschnitt als Vorschau, dann der ganze Stapel",
  Deconvolve: "Entfalten",
  "Show the whole image": "Ganzes Bild zeigen",
  "This file has no small overview inside, so only the middle is shown. Zoom in with the mouse wheel to see one place in full; drag to move.":
    "Diese Datei enthält keine kleine Übersicht, darum ist nur die Mitte zu sehen. Mit dem Mausrad hineinzoomen, um eine Stelle ganz zu sehen; mit der Maus ziehen zum Verschieben.",
  "Pick an image on the left, or use \"Open\" on an image in the File Manager.":
    "Links ein Bild wählen oder unter „Dateien“ ein Bild öffnen.",
  "Colour of {name}": "Farbe von {name}",
  level: "Stufe",
  zoom: "Zoom",
  field: "Bildfeld",

  // Lens protection: src/components/objective/, FRAMESettings/FrameHomingTab.js
  // the page: ObjectiveController, LensProtectionPanel, LensCard, ZScale
  Objectives: "Objektive",
  "The Z limit stops every move of the stage before a lens reaches the sample: by hand, while focusing, when the lens changes and in scans. The gamepad reaches the motors directly and is not stopped.":
    "Die Z-Grenze hält jede Tischbewegung an, bevor ein Objektiv die Probe erreicht: von Hand, beim Fokussieren, beim Objektivwechsel und in Scans. Das Gamepad spricht direkt mit den Motoren und wird nicht angehalten.",
  "Z limit": "Z-Grenze",
  "Nothing stops a lens before it touches the sample. Only the travel ranges count.":
    "Nichts hält ein Objektiv an, bevor es die Probe berührt. Nur die Verfahrbereiche zählen.",
  "Z was not homed since its motor board started, so nobody knows how close the lenses are. Until then Z only moves away from the sample and the turret does not turn.":
    "Z wurde seit dem Start seiner Motorplatine nicht referenziert, niemand weiß also, wie nah die Objektive sind. Bis dahin fährt Z nur von der Probe weg, und der Objektivwechsler dreht nicht.",
  "Home Z?": "Z referenzieren?",
  "Z drives to its home switch and counts from there again. Look that nothing is in its way.":
    "Z fährt zu seinem Referenzschalter und zählt von dort neu. Achte darauf, dass nichts im Weg ist.",
  "Z drives to its home switch": "Z fährt zu seinem Referenzschalter",
  "Set which way Z moves the lens towards the sample (under “More”).":
    "Angeben, in welche Richtung Z das Objektiv zur Probe bewegt (unter „Mehr“).",
  "Z stops at {z} µm. There the {name} is {past} past its focus, half its working distance.":
    "Z hält bei {z} µm. Dort ist {name} {past} über seinen Fokus hinaus, den halben Arbeitsabstand.",
  "Z stops at {z} µm. There the {name} is {past} past its focus.":
    "Z hält bei {z} µm. Dort ist {name} {past} über seinen Fokus hinaus.",
  "Z stops at {z} µm. There the {name} is {past} past its focus. Its working distance is not set, so that is all it gets.":
    "Z hält bei {z} µm. Dort ist {name} {past} über seinen Fokus hinaus. Mehr gibt es nicht, solange sein Arbeitsabstand nicht gesetzt ist.",
  "It would touch the sample first, so it sets the limit for both lenses.":
    "Es würde die Probe zuerst berühren und setzt daher die Grenze für beide Objektive.",
  "Z stops at {z} µm here, because of the {name} beside the beam: there the sample lies closer to it. The limit follows the stage.":
    "Z hält hier bei {z} µm, wegen {name} neben dem Strahlengang: dort liegt die Probe näher an diesem Objektiv. Die Grenze folgt dem Tisch.",
  "Z stops at {z} µm here: the sample holder hangs {depth} below the sample, and the {name} stays clear of it.":
    "Z hält hier bei {z} µm: der Probenhalter reicht {depth} unter die Probe, und {name} bleibt davon weg.",
  "Z stops at {z} µm here: the sample holder hangs below the sample, and the {name} stays clear of it.":
    "Z hält hier bei {z} µm: der Probenhalter reicht unter die Probe, und {name} bleibt davon weg.",
  "Z is at {now} and stops at {limit}": "Z steht bei {now} und hält bei {limit}",
  "now {z}": "jetzt {z}",
  "the turret may turn": "der Wechsler darf drehen",
  retracted: "zurückgezogen",
  "Z stops here": "Z hält hier",
  "Sets the Z limit": "Setzt die Z-Grenze",
  "Choose from the lens list…": "Aus der Objektivliste wählen…",
  "Read the stickers": "Aufkleber lesen",
  "Reading…": "Lese…",
  "The camera sees this lens. Click it to take its values.":
    "Die Kamera sieht dieses Objektiv. Zum Übernehmen der Werte anklicken.",
  "The sticker stands for {name}, but slot {n} is set up for a {magnification}×/{NA}. Read what is engraved on the lens. If that is not {name}, it has the wrong sticker: do not take these values, the Z limit would be wrong.":
    "Der Aufkleber steht für {name}, aber Platz {n} ist für ein {magnification}×/{NA} eingerichtet. Lies die Gravur auf dem Objektiv. Ist es kein {name}, trägt es den falschen Aufkleber: Übernimm diese Werte nicht, die Z-Grenze wäre falsch.",
  "Sticker {n} is not in the lens list.": "Aufkleber {n} steht nicht in der Objektivliste.",
  "The camera reads no sticker of this lens. Take the slides out, switch the light off and try again.":
    "Die Kamera liest keinen Aufkleber dieses Objektivs. Nimm die Objektträger heraus, schalte das Licht aus und versuche es noch einmal.",
  "In the beam at A": "Im Strahlengang bei A",
  "Picture shifted against slot 1": "Bild versetzt gegen Platz 1",
  "The stage goes this far when the lens changes, so that the same spot stays in the picture. The FRAME calibration measures it.":
    "So weit fährt der Tisch beim Objektivwechsel, damit dieselbe Stelle im Bild bleibt. Die FRAME-Kalibrierung misst es.",
  "measured on {day}": "gemessen am {day}",
  "Measure again": "Neu messen",
  Measure: "Messen",
  "not used yet": "noch nicht benutzt",
  "{ms} ms, gain {gain}": "{ms} ms, Verstärkung {gain}",
  "as last used with this lens": "wie zuletzt mit diesem Objektiv",
  "{mm} mm free height for the turret": "{mm} mm freie Höhe für den Wechsler",
  "home the turret": "Wechsler referenzieren",
  "switch speed": "Wechselgeschwindigkeit",
  "Switch speed": "Wechselgeschwindigkeit",
  // the toast of a refused move
  "Objective page": "Seite „Objektive“",
  "Travel range": "Verfahrbereich",
  "Lens protection": "Objektivschutz",
  "Protect the lenses": "Objektive schützen",
  "The protection is switched on but cannot work:": "Der Schutz ist eingeschaltet, kann aber nicht arbeiten:",
  "The stage of this microscope cannot be protected: its driver does not check moves.":
    "Der Tisch dieses Mikroskops kann nicht geschützt werden: sein Treiber prüft Bewegungen nicht.",
  "Set the window of the sample holder, or switch “Keep clear of the holder” off.":
    "Das Fenster des Probenhalters angeben oder „Halter freihalten“ ausschalten.",
  "Nothing keeps {names} away from the sample while no focus is stored. Focus with it and press “Use current”.":
    "Nichts hält {names} von der Probe fern, solange kein Fokus gespeichert ist. Damit fokussieren und „Aktuellen Wert“ drücken.",
  "Lens protection is on": "Objektivschutz ist eingeschaltet",
  "Lens protection is off": "Objektivschutz ist ausgeschaltet",
  "Switch the lens protection off?": "Objektivschutz ausschalten?",
  "Switch off": "Ausschalten",
  "Nothing will then stop an objective before it touches the sample, neither here nor in a scan.":
    "Dann hält nichts mehr ein Objektiv an, bevor es die Probe berührt, weder hier noch in einem Scan.",
  "Slot {n} now holds {name}. Its pixel size and focus still belong to the lens before: calibrate them.":
    "Platz {n} enthält jetzt {name}. Pixelgröße und Fokus gehören noch zum vorigen Objektiv: bitte kalibrieren.",
  "Retract lens": "Objektiv zurückziehen",
  "Retract the lens?": "Objektiv zurückziehen?",
  "Z moves away from the sample to {z} µm. There the turret may turn and the stage may go anywhere.":
    "Z fährt von der Probe weg auf {z} µm. Dort darf der Objektivwechsler fahren und der Tisch überallhin.",
  // how far it may still go
  "{distance} left towards the sample": "Noch {distance} bis zur Grenze vor der Probe",
  "Too close by {distance}: Z only moves away from the sample":
    "Um {distance} zu nah: Z fährt nur noch von der Probe weg",
  "the sample holder is in the way here": "hier ist der Probenhalter im Weg",
  "the lens in the beam is not known, so both count":
    "das Objektiv im Strahlengang ist nicht bekannt, daher zählen beide",
  "because of {name} beside the beam": "wegen {name} neben dem Strahlengang",
  // one lens
  "Working distance": "Arbeitsabstand",
  "Width of the front": "Breite der Front",
  "“WD” on the lens": "„WD“ auf dem Objektiv",
  "“WD” on the lens; {name} has {wd}": "„WD“ auf dem Objektiv; {name} hat {wd}",
  "In focus at Z": "Im Fokus bei Z",
  "not set": "nicht gesetzt",
  "May go {past} past its focus. {rest} stay free to the glass.":
    "Darf {past} über seinen Fokus hinaus. Bis zum Glas bleiben {rest} frei.",
  "May go {past} past its focus, half the working distance once that is set.":
    "Darf {past} über seinen Fokus hinaus, den halben Arbeitsabstand, sobald er gesetzt ist.",
  "Depth of field: {dof}.": "Schärfentiefe: {dof}.",
  "{lens}, working distance {wd}": "{lens}, Arbeitsabstand {wd}",
  glass: "Glas",
  "stops here": "hält hier",
  "in focus": "im Fokus",
  "now {distance} away": "jetzt {distance} entfernt",
  "now: touching": "jetzt: berührt",
  "Which lens is in slot {n}?": "Welches Objektiv sitzt auf Platz {n}?",
  "Set now": "Jetzt eingestellt",
  "The list of lenses could not be loaded.": "Die Liste der Objektive konnte nicht geladen werden.",
  "WD {wd} mm · front ⌀ {nose} mm": "WD {wd} mm · Front ⌀ {nose} mm",
  "These are typical catalogue values. Compare the working distance with the one engraved on your lens (“WD”) or in its data sheet before you rely on it.":
    "Das sind typische Katalogwerte. Vergleiche den Arbeitsabstand mit der Gravur auf dem Objektiv („WD“) oder dem Datenblatt, bevor du dich darauf verlässt.",
  // the sample
  "The sample": "Die Probe",
  "as stored": "wie gespeichert",
  "height measured": "Höhe gemessen",
  "height and tilt measured": "Höhe und Neigung gemessen",
  "Sample surface stored": "Probenoberfläche gespeichert",
  "The limits count from the stored focus. A thicker slide or another holder moves the sample: focus on it once, best with the lower magnification, and the limits move along. Measure three places far apart and they follow a tilted slide too.":
    "Die Grenzen zählen ab dem gespeicherten Fokus. Ein dickerer Objektträger oder ein anderer Halter verschiebt die Probe: einmal darauf fokussieren, am besten mit der kleineren Vergrößerung, dann wandern die Grenzen mit. Mit drei weit auseinanderliegenden Stellen folgen sie auch einem schrägen Objektträger.",
  "Which side is the sample on?": "Auf welcher Seite liegt die Probe?",
  "Faces the lens": "Zum Objektiv hin",
  "or behind a cover slip": "oder hinter einem Deckglas",
  "Seen through a slide": "Durch den Objektträger gesehen",
  "1 mm of glass in between": "1 mm Glas dazwischen",
  "Not sure": "Nicht sicher",
  "the lens stops earlier": "das Objektiv hält früher",
  "The sample is in focus here": "Die Probe ist hier im Fokus",
  "Another sample is in": "Eine andere Probe ist drin",
  "Which lens is in the beam is not known: switch to one first.":
    "Welches Objektiv im Strahlengang ist, ist nicht bekannt: erst eines einwechseln.",
  "Not measured: the sample counts as lying where the foci were stored.":
    "Nicht gemessen: die Probe zählt dort, wo die Fokuswerte gespeichert wurden.",
  "Here this sample lies where the stored focus is.": "Hier liegt diese Probe dort, wo der gespeicherte Fokus ist.",
  "Here this sample lies {distance} further from the lens than the stored focus.":
    "Hier liegt diese Probe {distance} weiter vom Objektiv weg als der gespeicherte Fokus.",
  "Here this sample lies {distance} closer to the lens than the stored focus.":
    "Hier liegt diese Probe {distance} näher am Objektiv als der gespeicherte Fokus.",
  "Places found by autofocus, which count too: {n}": "Vom Autofokus gefundene Stellen, die mitzählen: {n}",
  "Tilt: {x} µm/mm in X, {y} µm/mm in Y.": "Neigung: {x} µm/mm in X, {y} µm/mm in Y.",
  "The places are too close together to say how the slide is tilted. Measure further apart.":
    "Die Stellen liegen zu nah beieinander, um die Neigung des Objektträgers zu bestimmen. Weiter auseinander messen.",
  "The places do not fit a slide: one of them is probably out of focus. Until then the nearest one counts everywhere.":
    "Die Stellen passen nicht zu einem Objektträger: eine ist wohl nicht im Fokus. Bis dahin zählt überall die nächste.",
  // the holder
  "The sample holder": "Der Probenhalter",
  "not considered": "nicht berücksichtigt",
  "3D model": "3D-Modell",
  "window {x} × {y} mm": "Fenster {x} × {y} mm",
  "window not set": "Fenster nicht gesetzt",
  "Holder model stored": "Modell des Halters gespeichert",
  "Keep clear of the holder": "Halter freihalten",
  "The holder usually hangs lower than the sample. Outside its window the lens then stays below the rim, and moves from one side to the other are refused while the lens is up.":
    "Der Halter reicht meist tiefer als die Probe. Außerhalb seines Fensters bleibt das Objektiv dann unter dem Rand, und Fahrten von einer Seite zur anderen werden abgelehnt, solange das Objektiv oben ist.",
  "Sample holder from above": "Probenhalter von oben",
  "X {x} · Y {y} mm: Z up to {z} µm": "X {x} · Y {y} mm: Z bis {z} µm",
  "Dark: the lens may go up to its limit. Pale: it stays below the holder. Dot: where the stage is.":
    "Dunkel: das Objektiv darf bis zu seiner Grenze. Hell: es bleibt unter dem Halter. Punkt: wo der Tisch steht.",
  "Drive the light spot to an edge of the window, then press that edge. The one next to the spot is filled.":
    "Den Lichtfleck an eine Kante des Fensters fahren, dann diese Kante drücken. Die Kante beim Fleck ist ausgefüllt.",
  "X start": "X Anfang",
  "X end": "X Ende",
  "Y start": "Y Anfang",
  "Y end": "Y Ende",
  "Middle is here": "Hier ist die Mitte",
  "Window X": "Fenster X",
  "Window Y": "Fenster Y",
  "Rim below sample": "Rand unter der Probe",
  "The window size is used by “Middle is here”. Rim: how far the lowest part of the holder reaches below the sample.":
    "Die Fenstergröße gilt für „Hier ist die Mitte“. Rand: wie weit der tiefste Teil des Halters unter die Probe reicht.",
  "The underside comes from a 3D model instead of the window.":
    "Die Unterseite kommt aus einem 3D-Modell statt aus dem Fenster.",
  "Or use a 3D model of the holder": "Oder ein 3D-Modell des Halters verwenden",
  "STL in mm, lens side down. Set the rim above and drive the light spot to the middle of the holder first: that is where the model is placed.":
    "STL in mm, Objektivseite nach unten. Erst oben den Rand setzen und den Lichtfleck in die Mitte des Halters fahren: dorthin wird das Modell gelegt.",
  Remove: "Entfernen",
  "Mirror X": "X spiegeln",
  "Mirror Y": "Y spiegeln",
  "Upside down": "Auf dem Kopf",
  "Choose STL file…": "STL-Datei auswählen…",
  // more settings
  "Direction of Z": "Richtung von Z",
  "direction of Z not set": "Richtung von Z nicht gesetzt",
  "larger Z is closer": "größeres Z ist näher",
  "smaller Z is closer": "kleineres Z ist näher",
  "Larger Z is closer": "Größeres Z ist näher",
  "Smaller Z is closer": "Kleineres Z ist näher",
  "Which way does Z bring the lens closer to the sample? If you are not sure: retract, move Z by 100 µm and look at the lens.":
    "In welche Richtung bringt Z das Objektiv näher an die Probe? Wenn du nicht sicher bist: zurückziehen, Z um 100 µm bewegen und auf das Objektiv schauen.",
  "Free height for the turret": "Freie Höhe für den Wechsler",
  "The lens goes this far below the sample before the turret turns":
    "So weit geht das Objektiv unter die Probe, bevor der Wechsler fährt",
  "− moves towards the sample": "− bewegt zur Probe",
  // before a FRAME calibration
  "The working distance of {names} is not set. The focus search cannot stop before the lens reaches the glass: set it first.":
    "Der Arbeitsabstand von {names} ist nicht gesetzt. Die Fokussuche kann nicht anhalten, bevor das Objektiv das Glas erreicht: erst setzen.",
  "Lens protection is on: the focus search keeps every lens away from the glass, and the limits follow the foci it measures.":
    "Der Objektivschutz ist ein: die Fokussuche hält jedes Objektiv vom Glas fern, und die Grenzen folgen den gemessenen Fokuswerten.",
  "The focus search stops before the glass, from the working distances of the lenses. Lens protection for everything else is off.":
    "Die Fokussuche hält vor dem Glas an, aus den Arbeitsabständen der Objektive. Für alles andere ist der Objektivschutz aus.",
  // transport position
  "Is the sample out?": "Ist die Probe draußen?",
  "The sample is out": "Die Probe ist draußen",
  "At the transport position a lens would touch a sample in the holder. Take it out before you go on.":
    "In der Transportposition würde ein Objektiv eine Probe im Halter berühren. Erst herausnehmen, dann weiter.",

  // --- live view: controls on the image, stream settings, focus slider ---
  "Set black and white once from the image": "Schwarz und Weiß einmal nach dem Bild setzen",
  Follow: "Mitführen",
  "Keep black and white at the image's own range while it changes":
    "Schwarz und Weiß dem Bild nachführen, während es sich ändert",
  "Histogram with the black and white levels in it": "Histogramm mit Schwarz- und Weißwert darin",
  "Raw / JPEG": "Roh / JPEG",
  "Raw: every bit of the camera, more bandwidth. JPEG: small and 8 bits":
    "Roh: jedes Bit der Kamera, mehr Bandbreite. JPEG: klein und 8 Bit",
  "Detail window": "Detailfenster",
  "A part of the field at full resolution, with a map of the whole field":
    "Ein Teil des Bildfelds in voller Auflösung, mit einer Karte des ganzen Felds",
  "Stream settings": "Stream-Einstellungen",
  "Format, pixels sent (subsampling), frame rate and quality of the live stream":
    "Format, gesendete Pixel (Unterabtastung), Bildrate und Qualität des Livebilds",
  "Camera region": "Kamerabereich",
  "Says when the camera reads out only a part of its sensor, and resets it":
    "Zeigt an, wenn die Kamera nur einen Teil ihres Sensors ausliest, und setzt das zurück",
  "Exposure and gain": "Belichtung und Verstärkung",
  "Exposure, gain and binning of the camera": "Belichtung, Verstärkung und Binning der Kamera",
  "Lasers and lamps": "Laser und Lampen",
  "Focus slider": "Fokusregler",
  "Focus as a slider with absolute positions": "Fokus als Regler mit absoluten Positionen",
  "Sharpness map": "Schärfekarte",
  "Where the field is sharp, to align holder and objective":
    "Wo das Bildfeld scharf ist, zum Ausrichten von Halter und Objektiv",
  Raw: "Roh",
  "Click to change; the camera goes on.": "Klicken zum Wechseln; die Kamera läuft weiter.",
  "The camera reads out only this part of its sensor. × reads all of it again.":
    "Die Kamera liest nur diesen Teil ihres Sensors aus. × liest wieder alles aus.",
  "Camera: {size} px": "Kamera: {size} px",
  "Choose what is shown here": "Auswählen, was hier gezeigt wird",
  "Choose the controls": "Bedienelemente auswählen",
  "{size} × {size} px, full resolution": "{size} × {size} px, volle Auflösung",
  "{size} × {size} px": "{size} × {size} px",
  "Whole field": "Ganzes Bildfeld",
  "Focus up by {um} µm": "Fokus um {um} µm nach oben",
  "Focus down by {um} µm": "Fokus um {um} µm nach unten",
  "Focus up": "Fokus nach oben",
  "Focus down": "Fokus nach unten",
  "Focus (µm)": "Fokus (µm)",
  "Focus position": "Fokusposition",
  "How far the slider reaches from its middle": "Wie weit der Regler von seiner Mitte aus reicht",
  "Range of the focus slider": "Bereich des Fokusreglers",
  "Put the current focus in the middle": "Den aktuellen Fokus in die Mitte setzen",
  "Centre the focus slider": "Fokusregler zentrieren",
  "Off: {reasons}": "Aus: {reasons}",
  "Histogram of the live image": "Histogramm des Livebilds",
  "camera counts, of {top}": "Kamerawerte, von {top}",
  "No histogram: the live view is stopped, or its format (MJPEG, WebRTC) has none.":
    "Kein Histogramm: Das Livebild ist angehalten, oder sein Format (MJPEG, WebRTC) hat keines.",
  Black: "Schwarz",
  White: "Weiß",
  "The whole range of the camera: brightness is comparable, dim images look black":
    "Der ganze Bereich der Kamera: Helligkeiten sind vergleichbar, dunkle Bilder erscheinen schwarz",
  Full: "Voll",
  "Keep black and white at the darkest and brightest pixels while the image changes":
    "Schwarz und Weiß auf den dunkelsten und hellsten Pixeln halten, während sich das Bild ändert",
  Log: "Log",
  "The stream settings could not be read: {error}": "Die Stream-Einstellungen konnten nicht gelesen werden: {error}",
  "Could not change to {format}: {error}": "Wechsel zu {format} fehlgeschlagen: {error}",
  JPEG: "JPEG",
  MJPEG: "MJPEG",
  "8 bits, small. The server sets the brightness from all bits of the camera.":
    "8 Bit, klein. Der Server setzt die Helligkeit aus allen Bits der Kamera.",
  "Every bit of the camera, for dim samples. Needs several times the bandwidth.":
    "Jedes Bit der Kamera, für schwach leuchtende Proben. Braucht ein Mehrfaches der Bandbreite.",
  "JPEG over plain HTTP, for networks that block WebSockets. No histogram.":
    "JPEG über einfaches HTTP, für Netzwerke, die WebSockets blockieren. Kein Histogramm.",
  Automatic: "Automatisch",
  "Every pixel": "Jedes Pixel",
  "Every 2nd pixel": "Jedes 2. Pixel",
  "Every 3rd pixel": "Jedes 3. Pixel",
  "Every 4th pixel": "Jedes 4. Pixel",
  "Every 8th pixel": "Jedes 8. Pixel",
  "LZ4 (fast)": "LZ4 (schnell)",
  "Zstandard (smaller)": "Zstandard (kleiner)",
  "Size and rate": "Größe und Bildrate",
  "Pixels sent": "Gesendete Pixel",
  "At most": "Höchstens",
  "frames/s": "Bilder/s",
  "JPEG quality": "JPEG-Qualität",
  "Now {shown} at {fps} frames/s, 1 of {step} pixels each way of {width} × {height} px.":
    "Jetzt {shown} mit {fps} Bildern/s, 1 von {step} Pixeln je Richtung aus {width} × {height} px.",
  "The live view is stopped.": "Das Livebild ist angehalten.",
  "Automatic sends about 800 px, and every pixel of a detail window. Fewer pixels help a slow Wi-Fi more than a lower JPEG quality.":
    "Automatisch sendet etwa 800 px, und jedes Pixel eines Detailfensters. Weniger Pixel helfen einem langsamen WLAN mehr als eine geringere JPEG-Qualität.",
  "Not moved: the pixel size of this objective is not known yet.":
    "Nicht bewegt: Die Pixelgröße dieses Objektivs ist noch nicht bekannt.",
  "Detail window in the whole field": "Detailfenster im ganzen Bildfeld",
  "Show the whole field": "Ganzes Bildfeld zeigen",
  "One motor step, {label} µm": "Ein Motorschritt, {label} µm",
  "Plates, slides and dishes": "Platten, Objektträger und Schalen",
  "All parameters of the camera (black level, trigger, cooling, …) and the format, size and rate of the live stream":
    "Alle Kameraparameter (Schwarzwert, Trigger, Kühlung, …) sowie Format, Größe und Bildrate des Livestreams",
};

export default de;
