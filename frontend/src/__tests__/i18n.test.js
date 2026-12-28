// Guards the two ways the string-as-key i18n model can quietly break:
// a placeholder that stops being substituted, and a translated screen that
// drifts back to English because new strings were never added to the catalog.
import fs from "fs";
import path from "path";

import de from "../i18n/de";
import { translate } from "../i18n";
import { GUIDES, LAYOUTS } from "../components/holo/holoGuides";
import { ROIS, calibrationTargets } from "../components/slidescanner/slideScanner";
import { MISSING_LABELS } from "../components/objective/lensProtection";
import { QUICK_ITEMS } from "../components/LiveViewQuickBar";
import { COMPRESSIONS, FORMATS, SIZES } from "../components/StreamSettings";
import { SIDE_LABELS } from "../components/objective/SampleSurfacePanel";
import APP_REGISTRY from "../constants/appRegistry";
import { ONBOARDING_TOUR_STEPS } from "../constants/onboardingTour";
import { Status } from "../state/slices/ExperimentStatusSlice";

describe("translate", () => {
  it("returns the German string for a known key", () => {
    expect(translate("de", "Documentation")).toBe("Dokumentation");
  });

  it("falls back to the English source for an untranslated string", () => {
    expect(translate("de", "Not in any catalog")).toBe("Not in any catalog");
    expect(translate("en", "Documentation")).toBe("Documentation");
  });

  it("substitutes every occurrence of a placeholder", () => {
    expect(translate("en", "{a} and {a} and {b}", { a: 1, b: 2 })).toBe(
      "1 and 1 and 2",
    );
  });

  it("leaves unknown placeholders alone rather than blanking them", () => {
    expect(translate("en", "{a}/{b}", { a: "x" })).toBe("x/{b}");
  });
});

describe("German catalog coverage", () => {
  const inFolder = (folder) =>
    fs.readdirSync(path.join(__dirname, folder)).filter((f) => !f.includes(".test.")).map((f) => `${folder}/${f}`);
  // The screens we promised in both languages.
  const files = [
    "../components/HoloController.js",
    "../components/OffAxisHoloController.js",
    ...inFolder("../components/holo"),
    ...inFolder("../components/slidescanner"),
    // navigation, App Manager, storage, first start
    ...inFolder("../components/navigation"),
    ...[
      "AppManager/AppManager.jsx", "StorageButton.js", "OnboardingTour.jsx", "HomingPrompt.jsx", "HowItWorks.jsx",
      "InfoHint.jsx", "EmergencyStopBar.jsx", "CameraHealthBanner.jsx", "RunNotifier.jsx", "VizarrViewer.jsx",
      // Live View and its panels
      "LiveView.js", "AxisControl.jsx", "JoystickControl.jsx", "VirtualJoystickControl.js", "AutofocusController.js",
      "FindSampleButton.jsx", "StreamControls.js", "StreamSettings.jsx", "StreamPresets.js", "DisplayRangeControl.js",
      "DetectorParameters.js", "DetectorStreamToggle.jsx", "DetectorTriggerController.js", "WhiteBalanceButton.js",
      "CameraSettingsDialog.jsx", "RecordingStatusLine.jsx", "IlluminationController.js", "CanPowerControl.jsx",
      "ObjectiveSwitcher.js",
      "ExtendedLEDMatrixController.jsx", "TravelLimitsNote.jsx", "LiveViewQuickBar.jsx", "FocusSlider.jsx", "AlignmentOverlay.js",
      "StrobeSettingsButton.jsx", "touch/TouchStagePanel.jsx",
      // settings and calibration of the FRAME, objectives
      "FRAMESettingsController.js", "FrameCalibrationApp.jsx", "LaserSettingsController.jsx", "ObjectiveController.js",
      "ObjectiveTurretView.jsx", "ObjectiveCalibrationWizard.js",
    ].map((f) => `../components/${f}`),
    ...inFolder("../components/FRAMESettings"),
    ...inFolder("../components/objective"),
    ...inFolder("../components/wizard-steps"),
    "../axon/LiveViewControlWrapper.js",
    "../axon/PositionControllerComponent.js",
    // the acquisition app: map, overview, experiment steps
    ...inFolder("../axon/experiment-designer"),
    ...[
      "AxonTabComponent.js", "WellSelectorComponent.js", "WellSelectorCanvas.js", "PlatePlacementBar.js",
      "TrayOverviewButton.js", "useTrayOverview.js", "OverviewScanTab.js", "OverviewCalibrationPanel.js",
      "PointListEditorComponent.js", "Frame3DViewerPanel.jsx", "PictureInPicture.js", "DetectorToggle.jsx",
      "autofocusDefaults.js", "wellplate2/WellPlateWorkspace.jsx",
    ].map((f) => `../axon/${f}`),
    "../components/FocusLockMiniController.js",
    "../components/LiveViewerGL.js",
  ];
  const unescape = (s) => JSON.parse(`"${s.replace(/\\'/g, "'").replace(/(^|[^\\])"/g, '$1\\"')}"`);
  const literalsOf = (file) =>
    [...fs.readFileSync(path.join(__dirname, file), "utf8")
      .matchAll(/\bt\(\s*(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)')/g)]
      .map((m) => unescape(m[1] !== undefined ? m[1] : m[2]));

  it("covers every literal the translated screens pass to t()", () => {
    expect(literalsOf(files[0]).length).toBeGreaterThan(50); // the regex still finds them
    const missing = files.flatMap((f) => literalsOf(f).filter((s) => !(s in de)).map((s) => `${f}: ${s}`));
    expect(missing).toEqual([]);
  });

  it("covers the slide scanner's labels that are not literals", () => {
    const slot = { slot: 1, x: 0, y: 0, width: 10, height: 10 };
    const labels = [...ROIS, ...calibrationTargets([slot])].map((o) => o.label);
    expect(labels.filter((s) => !(s in de))).toEqual([]);
  });

  it("covers the lens protection's labels that are not literals", () => {
    expect([...MISSING_LABELS, ...SIDE_LABELS].filter((s) => !(s in de))).toEqual([]);
  });

  it("covers the live view's labels that are not literals", () => {
    const labels = [...Object.values(QUICK_ITEMS), ...[...FORMATS, ...SIZES, ...COMPRESSIONS].map(([, ...text]) => text)].flat();
    expect(labels.filter((s) => !(s in de))).toEqual([]);
  });

  it("covers the labels the acquisition app keeps in lists", () => {
    const listed = (file) =>
      [...fs.readFileSync(path.join(__dirname, file), "utf8").matchAll(/^\s*(?:label|title|hint):\s*"((?:[^"\\]|\\.)*)",$/gm)]
        .map((m) => unescape(m[1]));
    const labels = ["WellSelectorComponent.js", "wellplate2/WellPlateWorkspace.jsx", "experiment-designer/DimensionBar.js"]
      .flatMap((f) => listed(`../axon/${f}`));
    expect(labels.length).toBeGreaterThan(15);
    // and the state beside Start
    expect([...labels, ...Object.values(Status)].filter((s) => s && !(s in de))).toEqual([]);
  });

  it("covers the settings and the steps of the FRAME calibration", () => {
    const listed = (file, re) => [...fs.readFileSync(path.join(__dirname, file), "utf8").matchAll(re)].map((m) => unescape(m[1]));
    const settings = listed("../components/FrameCalibrationApp.jsx", /^ {2}\["\w+", "((?:[^"\\]|\\.)*)"\],$/gm);
    const steps = listed("../../../imswitch/imcontrol/controller/controllers/FrameCalibrationController.py", /^ {4}\("\w+", "([^"]+)", (?:True|False)\),$/gm);
    expect(settings.length).toBeGreaterThan(20);
    expect(steps.length).toBeGreaterThan(10);
    expect([...settings, ...steps].filter((s) => !(s in de))).toEqual([]);
  });

  it("covers the app names and the welcome guide", () => {
    const strings = [
      ...Object.values(APP_REGISTRY).flatMap((app) => [app.name, app.description]),
      ...ONBOARDING_TOUR_STEPS.flatMap((step) => [step.group, step.title, step.intro]),
    ];
    expect(strings.filter((s) => !(s in de))).toEqual([]);
  });

  it("covers the build guides", () => {
    const strings = [
      ...Object.values(LAYOUTS).flatMap((l) => l.cells.map((c) => c[2])),
      ...Object.values(GUIDES).flatMap((g) => [g.title, g.intro, ...g.parts, ...g.steps.map((x) => x[1]), ...g.tips]),
    ];
    expect(strings.filter((s) => !(s in de))).toEqual([]);
  });

  it("keeps the placeholders of every translated string", () => {
    const placeholders = (s) => (s.match(/\{[a-zA-Z]+\}/g) || []).sort();
    const broken = Object.entries(de).filter(
      ([en, german]) =>
        placeholders(en).join() !== placeholders(german).join(),
    );
    expect(broken).toEqual([]);
  });
});
