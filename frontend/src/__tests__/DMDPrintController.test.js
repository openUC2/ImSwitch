/**
 * DMD 3D Print app: against a mocked backend the first STL is sliced, "Fit to field"
 * takes the suggested scale, the part is turned and moved, the layer lands on the camera
 * image through the display -> camera affine (or is hidden there), a large part is printed in
 * tiles, the print area and the return of Z reach the backend, the parameters outlive the
 * app, a text and the test squares are drawn and sliced like an STL, Z can be tried out, a vat
 * has its own settings and never takes the part back to the film, Print asks first, the UV light goes off when the app opens, a size
 * can be changed on its own, a raft and a measured calibration reach the plan, and the registry gates the app on the DMDPrintController.
 * The three.js scene and the drawn parts are mocked (Jest cannot load three/examples). Its parts: DMDPrintProcess.test.js.
 */
import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import * as THREE from 'three';
import { APP_REGISTRY, isAppAvailableForControllers } from '../constants/appRegistry';
import { layFlat, toAngles, toQuaternion, turn } from '../components/dmdprint/orientation';

jest.mock('../axon/LiveViewControlWrapper', () => {
  const ReactInMock = require('react');
  return (props) => {
    ReactInMock.useEffect(() => { props.onImageLoad(640, 480); }, []);
    // a click on it lands three quarters to the right, a quarter down
    return <div data-testid="live-view" onClick={() => props.onClick?.(480, 120, 640, 480)}>{props.overlayContent}</div>;
  };
});
jest.mock('../components/dmdprint/PrintScene', () => (props) => (
  <div data-testid="scene">{`${props.view} k=${props.place.unitUm * props.place.scale} layerZ=${props.layerZ}`}</div>
));
jest.mock('../components/dmdprint/drawnParts', () => ({
  TEST_LAYERS: [1, 2, 4], textStl: async (...args) => `text ${args}`, testStl: async (...args) => `squares ${args}`,
  postsSize: () => ({ x: 20, y: 10, z: 200 }), postsStl: async (...args) => `posts ${args}`,
}));
const mockHomingStatus = jest.fn();
jest.mock('../backendapi/apiPositionerControllerGetHomingStatus', () => () => mockHomingStatus());
const mockMove = jest.fn();
jest.mock('../backendapi/apiPositionerControllerMovePositionerXYZ', () => (...args) => mockMove(...args));
jest.mock('../backendapi/apiSettingsControllerGetDetectorNames', () => () => Promise.resolve([]));
jest.mock('../backendapi/apiPositionerControllerGetPositions', () => () =>
  Promise.resolve({ Stage: { X: 0, Y: 0, Z: 12.345 } }));

const field = {
  dmd_px: [64, 32], calibrated: true, calibrationMismatch: '', um_per_px: 0.5, camera_um_per_px: 1,
  display_to_camera: [[2, 0, 10], [0, 2, 20]], camera_px: [640, 480], error: '',
  dmd_um: [[-16, 8], [16, 8], [16, -8], [-16, -8]],
  camera_um: [[-320, 240], [320, 240], [320, -240], [-320, -240]],
};
const plan = {
  source: 'model', name: 'cube', layers: 3, layer_um: 1, height_um: 3, size_um: [10, 10, 3],
  size_px: [20, 20], um_per_px: 0.5, camera_um_per_px: 1, fit_scale: 1.44, fits: true,
  positioner: 'Stage', axis: 'Z', z_now: 105, z_start: 100, z_end: 98, exposure_s: 3,
  estimated_s: 5, warnings: [],
};
const slmStatus = {
  name: 'SLM', backend: 'virtual', width: 64, height: 32, calibrated: true,
  calibration: { time: '2026-12-10 12:00', residual_px: 0.2 }, affine: {},
};
// CRA runs Jest with resetMocks: implementations must be (re)set in beforeEach.
const mockPrint = {
  apiPrintUploadModel: jest.fn(), apiPrintListModels: jest.fn(), apiPrintDeleteModel: jest.fn(),
  printModelFileUrl: jest.fn(), apiPrintGetField: jest.fn(), apiPrintPlan: jest.fn(),
  printLayerUrl: jest.fn(), apiPrintStart: jest.fn(), apiPrintPause: jest.fn(),
  apiPrintResume: jest.fn(), apiPrintStop: jest.fn(), apiPrintGetStatus: jest.fn(),
  apiPrintShowLayer: jest.fn(), apiPrintLiftPart: jest.fn(), apiPrintDarken: jest.fn(),
  apiPrintGetSteps: jest.fn(), apiPrintGetCalibration: jest.fn(), apiPrintSetCalibration: jest.fn(),
};
const uncalibrated = { x: 1, y: 1, z: 1, depthUm: null, startMs: null, pwm: null, note: '' };
const mockSlm = { apiSLMListSequences: jest.fn(), apiSLMGetStatus: jest.fn(), apiSLMMeasureArea: jest.fn() };
beforeEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
  mockPrint.apiPrintListModels.mockResolvedValue([{ name: 'cube' }, { name: 'lens' }]);
  mockPrint.printModelFileUrl.mockReturnValue('http://x/cube.stl');
  mockPrint.apiPrintGetField.mockResolvedValue(field);
  mockPrint.apiPrintPlan.mockResolvedValue(plan);
  mockPrint.printLayerUrl.mockImplementation((layer, size) => `http://x/layer${layer}_${size}.png`);
  mockPrint.apiPrintGetStatus.mockResolvedValue({ running: false });
  mockPrint.apiPrintStart.mockResolvedValue({ running: true, phase: 'starting', done: 0, total: 3 });
  mockPrint.apiPrintDarken.mockResolvedValue({ dark: true });
  mockPrint.apiPrintGetSteps.mockResolvedValue([]);
  mockPrint.apiPrintGetCalibration.mockResolvedValue(uncalibrated);
  mockPrint.apiPrintSetCalibration.mockImplementation(async (body) => body);
  mockHomingStatus.mockResolvedValue({ homingLocked: 'a vat may be in the way', homed: { Z: true } });
  mockSlm.apiSLMListSequences.mockResolvedValue([]);
  mockSlm.apiSLMGetStatus.mockResolvedValue(slmStatus);
});
jest.mock('../backendapi/apiDMDPrintController', () => mockPrint);
jest.mock('../backendapi/apiSLMController', () => mockSlm);

const DMDPrintController = require('../components/dmdprint/DMDPrintController.jsx').default;

const renderApp = () => render(<DMDPrintController />);

test('slices the first model, fits it to the field and shows the layer on the camera', async () => {
  renderApp();
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenCalled());
  expect(mockPrint.apiPrintPlan.mock.calls[0][0]).toMatchObject({ model: 'cube', scale: 1, unitUm: 1000, pixelSizeUm: 0, offsetXUm: 0, tiltXDeg: 0 });
  await screen.findByText(/3 layers × 1 µm/);
  // the calibration of the SLM app, as a size that can be checked
  expect(screen.getByText('DMD 32.0 × 16.0 µm')).toBeInTheDocument();
  expect(screen.getByText(/The camera sees 640 × 480 µm: 20.00 × 30.00 of the DMD/)).toBeInTheDocument();
  expect(screen.getByText(/Calibrated 2026-12-10 12:00, 0.20 px rms/)).toBeInTheDocument();
  expect(screen.getByTestId('scene')).toHaveTextContent('3d k=1000 layerZ=0.5');

  // camera image: display px -> stream px through the inverse affine, pixel centres at integers
  const onCamera = await screen.findByLabelText('DMD on the camera image');
  expect(onCamera).toHaveAttribute('transform', 'matrix(2 0 0 2 9.5 19.5)');
  expect(onCamera).toContainHTML('layer0_0');

  fireEvent.click(screen.getByText('Part'));
  fireEvent.click(screen.getByText('Fit to field'));
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ scale: 1.44 })));
  fireEvent.click(screen.getByText('Top (XY)'));
  expect(screen.getByTestId('scene')).toHaveTextContent('top k=1440');
  // a size typed in scales the part once the field is left: 10 -> 25 µm
  const size = screen.getByLabelText('Size x µm');
  fireEvent.change(size, { target: { value: '25' } });
  fireEvent.blur(size);
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ scale: 3.6 })));
});

test('the part is turned, put where the camera image is clicked, and back on the centre', async () => {
  renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  fireEvent.click(screen.getByText('Part'));
  fireEvent.click(screen.getByLabelText('90° about x'));
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ tiltXDeg: 90, rotationDeg: 0 })));
  fireEvent.click(screen.getByTestId('live-view'));  // without the Move tool a click does nothing
  fireEvent.click(screen.getByText('Move'));
  expect(screen.getByLabelText('Centre x µm')).toHaveValue(0);
  fireEvent.click(screen.getByTestId('live-view'));
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ offsetXUm: 160, offsetYUm: 120, tiltXDeg: 90 })));
  fireEvent.click(screen.getByText('Centre on DMD'));
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ offsetXUm: 0, offsetYUm: 0 })));
});

test('what was set is kept while another app is open; the zero layer only in this tab', async () => {
  const { unmount } = renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  fireEvent.click(screen.getByText('Front (XZ)'));
  fireEvent.click(screen.getByText('Zero layer'));
  fireEvent.change(screen.getByLabelText('Zero layer Z µm'), { target: { value: '50' } });
  fireEvent.click(screen.getByText('Layers and exposure'));
  fireEvent.change(screen.getByLabelText('Exposure ms'), { target: { value: '1500' } });
  unmount();
  mockPrint.apiPrintPlan.mockClear();
  renderApp();
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ model: 'cube', exposureMs: 1500, zStartUm: 50 })));
  expect(screen.getByLabelText('Exposure ms')).toHaveValue(1500);  // the step that was open
  expect(screen.getByTestId('scene')).toHaveTextContent('front');
  expect(Object.keys(window.localStorage).join()).not.toMatch(/zStart/);
});

test('the layer follows a subsampled stream (camera 1280 px wide, stream 640 px)', async () => {
  mockPrint.apiPrintGetField.mockResolvedValue({ ...field, camera_px: [1280, 960] });
  renderApp();
  const onCamera = await screen.findByLabelText('DMD on the camera image');
  await waitFor(() => expect(onCamera).toHaveAttribute('transform', 'matrix(1 0 0 1 4.75 9.75)'));
});

test('Print asks first and starts with the planned parameters', async () => {
  const confirm = jest.spyOn(window, 'confirm');
  renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  confirm.mockReturnValueOnce(false);
  fireEvent.click(screen.getByText('Print'));
  await waitFor(() => expect(confirm).toHaveBeenCalledWith(expect.stringMatching(/Z moves from 105.00 to the zero layer at 100.00, then to 98.00 µm/)));
  expect(mockPrint.apiPrintStart).not.toHaveBeenCalled();

  fireEvent.click(screen.getByText('Zero layer'));
  fireEvent.click(screen.getByText('Use current Z'));
  await waitFor(() => expect(screen.getByLabelText('Zero layer Z µm')).toHaveValue(12.35));
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ zStartUm: 12.35 })));
  // emptied again: the print starts at Z as it is now, and the field stays empty for the next one
  fireEvent.change(screen.getByLabelText('Zero layer Z µm'), { target: { value: '' } });
  mockPrint.apiPrintPlan.mockResolvedValue({ ...plan, z_now: 105, z_start: 105 });
  const started = { running: true, phase: 'starting', done: 0, total: 3, t_start: 1, request: { model: 'cube', sequence: '', zStartUm: 105 } };
  mockPrint.apiPrintStart.mockResolvedValue(started);
  mockPrint.apiPrintGetStatus.mockResolvedValue(started);
  confirm.mockReturnValueOnce(true);
  fireEvent.click(screen.getByText('Print'));
  await waitFor(() => expect(mockPrint.apiPrintStart).toHaveBeenCalledWith(expect.objectContaining({ model: 'cube', zStartUm: 105, zDirection: 1 })));
  await screen.findByText('Stop');
  expect(screen.getByLabelText('Zero layer Z µm')).toHaveValue(null);
  confirm.mockRestore();
});

test('a print that was started elsewhere is shown with its own parameters', async () => {
  const running = { running: true, phase: 'exposing', name: 'cube', layer: 6, done: 6, total: 17, z: 24, t_start: 1,
    remaining_s: 6, plan: { ...plan, layers: 17, layer_um: 4, z_end: 64 },
    request: { model: 'cube', sequence: '', unitUm: 1000, scale: 2.5, rotationDeg: 90, mirror: false, layerUm: 4,
      zStartUm: null, zDirection: 1, exposureMs: 600, pwm: null } };
  mockPrint.apiPrintGetStatus.mockResolvedValue(running);
  renderApp();
  await screen.findByText('Stop');
  expect(screen.getByText(/exposing · layer 7\/17 · Z 24.00 µm/)).toBeInTheDocument();
  await screen.findByText(/Layer 7\/17 · z 26.00 µm/);  // the slider follows the print
  expect(screen.getByText(/printing cube: 17 layers × 4 µm/)).toBeInTheDocument();
  // the form (and the 3D scene) take over the print's parameters
  fireEvent.click(screen.getByText('Part'));
  await waitFor(() => expect(screen.getByLabelText('Scale')).toHaveValue(2.5));
  expect(screen.getByLabelText('Turn z °')).toHaveValue(90);
  expect(screen.getByTestId('scene')).toHaveTextContent('k=2500');
});

test('a part larger than the DMD is printed in tiles; the layer on the camera follows the stage', async () => {
  const confirm = jest.spyOn(window, 'confirm');
  renderApp();
  await screen.findByText(/3 layers × 1 µm ·/);
  const tiled = { ...plan, tiles: [[-30, 0], [30, 0]], tiles_um: [], canvas: [-30, 0, 124, 32], area: [0, 0, 64, 32], centre_um: [0, 0] };
  mockPrint.apiPrintPlan.mockResolvedValue(tiled);
  fireEvent.click(screen.getByText('Part'));
  fireEvent.click(screen.getByLabelText('Print in tiles'));
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ tiles: true, overlapUm: 20 })));
  await screen.findByText(/3 layers × 1 µm in 2 tiles/);
  const onCamera = screen.getByLabelText('DMD on the camera image');
  expect(onCamera).toContainHTML('x="-30" y="0" width="124" height="32"');  // the whole layer
  expect(screen.getByLabelText('layer 1')).toContainHTML('x="30" y="0" width="64" height="32"');  // its second tile

  const running = { running: true, phase: 'exposing', name: 'cube', layer: 1, tile: 1, done: 4, total: 6, z: 101, t_start: 1,
    remaining_s: 2, plan: tiled, request: { model: 'cube', tiles: true, overlapUm: 2 } };
  mockPrint.apiPrintStart.mockResolvedValue(running);
  mockPrint.apiPrintGetStatus.mockResolvedValue(running);
  confirm.mockReturnValueOnce(true);
  fireEvent.click(screen.getByText('Print'));
  await screen.findByText(/exposing · tile 2\/2 · layer 2\/3 · Z 101.00 µm/);
  expect(confirm).toHaveBeenCalledWith(expect.stringMatching(/in 2 tiles\? .*X and Y move for the tiles, Z starts again for each/));
  expect(onCamera).toContainHTML('x="-60" y="0" width="124" height="32"');  // the second tile lies on the DMD now
  confirm.mockRestore();
});

test('the print area: what the camera sees, by hand, or measured with the light on', async () => {
  const confirm = jest.spyOn(window, 'confirm');
  const planned = (area) => waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ area })));
  mockPrint.apiPrintGetField.mockResolvedValue({ ...field, camera_area: [8, 0, 64, 32] });
  renderApp();
  await screen.findByText(/13 % of it is out of view/);
  fireEvent.click(screen.getByText('Camera view'));
  await planned([8, 0, 64, 32]);
  const right = screen.getByLabelText('Right px');
  fireEvent.change(right, { target: { value: '48' } });
  fireEvent.blur(right);
  await planned([8, 0, 48, 32]);
  mockSlm.apiSLMMeasureArea.mockResolvedValue({ area: [16, 8, 56, 24] });
  confirm.mockReturnValueOnce(false);
  fireEvent.click(screen.getByText('Measure…'));  // UV: it asks first
  expect(confirm).toHaveBeenLastCalledWith(expect.stringMatching(/It is UV/));
  expect(mockSlm.apiSLMMeasureArea).not.toHaveBeenCalled();
  confirm.mockReturnValueOnce(true);
  fireEvent.click(screen.getByText('Measure…'));
  await planned([16, 8, 56, 24]);
  fireEvent.click(screen.getByText('Whole DMD'));
  await planned(null);
  confirm.mockRestore();
});

test('the layer on the camera image can be hidden and Z sent back; both are kept', async () => {
  const { unmount } = renderApp();
  await screen.findByLabelText('DMD on the camera image');
  fireEvent.click(screen.getByLabelText('Layer on the camera image'));
  expect(screen.queryByLabelText('DMD on the camera image')).toBeNull();
  fireEvent.click(screen.getByText('Zero layer'));
  fireEvent.click(screen.getByLabelText('Back to the zero layer after the print'));
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ returnZ: true })));
  unmount();
  renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  expect(screen.getByLabelText('Back to the zero layer after the print')).toBeChecked();
  expect(screen.queryByLabelText('DMD on the camera image')).toBeNull();
  fireEvent.click(screen.getByLabelText('Layer on the camera image'));
  expect(screen.getByLabelText('DMD on the camera image')).toBeInTheDocument();
});

test('a text is drawn, sized in x, y and z, sliced like an STL and printed', async () => {
  const confirm = jest.spyOn(window, 'confirm');
  renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  fireEvent.click(screen.getByText('Part'));
  fireEvent.click(screen.getByText('Text'));
  await waitFor(() => expect(mockPrint.apiPrintUploadModel).toHaveBeenLastCalledWith('drawn_text', 'text openUC2,,300,50'));
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ model: 'drawn_text', unitUm: 1000, scale: 1 })));
  fireEvent.change(screen.getByLabelText('Text'), { target: { value: 'Jena' } });
  fireEvent.change(screen.getByLabelText('Width x µm'), { target: { value: '800' } });
  fireEvent.change(screen.getByLabelText('Height z µm'), { target: { value: '40' } });
  await waitFor(() => expect(mockPrint.apiPrintUploadModel).toHaveBeenLastCalledWith('drawn_text', 'text Jena,800,300,40'));
  fireEvent.click(screen.getByText('Fit to field'));  // 1.44 times as large, as thick as before
  await waitFor(() => expect(mockPrint.apiPrintUploadModel).toHaveBeenLastCalledWith('drawn_text', 'text Jena,1150,432,40'));

  // the status shows the print before its start returns: the form stays as it is
  const running = { running: true, phase: 'exposing', name: 'drawn_text', layer: 0, done: 0, total: 3, t_start: 1, plan,
    request: { model: 'drawn_text', sequence: '', zStartUm: 105 } };
  let started;
  mockPrint.apiPrintStart.mockReturnValue(new Promise((resolve) => { started = resolve; }));
  confirm.mockReturnValueOnce(true);
  fireEvent.click(screen.getByText('Print'));
  await waitFor(() => expect(mockPrint.apiPrintStart).toHaveBeenCalledWith(expect.objectContaining({ model: 'drawn_text' })));
  mockPrint.apiPrintGetStatus.mockResolvedValue(running);
  await screen.findByText('Stop', {}, { timeout: 4000 });
  started(running);
  mockPrint.apiPrintGetStatus.mockResolvedValue({ running: false, finished: true, done: 3, total: 3, t_start: 1 });
  await screen.findByText('Print', {}, { timeout: 4000 });
  expect(screen.getByLabelText('Text')).toHaveValue('Jena');

  fireEvent.change(screen.getByLabelText('Text'), { target: { value: ' ' } });
  expect(screen.getByText('Print')).toBeDisabled();
  fireEvent.click(screen.getByText('STL'));
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ model: 'cube' })));
  confirm.mockRestore();
}, 15000);

test('the test squares: 1 µm layers without base layers, on the print area', async () => {
  renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  fireEvent.click(screen.getByText('Layers and exposure'));
  fireEvent.change(screen.getByLabelText('Layer dz µm'), { target: { value: '20' } });
  fireEvent.change(screen.getByLabelText('Base layers'), { target: { value: '2' } });
  fireEvent.change(screen.getByLabelText('Exposure ms'), { target: { value: '40' } });
  fireEvent.click(screen.getByText('Part'));
  fireEvent.click(screen.getByText('Test'));
  expect(screen.getByText(/lit for 1, 2, 4 layers of 1 µm: 40, 80, 160 ms/)).toBeInTheDocument();
  await waitFor(() => expect(mockPrint.apiPrintUploadModel).toHaveBeenLastCalledWith('test_squares', 'squares 32,16'));
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ model: 'test_squares', layerUm: 1, baseLayers: 0, exposureMs: 40 })));
});

test('a vat: its own layer settings, no tiles or way back, and a part that can be lifted after a stop', async () => {
  const confirm = jest.spyOn(window, 'confirm');
  const planned = (body) => waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining(body)));
  window.localStorage.setItem('dmdPrint.params', JSON.stringify({ tiles: true, returnZ: true, layerUm: 4 }));  // from before the vat
  window.sessionStorage.setItem('dmdPrint.zStartUm', '"50"');
  renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  await planned({ tiles: true, returnZ: true, lift: false, zStartUm: 50, zDirection: 1 });
  expect(mockPrint.apiPrintPlan.mock.lastCall[0]).not.toHaveProperty('liftUm');
  mockPrint.apiPrintPlan.mockResolvedValue({ ...plan, layer_um: 50, lift: true, z_now: 0, z_start: 0, z_first: -50, z_end: -150, z_top: -5150 });
  fireEvent.click(screen.getByText('Layers and exposure'));
  fireEvent.click(screen.getByLabelText('Vat with film (lift between layers)'));
  // the focus on the glass is forgotten: it is not where the film is
  await planned({ lift: true, tiles: false, returnZ: false, zStartUm: null, zDirection: -1, layerUm: 50, baseLayers: 3, waitMs: 2000,
    liftUm: 1000, liftSpeedUmS: 500, returnSpeedUmS: 1000, approachUm: 200, approachSpeedUmS: 20, restMs: 500, baseWaitMs: 15000, endLiftUm: 5000, testGapUm: 0 });
  expect(screen.getByText(/no homing \(it is locked\), no change of the objective/)).toBeInTheDocument();
  expect(screen.queryByLabelText('Lift µm/s')).toBeNull();
  fireEvent.click(screen.getByText('Advanced'));
  fireEvent.change(screen.getByLabelText('Lift µm/s'), { target: { value: '300' } });
  await planned({ liftSpeedUmS: 300 });
  fireEvent.click(screen.getByText('Part'));
  expect(screen.queryByLabelText('Print in tiles')).toBeNull();
  fireEvent.click(screen.getByText('Zero layer'));
  expect(screen.queryByLabelText('Back to the zero layer after the print')).toBeNull();
  await screen.findByText(/Z -50.00 → -150.00 µm, lifted up to -5150.00/);

  // it starts at the zero layer that was planned, not at the first layer
  const request = { model: 'cube', lift: true, liftUm: 1000, testGapUm: 0 };
  const stopped = { running: false, finished: true, stopped: true, done: 1, total: 3, z: -100, t_start: 1, request };
  mockPrint.apiPrintStart.mockResolvedValue(stopped);
  mockPrint.apiPrintGetStatus.mockResolvedValue(stopped);
  confirm.mockReturnValueOnce(true);
  fireEvent.click(screen.getByText('Print'));
  await waitFor(() => expect(mockPrint.apiPrintStart).toHaveBeenCalledWith(expect.objectContaining({ lift: true, zStartUm: 0 })));
  expect(confirm).toHaveBeenCalledWith(expect.stringMatching(/in the vat\? Z moves from 0.00 to the first layer at -50.00 µm, lifts the part by 1000 µm after every layer .* its highest, -5150.00 µm/));
  mockPrint.apiPrintLiftPart.mockResolvedValue({ ...stopped, z: -1100 });
  mockPrint.apiPrintGetStatus.mockResolvedValue({ ...stopped, z: -1100 });  // as the backend: a poll may come right after
  fireEvent.click(await screen.findByText('Lift the part'));
  await screen.findByText(/stopped after 1\/3 layers · Z -1100.00 µm/);

  // the test squares: one height, the layer dz above the film
  fireEvent.click(screen.getByText('Part'));
  fireEvent.click(screen.getByText('Test'));
  await planned({ model: 'test_squares', lift: true, layerUm: 1, baseLayers: 0, testGapUm: 50 });
  expect(screen.getByText(/lit for 1, 2, 4 pictures: 50, 100, 200 ms.*not divided by the layers/)).toBeInTheDocument();
  // back to the glass slide: its settings are still there
  fireEvent.click(screen.getByText('STL'));
  fireEvent.click(screen.getByText('Layers and exposure'));
  fireEvent.click(screen.getByLabelText('Vat with film (lift between layers)'));
  await planned({ lift: false, layerUm: 4, baseLayers: 0, waitMs: 500, zDirection: 1, tiles: true, returnZ: true });
  confirm.mockRestore();
}, 15000);

test('the step from layer to layer can be tried out, and Z goes back', async () => {
  renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  fireEvent.click(screen.getByText('Zero layer'));
  mockMove.mockResolvedValue({ position: { Z: 13.345 } });
  fireEvent.click(screen.getByText('Z + 1 µm'));
  await screen.findByText('Z 13.35 µm, was 12.35');
  expect(mockMove).toHaveBeenLastCalledWith({ z: 1, isAbsolute: false, isBlocking: true });
  fireEvent.change(screen.getByLabelText('Layers'), { target: { value: '5' } });
  fireEvent.blur(screen.getByLabelText('Layers'));
  mockMove.mockResolvedValue({ position: { Z: 8.345 } });
  fireEvent.click(screen.getByText('Z − 5 µm'));
  await screen.findByText('Z 8.35 µm, was 12.35');
  expect(mockMove).toHaveBeenLastCalledWith({ z: -5, isAbsolute: false, isBlocking: true });
  fireEvent.click(screen.getByText('Back'));
  await waitFor(() => expect(screen.queryByText(/was 12.35/)).toBeNull());
  expect(mockMove).toHaveBeenLastCalledWith({ z: 12.345, isBlocking: true });
});

test('without calibration the app says so, shows no layer on the camera and can calibrate', async () => {
  mockPrint.apiPrintGetField.mockResolvedValue({ ...field, calibrated: false, display_to_camera: null, error: 'Calibrate the camera to the DMD first' });
  renderApp();
  await screen.findByText('Calibrate the camera to the DMD first');
  expect(screen.getByText('not calibrated')).toBeInTheDocument();
  expect(screen.queryByLabelText('DMD on the camera image')).toBeNull();
  fireEvent.click(screen.getByText('Calibrate…'));
  await screen.findByText('Automatic');
  expect(screen.getAllByTestId('live-view')).toHaveLength(1);  // the dialog's, not two streams
});

test('the 3D view turns a part as the backend does (orient_model, scipy "xyz")', () => {
  const angles = { tiltXDeg: 30, tiltYDeg: 40, rotationDeg: 50 };
  const v = new THREE.Vector3(1, 2, 3).applyQuaternion(toQuaternion(angles));
  [1.801281, 2.50769, 2.113499].forEach((want, i) => expect(v.getComponent(i)).toBeCloseTo(want, 5));
  expect(toAngles(toQuaternion(angles))).toEqual(angles);
  // another quarter turn is about the fixed axes, whatever the part was turned before
  expect(turn({ tiltXDeg: 0, tiltYDeg: 0, rotationDeg: 30 }, 'z', 90)).toEqual({ tiltXDeg: 0, tiltYDeg: 0, rotationDeg: 120 });
  const up = new THREE.Vector3(0, 0, 1).applyQuaternion(toQuaternion(turn(turn(angles, 'x', 90), 'x', -90)));
  const was = new THREE.Vector3(0, 0, 1).applyQuaternion(toQuaternion(angles));
  expect(up.distanceTo(was)).toBeLessThan(1e-3);
  // the clicked face ends up facing the floor
  const n = new THREE.Vector3(1, 0, 0).applyQuaternion(toQuaternion(angles));
  const flat = new THREE.Vector3(1, 0, 0).applyQuaternion(toQuaternion(layFlat(angles, n)));
  expect(flat.z).toBeCloseTo(-1, 5);
});

test('the UV light goes off when the app opens, and the user hears it if it does not', async () => {
  const { unmount } = renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  expect(mockPrint.apiPrintDarken).toHaveBeenCalledTimes(1);
  unmount();
  mockPrint.apiPrintDarken.mockRejectedValue({ response: { data: { detail: 'The UV light could not be switched off: no answer' } } });
  renderApp();
  await screen.findByText(/could not be switched off: no answer/);
});

test('unlinked, a size changes one side of the part only', async () => {
  const planned = (body) => waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining(body)));
  const type = (label, value) => {
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
    fireEvent.blur(screen.getByLabelText(label));
  };
  renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  fireEvent.click(screen.getByText('Part'));
  type('Size z µm', '6');  // linked: all of it
  await planned({ scale: 2, stretch: [1, 1, 1] });
  fireEvent.click(screen.getByLabelText('Link x, y, z'));
  type('Size z µm', '4.5');
  await planned({ scale: 2, stretch: [1, 1, 1.5] });
  type('Size x µm', '5');
  await planned({ scale: 2, stretch: [0.5, 1, 1.5] });
  fireEvent.click(screen.getByText('Undo stretch 0.5 × 1 × 1.5'));
  await planned({ scale: 2, stretch: [1, 1, 1] });
});

test('a raft lies under the part; the calibrated light is offered for the layer height', async () => {
  const planned = (body) => waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining(body)));
  mockPrint.apiPrintGetCalibration.mockResolvedValue({ ...uncalibrated, depthUm: 100, startMs: 20 });
  renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  fireEvent.click(screen.getByText('Layers and exposure'));
  mockPrint.apiPrintPlan.mockResolvedValue({ ...plan, layers: 5, raft_layers: 2, raft_um: 100, layer_um: 50 });
  fireEvent.click(screen.getByLabelText('Vat with film (lift between layers)'));
  fireEvent.click(screen.getByLabelText('Raft'));
  await planned({ lift: true, raftLayers: 2, raftUm: 100, raftMarginUm: 100, layerUm: 50 });
  await screen.findByText(/a raft of 2 × 100 µm and 3 layers × 50 µm/);
  expect(screen.getByTestId('scene')).toHaveTextContent('layerZ=50');  // the middle of the first raft layer
  // 50 µm need 1.5 x 20 e^(1/2) ms, the raft 4 x 20 e
  fireEvent.click(screen.getByText('Light as calibrated: 49 ms, base 220 ms'));
  await planned({ exposureMs: 49, baseExposureMs: 220 });
  expect(screen.queryByText(/Light as calibrated/)).toBeNull();
  // the squares are printed as they are
  fireEvent.click(screen.getByText('Part'));
  fireEvent.click(screen.getByText('Test'));
  await planned({ model: 'test_squares', raftLayers: 0 });
});

test('a print is measured on the camera image, and the size of the next ones corrected', async () => {
  renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  fireEvent.click(screen.getByText('Calibrate the print'));
  fireEvent.click(screen.getByText('3 Size'));
  fireEvent.click(screen.getByText('Set up the posts'));
  await waitFor(() => expect(mockPrint.apiPrintUploadModel).toHaveBeenLastCalledWith('calibration_posts', 'posts 32,16'));
  fireEvent.click(screen.getByText('Measure on the camera image'));
  fireEvent.click(screen.getByTestId('live-view'));
  fireEvent.click(screen.getByTestId('live-view'));
  await screen.findByText('0 µm in x, 0 µm in y');  // twice the same spot
  expect(screen.getByLabelText('points to measure')).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText('Measured x µm'), { target: { value: '21' } });  // 20 µm were wanted
  fireEvent.click(screen.getByText('Use it'));
  await waitFor(() => expect(mockPrint.apiPrintSetCalibration).toHaveBeenCalledWith({ ...uncalibrated, x: 1.05 }));
  await screen.findByText('x 1.05, y 1, z 1');
});

test('the registry gates the app on DMDPrintController', () => {
  expect(APP_REGISTRY.dmdPrint.pluginId).toBe('DMDPrint');
  expect(isAppAvailableForControllers(APP_REGISTRY.dmdPrint, ['DMDPrintController'])).toBe(true);
  expect(isAppAvailableForControllers(APP_REGISTRY.dmdPrint, ['SLMController'])).toBe(false);
});
