/**
 * DMD 3D Print app: against a mocked backend the first STL is sliced, "Fit to field"
 * takes the suggested scale, the layer lands on the camera image through the
 * display -> camera affine, Print asks first, and the registry gates the app on the
 * DMDPrintController. The three.js scene is mocked (Jest cannot load three/examples).
 */
import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { APP_REGISTRY, isAppAvailableForControllers } from '../constants/appRegistry';

jest.mock('../axon/LiveViewControlWrapper', () => {
  const ReactInMock = require('react');
  return (props) => {
    ReactInMock.useEffect(() => { props.onImageLoad(640, 480); }, []);
    return <div data-testid="live-view">{props.overlayContent}</div>;
  };
});
jest.mock('../components/dmdprint/PrintScene', () => (props) => (
  <div data-testid="scene">{`${props.view} k=${props.k} layerZ=${props.layerZ}`}</div>
));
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
  size_px: [20, 20], um_per_px: 0.5, camera_um_per_px: 1, fit_scale: 1.44, field_fill: 0.625,
  positioner: 'Stage', axis: 'Z', z_start: 100, z_end: 98, exposure_s: 3, estimated_s: 5,
  warnings: [],
};
// CRA runs Jest with resetMocks: implementations must be (re)set in beforeEach.
const mockPrint = {
  apiPrintUploadModel: jest.fn(), apiPrintListModels: jest.fn(), apiPrintDeleteModel: jest.fn(),
  printModelFileUrl: jest.fn(), apiPrintGetField: jest.fn(), apiPrintPlan: jest.fn(),
  printLayerUrl: jest.fn(), apiPrintStart: jest.fn(), apiPrintPause: jest.fn(),
  apiPrintResume: jest.fn(), apiPrintStop: jest.fn(), apiPrintGetStatus: jest.fn(),
};
const mockSlm = { apiSLMListSequences: jest.fn() };
beforeEach(() => {
  mockPrint.apiPrintListModels.mockResolvedValue([{ name: 'cube' }, { name: 'lens' }]);
  mockPrint.printModelFileUrl.mockReturnValue('http://x/cube.stl');
  mockPrint.apiPrintGetField.mockResolvedValue(field);
  mockPrint.apiPrintPlan.mockResolvedValue(plan);
  mockPrint.printLayerUrl.mockImplementation((layer, size) => `http://x/layer${layer}_${size}.png`);
  mockPrint.apiPrintGetStatus.mockResolvedValue({ running: false });
  mockPrint.apiPrintStart.mockResolvedValue({ running: true, phase: 'starting', done: 0, total: 3 });
  mockSlm.apiSLMListSequences.mockResolvedValue([]);
});
jest.mock('../backendapi/apiDMDPrintController', () => mockPrint);
jest.mock('../backendapi/apiSLMController', () => mockSlm);

const DMDPrintController = require('../components/dmdprint/DMDPrintController.jsx').default;

const renderApp = () => render(<DMDPrintController />);

test('slices the first model, fits it to the field and shows the layer on the camera', async () => {
  renderApp();
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenCalled());
  expect(mockPrint.apiPrintPlan.mock.calls[0][0]).toMatchObject({ model: 'cube', scale: 1, unitUm: 1000, pixelSizeUm: 0 });
  await screen.findByText(/3 layers × 1 µm/);
  expect(screen.getByText(/63 % of the room/)).toBeInTheDocument();
  expect(screen.getByText(/DMD 32.0 × 16.0 µm/)).toBeInTheDocument();
  expect(screen.getByTestId('scene')).toHaveTextContent('3d k=1000 layerZ=0.5');

  // camera image: display px -> stream px through the inverse affine, pixel centres at integers
  const image = await screen.findByLabelText('layer on the camera image');
  expect(image).toHaveAttribute('transform', 'matrix(2 0 0 2 9.5 19.5)');
  expect(image).toHaveAttribute('href', expect.stringMatching(/layer0_0/));

  fireEvent.click(screen.getByText('Fit to field ×1.44'));
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ scale: 1.44 })));
  fireEvent.click(screen.getByText('Top (XY)'));
  expect(screen.getByTestId('scene')).toHaveTextContent('top k=1440');
});

test('the layer follows a subsampled stream (camera 1280 px wide, stream 640 px)', async () => {
  mockPrint.apiPrintGetField.mockResolvedValue({ ...field, camera_px: [1280, 960] });
  renderApp();
  const image = await screen.findByLabelText('layer on the camera image');
  await waitFor(() => expect(image).toHaveAttribute('transform', 'matrix(1 0 0 1 4.75 9.75)'));
});

test('Print asks first and starts with the planned parameters', async () => {
  const confirm = jest.spyOn(window, 'confirm');
  renderApp();
  await screen.findByText(/3 layers × 1 µm/);
  confirm.mockReturnValueOnce(false);
  fireEvent.click(screen.getByText('Print'));
  expect(confirm).toHaveBeenCalledWith(expect.stringMatching(/Z moves from 100.00 to 98.00 µm/));
  expect(mockPrint.apiPrintStart).not.toHaveBeenCalled();

  fireEvent.click(screen.getByText('Use current Z'));
  await waitFor(() => expect(screen.getByLabelText('Zero layer Z µm')).toHaveValue(12.35));
  await waitFor(() => expect(mockPrint.apiPrintPlan).toHaveBeenLastCalledWith(expect.objectContaining({ zStartUm: 12.35 })));
  // the print runs with its own plan (as if started elsewhere): the app shows that one
  const running = { running: true, phase: 'exposing', name: 'cube', layer: 6, done: 6, total: 17, z: 24, t_start: 1,
    remaining_s: 6, plan: { ...plan, layers: 17, layer_um: 4, z_end: 64 },
    request: { model: 'cube', sequence: '', unitUm: 1000, scale: 2.5, rotationDeg: 90, mirror: false, layerUm: 4,
      zStartUm: null, zDirection: 1, exposureMs: 600, pwm: null } };
  mockPrint.apiPrintStart.mockResolvedValue(running);
  mockPrint.apiPrintGetStatus.mockResolvedValue(running);
  confirm.mockReturnValueOnce(true);
  fireEvent.click(screen.getByText('Print'));
  await waitFor(() => expect(mockPrint.apiPrintStart).toHaveBeenCalledWith(expect.objectContaining({ model: 'cube', zStartUm: 12.35, zDirection: 1 })));
  await screen.findByText('Stop');
  expect(screen.getByText(/exposing · layer 7\/17 · Z 24.00 µm/)).toBeInTheDocument();
  await screen.findByText(/Layer 7\/17 · z 26.00 µm/);  // the slider follows the print
  expect(screen.getByText(/printing cube: 17 layers × 4 µm/)).toBeInTheDocument();
  // the form (and the 3D scene) take over the print's parameters
  await waitFor(() => expect(screen.getByLabelText('Scale')).toHaveValue(2.5));
  expect(screen.getByLabelText('Rotation °')).toHaveValue(90);
  expect(screen.getByTestId('scene')).toHaveTextContent('k=2500');
  confirm.mockRestore();
});

test('without calibration the field says so and the camera shows no layer', async () => {
  mockPrint.apiPrintGetField.mockResolvedValue({ ...field, calibrated: false, display_to_camera: null, error: 'Calibrate the camera to the DMD first' });
  renderApp();
  await screen.findByText('Calibrate the camera to the DMD first');
  expect(screen.getByText('not calibrated')).toBeInTheDocument();
  expect(screen.queryByLabelText('layer on the camera image')).toBeNull();
});

test('the registry gates the app on DMDPrintController', () => {
  expect(APP_REGISTRY.dmdPrint.pluginId).toBe('DMDPrint');
  expect(isAppAvailableForControllers(APP_REGISTRY.dmdPrint, ['DMDPrintController'])).toBe(true);
  expect(isAppAvailableForControllers(APP_REGISTRY.dmdPrint, ['SLMController'])).toBe(false);
});
