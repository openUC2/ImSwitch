/**
 * SLM / DMD app: mounts every tab against a mocked backend and checks that the
 * status reaches the header, a pattern request carries its parameters, and the
 * app registry entry is gated on the SLMController.
 */
import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { Provider } from 'react-redux';
import { configureStore } from '@reduxjs/toolkit';
import liveStreamReducer from '../state/slices/LiveStreamSlice';
import { APP_REGISTRY, isAppAvailableForControllers } from '../constants/appRegistry';

// a live image of 480 x 300 px; a click on it lands at (100, 50)
jest.mock('../axon/LiveViewControlWrapper', () => {
  const ReactInMock = require('react');
  return (props) => {
    ReactInMock.useEffect(() => { props.onImageLoad(480, 300); }, []);
    return <div data-testid="live-view" onClick={() => props.onClick?.(100, 50)}>{props.overlayContent}</div>;
  };
});
jest.mock('../backendapi/apiSettingsControllerGetDetectorNames', () => () =>
  Promise.resolve(['WidefieldCamera']));

const status = {
  name: 'SLM', backend: 'virtual', displayIndex: 0, width: 1280, height: 800, connected: true,
  error: '', seq: 1, source: 'init', settleTimeMs: 10, calibrated: false, calibration: {},
  affine: { a11: 1, a12: 0, tx: 0, a21: 0, a22: 1, ty: 0 },
  patterns: ['blank', 'checkerboard', 'disk', 'grating', 'grid'],
  acquisition: { running: false }, calibration_run: { running: false }, play: { running: false },
};
// CRA runs Jest with resetMocks: implementations must be (re)set in beforeEach.
const mockApi = {
  apiSLMGetStatus: jest.fn(), apiSLMShowPattern: jest.fn(), apiSLMListSequences: jest.fn(),
  apiSLMGetCalibrationPoints: jest.fn(), slmPreviewUrl: jest.fn(), slmSequenceFrameUrl: jest.fn(),
  slmAcquiredFrameUrl: jest.fn(), apiSLMSetLight: jest.fn(), apiSLMExpose: jest.fn(),
  apiSLMComputeAffine: jest.fn(),
};
beforeEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
  mockApi.apiSLMGetStatus.mockResolvedValue(status);
  mockApi.apiSLMShowPattern.mockResolvedValue(status);
  mockApi.apiSLMListSequences.mockResolvedValue([{ name: 'demo', count: 3, size: [1280, 800], frames: ['a', 'b', 'c'] }]);
  mockApi.apiSLMGetCalibrationPoints.mockResolvedValue([[640, 400], [320, 200], [960, 200]]);
  mockApi.slmPreviewUrl.mockReturnValue('http://x/preview.png');
  mockApi.slmSequenceFrameUrl.mockReturnValue('http://x/frame.png');
  mockApi.slmAcquiredFrameUrl.mockReturnValue('http://x/acq.png');
});
jest.mock('../backendapi/apiSLMController', () => mockApi);

const SLMController = require('../components/SLMController.jsx').default;

const renderApp = () => {
  const store = configureStore({ reducer: { liveStreamState: liveStreamReducer } });
  return render(<Provider store={store}><SLMController /></Provider>);
};

test('header shows the display status and a pattern request carries its parameters', async () => {
  renderApp();
  await screen.findByText('1280 × 800 px');
  expect(screen.getByText('virtual[0]')).toBeInTheDocument();
  expect(screen.getByText('not calibrated')).toBeInTheDocument();
  fireEvent.click(screen.getByText('Show'));
  await waitFor(() => expect(mockApi.apiSLMShowPattern).toHaveBeenCalled());
  const [kind, params] = mockApi.apiSLMShowPattern.mock.calls[0];
  expect(kind).toBe('grating');
  expect(params).toMatchObject({ period: 32, angle: 0, duty: 0.5 });
  fireEvent.click(screen.getByText('All off'));
  await waitFor(() => expect(mockApi.apiSLMShowPattern).toHaveBeenLastCalledWith('blank', { value: 0 }));
});

test('every tab mounts against the mocked backend', async () => {
  renderApp();
  await screen.findByText('1280 × 800 px');
  fireEvent.click(screen.getByText('Draw on camera'));
  expect(screen.getByText('Project')).toBeInTheDocument();
  expect(screen.getByTestId('live-view')).toBeInTheDocument();
  fireEvent.click(screen.getByText('Calibrate'));
  expect(screen.getByText('Run')).toBeInTheDocument();
  fireEvent.click(screen.getByText('Start'));
  await waitFor(() => expect(mockApi.apiSLMGetCalibrationPoints).toHaveBeenCalledWith(5));
  await screen.findByText(/Click spot 1\/3/);
  fireEvent.click(screen.getByText('Sequence'));
  await screen.findByText('demo');
  expect(screen.getByText('Upload images…')).toBeInTheDocument();
});

test('calibration clicks go out in live image pixels with the size of that image', async () => {
  renderApp();
  await screen.findByText('1280 × 800 px');
  fireEvent.click(screen.getByText('Calibrate'));
  fireEvent.click(screen.getByText('Start'));
  await screen.findByText(/Click spot 1\/3/);
  [1, 2, 3].forEach(() => fireEvent.click(screen.getByTestId('live-view')));
  fireEvent.click(screen.getByText('Compute (3/3)'));
  await waitFor(() => expect(mockApi.apiSLMComputeAffine).toHaveBeenCalledWith(
    [[100, 50], [100, 50], [100, 50]], [[640, 400], [320, 200], [960, 200]], [480, 300]));
});

test('tab and parameters are kept while another app is open', async () => {
  const { unmount } = renderApp();
  await screen.findByText('1280 × 800 px');
  fireEvent.change(screen.getByLabelText('Period px'), { target: { value: '48' } });
  fireEvent.click(screen.getByText('Sequence'));
  unmount();
  renderApp();
  await screen.findByText('Upload images…');  // the tab that was open
  fireEvent.click(screen.getByText('Patterns'));
  expect(screen.getByLabelText('Period px')).toHaveValue(48);
});

test('a parameter the backend refuses is named, not a crash', () => {
  const { errText } = require('../components/SLMController.jsx');
  const refused = (data) => errText({ message: 'Request failed with status code 422', response: { data } });
  expect(refused({ detail: 'Parsing of Request failed.', errors: [{ loc: ['body', 'scale'], msg: 'Input should be a valid number' }] }))
    .toBe('scale: Input should be a valid number');
  expect(refused({ detail: 'busy' })).toBe('busy');
  expect(refused({ detail: { reason: 'busy', message: 'a print runs' } })).toBe('a print runs');
  expect(refused(undefined)).toBe('Request failed with status code 422');
});

test('a network DMD gets the light card: on, and a timed pulse', async () => {
  mockApi.apiSLMGetStatus.mockResolvedValue({
    ...status, backend: 'network', host: '192.168.9.2', port: 8000,
    device: { mock: true, errors: {}, light: { on: false, continuous: false, pwm: 50, pwm_max: 1023, exposure_left_ms: 0 } },
  });
  mockApi.apiSLMSetLight.mockResolvedValue({});
  mockApi.apiSLMExpose.mockResolvedValue({ frames: 30, ms: 500 });
  renderApp();
  await screen.findByText('network 192.168.9.2:8000');
  expect(screen.getByText('device in mock mode')).toBeInTheDocument();
  fireEvent.click(screen.getByText('Light on'));
  await waitFor(() => expect(mockApi.apiSLMSetLight).toHaveBeenCalledWith({ on: true }));
  fireEvent.click(screen.getByText('Expose'));
  await waitFor(() => expect(mockApi.apiSLMExpose).toHaveBeenCalledWith(500));
  await screen.findByText('30 frames = 500.0 ms');
});

test('the registry gates the app on SLMController', () => {
  expect(APP_REGISTRY.slm.pluginId).toBe('SLM');
  expect(isAppAvailableForControllers(APP_REGISTRY.slm, ['SLMController'])).toBe(true);
  expect(isAppAvailableForControllers(APP_REGISTRY.slm, ['LaserController'])).toBe(false);
});
