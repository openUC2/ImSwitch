/**
 * Parts of the DMD 3D Print app on their own: what happens right now in a print (the picture
 * follows the steps that the backend reports and goes on by the browser's clock), where the time
 * goes, homing that is locked until the vat is out, and what is computed from measured prints.
 */
import React from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import PrintProcess, { fmtS, follow } from '../components/dmdprint/PrintProcess';
import PrintCalibration, { NOT_CALIBRATED, fitLight, suggestLight } from '../components/dmdprint/PrintCalibration';
import HomeZ from '../components/dmdprint/HomeZ';

jest.mock('../components/dmdprint/drawnParts', () => ({
  TEST_LAYERS: [1, 2, 4, 8], postsSize: () => ({ x: 650, y: 320, z: 200 }),
}));
const mockHoming = { status: jest.fn(), allow: jest.fn(), home: jest.fn() };
jest.mock('../backendapi/apiPositionerControllerGetHomingStatus', () => () => mockHoming.status());
jest.mock('../backendapi/apiPositionerControllerSetHomingAllowed', () => (v) => mockHoming.allow(v));
jest.mock('../backendapi/apiPositionerControllerHomeAxis', () => (axis) => mockHoming.home(axis));

const steps = [
  { phase: 'lowering', s: 1, from_um: 1000, to_um: 200 }, { phase: 'approaching', s: 7.5, from_um: 200, to_um: 50 },
  { phase: 'waiting', s: 15, from_um: 50, to_um: 50 }, { phase: 'exposing', s: 0.5, from_um: 50, to_um: 50 },
  { phase: 'resting', s: 0.5, from_um: 50, to_um: 50 }, { phase: 'lifting', s: 2, from_um: 50, to_um: 1050 },
];
const plan = {
  layers: 14, layer_um: 50, height_um: 700, lift: true, lift_um: 1000, test_gap_um: 0,
  time_s: { approaching: 15, lowering: 12, waiting: 90, exposing: 7, resting: 7, lifting: 36, other: 14 },
};
beforeEach(() => window.localStorage.clear());

test('the picture goes on by itself between two answers of the backend', () => {
  expect(follow(steps, 1, 3.75)).toEqual({ i: 1, f: 0.5, over: 125 });
  expect(follow(steps, 1, 7.6)).toEqual({ i: 1, f: 1, over: 50 });      // the stage needs a moment to arrive
  expect(follow(steps, 1, 8.8).i).toBe(2);
  expect(follow(steps, 5, 99)).toEqual({ i: 5, f: 1, over: 1050 });     // never past the last step
  expect([fmtS(7.5), fmtS(42.4), fmtS(119.6)]).toEqual(['7.5 s', '42 s', '2:00 min']);
});

test('while a print runs it says what happens now, with the light and the height of the glass', () => {
  const job = { running: true, steps, step: 1, step_s: 3.75, layer: 0, done: 0 };
  const { rerender } = render(<PrintProcess job={job} plan={plan} layer={0} planned={[]} />);
  expect(screen.getByText('Now layer 1/14')).toBeInTheDocument();
  expect(screen.getByText(/The last stretch slowly.* Glass 125 µm over the film/)).toBeInTheDocument();
  expect(screen.getByLabelText('side view: down slowly')).toBeInTheDocument();
  rerender(<PrintProcess job={{ ...job, step: 3, step_s: 0.1 }} plan={plan} layer={0} planned={[]} />);
  expect(screen.getByLabelText('side view: UV light')).toBeInTheDocument();
  rerender(<PrintProcess job={{ ...job, step: 5, step_s: 2, paused: true }} plan={plan} layer={0} planned={[]} />);
  expect(screen.getByText(/Paused\./)).toBeInTheDocument();
  // the lift before the first layer, and a print on a glass slide
  rerender(<PrintProcess job={{ ...job, steps: [steps[5]], step: 0 }} plan={plan} layer={0} planned={[]} />);
  expect(screen.getByLabelText('side view: up')).toBeInTheDocument();
  const glass = [{ phase: 'moving', s: 0.5, from_um: 0, to_um: 50 }, { phase: 'waiting', s: 1, from_um: 50, to_um: 50 }, { phase: 'exposing', s: 1, from_um: 50, to_um: 50 }];
  rerender(<PrintProcess job={{ ...job, steps: glass, step: 2 }} plan={{ ...plan, lift: false, lift_um: 0 }} layer={1} planned={[]} />);
  expect(screen.getByLabelText('side view: UV light')).toBeInTheDocument();
});

test('the time of a layer and of the print, and what would make it shorter', () => {
  jest.useFakeTimers();
  render(<PrintProcess job={{}} plan={plan} layer={0} planned={steps} />);
  expect(screen.getByLabelText('side view: at rest')).toBeInTheDocument();      // no light without a print
  expect(screen.getByLabelText(/^this layer: down 1.0 s, down slowly 7.5 s, wait 15 s, UV light 0.5 s/)).toBeInTheDocument();
  expect(screen.getByLabelText(/^all layers: down 12 s, down slowly 15 s, wait 1:30 min/)).toBeInTheDocument();
  expect(screen.getByText(/About 3:01 min in all, most of it for “wait”. Shorter with: shorter waits/)).toBeInTheDocument();
  fireEvent.click(screen.getByText('Play this layer'));
  act(() => { jest.advanceTimersByTime(400); });
  expect(screen.getByLabelText('side view: down')).toBeInTheDocument();
  fireEvent.click(screen.getByText('Stop playing'));
  expect(screen.getByLabelText('side view: at rest')).toBeInTheDocument();
  jest.useRealTimers();
});

test('light through the resin: fitted from two heights, and suggested for thinner layers', () => {
  // Dp = 100 µm, hardening begins at 20 ms
  const ms = (gap) => 20 * Math.exp(gap / 100);
  const fit = fitLight([{ gap: 50, ms: ms(50) }, { gap: 200, ms: ms(200) }, { gap: 300, ms: null }]);
  expect(fit).toEqual({ depthUm: 100, startMs: 20 });
  expect(fitLight([{ gap: 50, ms: 100 }])).toBeNull();
  expect(fitLight([{ gap: 50, ms: 100 }, { gap: 200, ms: 90 }])).toBeNull();    // cannot be
  // half the layer needs less light, but much more than half of it; twice the PWM half the time
  const [at100, at50] = [100, 50].map((um) => suggestLight(fit, um, um).exposureMs);
  expect([at100, at50]).toEqual([82, 49]);
  expect(suggestLight({ ...fit, pwm: 500 }, 50, 50, 1000).exposureMs).toBe(25);
  expect(suggestLight(NOT_CALIBRATED, 50, 50)).toBeNull();
});

test('how far Z really goes: two surfaces a known distance apart', async () => {
  const save = jest.fn().mockResolvedValue();
  const getZ = jest.fn().mockResolvedValueOnce(5000).mockResolvedValueOnce(6923);
  render(<PrintCalibration cal={NOT_CALIBRATED} save={save} p={{ lift: true, exposureMs: 100 }} edit={jest.fn()} field={[930, 530]}
    getZ={getZ} act={(fn) => fn()} marks={null} setMarks={jest.fn()} />);
  fireEvent.click(screen.getByText('First surface'));
  await screen.findByText('First surface: Z 5000.0');
  fireEvent.click(screen.getByText('Second surface'));
  await screen.findByText(/The stage counted 1923 µm for 1000 µm: 1 µm of Z is 0.52 µm/);
  fireEvent.click(screen.getByText('Use it'));
  expect(save).toHaveBeenCalledWith({ z: 0.52 });
});

test('the first firm square at each height gives the light', async () => {
  const [save, edit] = [jest.fn().mockResolvedValue(), jest.fn()];
  render(<PrintCalibration cal={NOT_CALIBRATED} save={save} p={{ lift: true, exposureMs: 100 }} edit={edit} field={[930, 530]} pwm={1023}
    getZ={jest.fn()} act={(fn) => fn()} marks={null} setMarks={jest.fn()} />);
  fireEvent.click(screen.getByText('2 Light'));
  fireEvent.click(screen.getAllByText('Set up')[1]);
  expect(edit).toHaveBeenCalledWith({ source: 'test', layerUm: 150 });
  for (const [i, n] of [[0, '2'], [1, '4']]) {
    fireEvent.mouseDown(screen.getAllByRole('combobox')[i]);
    fireEvent.click(await screen.findByRole('option', { name: n }));
  }
  // 200 ms reach through 50 µm and 400 ms through 150 µm: Dp = 100 / ln 2
  await screen.findByText(/The light goes 144.3 µm deep \(Dp\); hardening begins at 141 ms/);
  fireEvent.click(screen.getByText('Use it'));
  expect(save).toHaveBeenCalledWith({ depthUm: 144.3, startMs: 141, pwm: 1023 });
});

test('Z is homed only once the user says that the vat is out', async () => {
  const confirm = jest.spyOn(window, 'confirm');
  mockHoming.status.mockResolvedValue({ homingLocked: 'a vat may be in the way', homed: { Z: false } });
  mockHoming.allow.mockResolvedValue({ homingLocked: '', homed: { Z: false } });
  mockHoming.home.mockResolvedValue(null);
  render(<HomeZ act={(fn) => fn()} nonce={0} />);
  await screen.findByText(/Z was not homed since the microscope was switched on/);
  expect(screen.getByText('Home Z')).toBeDisabled();
  confirm.mockReturnValueOnce(false);
  fireEvent.click(screen.getByLabelText(/Allow homing/));
  expect(confirm).toHaveBeenLastCalledWith(expect.stringMatching(/Are the vat and the printing plate out/));
  expect(mockHoming.allow).not.toHaveBeenCalled();
  confirm.mockReturnValue(true);
  fireEvent.click(screen.getByLabelText(/Allow homing/));
  await waitFor(() => expect(screen.getByText('Home Z')).toBeEnabled());
  expect(mockHoming.allow).toHaveBeenCalledWith(true);
  fireEvent.click(screen.getByText('Home Z'));
  await waitFor(() => expect(mockHoming.home).toHaveBeenCalledWith('Z'));
  confirm.mockRestore();
});
