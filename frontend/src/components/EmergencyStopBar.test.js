import { act, render, screen, waitFor } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import EmergencyStopBar from "./EmergencyStopBar";
import uc2Reducer, * as uc2Slice from "../state/slices/UC2Slice";
import webSocketReducer from "../state/slices/WebSocketSlice";
import apiUC2ConfigControllerGetBusStatus from "../backendapi/apiUC2ConfigControllerGetBusStatus";

jest.mock("../backendapi/apiUC2ConfigControllerGetBusStatus");

const mountBar = ({ connected = true } = {}) => {
  const store = configureStore({
    reducer: { uc2State: uc2Reducer, webSocketState: webSocketReducer },
  });
  store.dispatch(uc2Slice.setBackendConnected(connected));
  store.dispatch(uc2Slice.setUc2Connected(connected));
  render(
    <Provider store={store}>
      <EmergencyStopBar />
    </Provider>,
  );
  return store;
};

afterEach(() => jest.resetAllMocks());

it("shows a button pressed before the page opened, read on connect", async () => {
  apiUC2ConfigControllerGetBusStatus.mockResolvedValue({
    power: 1,
    emergencyActive: true,
    available: false,
  });
  mountBar();
  const bar = await screen.findByRole("alert");
  expect(bar).toHaveTextContent("Emergency stop pressed");
  expect(bar).toHaveTextContent("Bus power is off");
  expect(bar).toHaveTextContent("release the button");
});

it("goes away on release and reads whether bus power came back", async () => {
  apiUC2ConfigControllerGetBusStatus.mockResolvedValue({ power: 1, emergencyActive: false });
  const store = mountBar();
  await waitFor(() => expect(apiUC2ConfigControllerGetBusStatus).toHaveBeenCalledTimes(1));
  expect(screen.queryByRole("alert")).toBeNull();

  // the pressed event (sigBusStatusUpdate); the board reads it pressed as well
  apiUC2ConfigControllerGetBusStatus.mockResolvedValue({ power: 1, emergencyActive: true });
  act(() => {
    store.dispatch(uc2Slice.setBusStatus({ emergencyActive: true, available: false }));
  });
  expect(screen.getByRole("alert")).toBeInTheDocument();

  // the released event: the bar goes, the bus power is read again (still off)
  apiUC2ConfigControllerGetBusStatus.mockResolvedValue({ power: 0, emergencyActive: false });
  act(() => {
    store.dispatch(uc2Slice.setBusStatus({ emergencyActive: false, available: true }));
  });
  expect(screen.queryByRole("alert")).toBeNull();
  await waitFor(() => expect(store.getState().uc2State.busPower).toBe(0));
  expect(apiUC2ConfigControllerGetBusStatus).toHaveBeenCalledTimes(3);
  expect(screen.queryByRole("alert")).toBeNull();
});

it("asks nothing without a connected board", () => {
  mountBar({ connected: false });
  expect(apiUC2ConfigControllerGetBusStatus).not.toHaveBeenCalled();
  expect(screen.queryByRole("alert")).toBeNull();
});
