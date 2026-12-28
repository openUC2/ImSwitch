import { createSlice } from "@reduxjs/toolkit";

let nextNotificationId = 1;

const initialState = {
  message: "",
  type: "info", // "info", "success", "warning", "error"
  notifications: [],
};

const syncLegacyFields = (state) => {
  const latest = state.notifications[state.notifications.length - 1];
  state.message = latest?.message || "";
  state.type = latest?.type || "info";
};

const notificationSlice = createSlice({
  name: "notification",
  initialState,
  reducers: {
    setNotification: {
      reducer: (state, action) => {
        const { id, message, type, autoHideDuration, persist, limitAxis, limitReason, image, folder } = action.payload;

        if (!message) {
          return;
        }

        state.notifications.push({
          id,
          message,
          type,
          autoHideDuration,
          persist, // stays until it is closed: nobody waits in front of a long scan
          limitAxis, // a refused move: the toast offers the limits of this axis
          limitReason, // ... "objectiveGuard": the lens protection refused it
          image, // a finished scan: the toast offers to open it, {url, fileName}
          folder, // ... or, without one, to show its files (path below the data folder)
        });

        // Keep queue bounded.
        if (state.notifications.length > 30) {
          state.notifications.shift();
        }

        syncLegacyFields(state);
      },
      prepare: (payload = {}) => {
        const message = payload.message || "";
        const type = payload.type || "info";
        return {
          payload: {
            id: nextNotificationId++,
            message,
            type,
            autoHideDuration: payload.autoHideDuration,
            persist: Boolean(payload.persist || payload.image || payload.folder),
            limitAxis: payload.limitAxis,
            limitReason: payload.limitReason,
            image: payload.image,
            folder: payload.folder,
          },
        };
      },
    },
    clearNotification: (state, action) => {
      const notificationId = action.payload;

      if (typeof notificationId === "number") {
        state.notifications = state.notifications.filter(
          (item) => item.id !== notificationId,
        );
      }

      // NOTE: clearNotification() without an ID is intentionally a no-op.
      // Legacy timer-based clear calls would otherwise remove unrelated items
      // from the queue now that multiple notifications can be visible.

      syncLegacyFields(state);
    },
  },
});

export const { setNotification, clearNotification } = notificationSlice.actions;
export const getNotificationState = (state) => state.notification;
export default notificationSlice.reducer;
