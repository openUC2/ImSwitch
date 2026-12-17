import { useState } from "react";
import {
  Alert,
  Button,
  Checkbox,
  DialogActions,
  DialogContent,
  FormControlLabel,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import {
  apiGetDropboxLink,
  apiSetUploadTarget,
} from "../../../../backendapi/apiStorageControllerUpload";

export const KINDS = {
  folder: {
    label: "Disk or mounted share",
    hint: "A folder the microscope's computer sees: a USB disk, or a network share that is mounted there.",
  },
  webdav: {
    label: "NAS or cloud with WebDAV",
    hint: "Synology, QNAP, Nextcloud, ownCloud: switch WebDAV on there. The address often ends in the shared folder.",
  },
  dropbox: {
    label: "Dropbox",
    hint: "Needs the key of a Dropbox app (dropbox.com/developers/apps, with the rights to read and write files and to read the account). Dropbox then asks you and shows a code; ImSwitch never sees your password.",
  },
};

// Add or change a place to copy to. The server tries it before it is kept.
const TargetForm = ({ target, onSaved, onCancel }) => {
  const isNew = !target.name;
  const [form, setForm] = useState({ kind: "webdav", verify: true, ...target });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));
  const field = (key, label, props) => (
    <TextField
      key={key}
      size="small"
      label={label}
      value={form[key] ?? ""}
      onChange={set(key)}
      autoComplete="off"
      {...props}
    />
  );
  const run = async (action) => {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (e) {
      const detail = e?.response?.data?.detail;
      setError(typeof detail === "string" ? detail : e?.message || String(e));
    } finally {
      setBusy(false);
    }
  };

  const save = () =>
    run(async () => {
      const name = (form.name || "").trim();
      onSaved(await apiSetUploadTarget({ ...form, name }), name);
    });

  const askDropbox = () =>
    run(async () => {
      const { url, code_verifier } = await apiGetDropboxLink(form.app_key.trim());
      setForm((f) => ({ ...f, code_verifier }));
      window.open(url, "_blank", "noopener");
    });

  const ready =
    form.name?.trim() &&
    { folder: form.path, webdav: form.url, dropbox: form.app_key && (!isNew || form.code) }[form.kind];

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        save();
      }}
    >
      <DialogContent sx={{ pt: 1 }}>
        <Stack spacing={2}>
          {field("kind", "Kind", {
            select: true,
            disabled: !isNew,
            children: Object.entries(KINDS).map(([kind, { label }]) => (
              <MenuItem key={kind} value={kind}>
                {label}
              </MenuItem>
            )),
          })}
          <Typography variant="body2" color="text.secondary">
            {KINDS[form.kind].hint}
          </Typography>
          {field("name", "Name", { disabled: !isNew, placeholder: "Lab NAS" })}
          {form.kind === "folder" && field("path", "Folder", { placeholder: "/media/usb/recordings" })}
          {form.kind === "webdav" && (
            <>
              {field("url", "Address", { placeholder: "https://nas.local:5006/microscope" })}
              {field("user", "User")}
              {field("password", "Password", {
                type: "password",
                autoComplete: "new-password",
                helperText: isNew
                  ? "Kept on the microscope, in its config folder, not in the setup file."
                  : "Leave it empty to keep the one that is stored.",
              })}
              <FormControlLabel
                control={
                  <Checkbox
                    size="small"
                    checked={form.verify !== false}
                    onChange={(e) => setForm((f) => ({ ...f, verify: e.target.checked }))}
                  />
                }
                label="Check the server's certificate (off only for a NAS in your own network)"
              />
            </>
          )}
          {form.kind === "dropbox" && (
            <>
              {field("app_key", "App key")}
              {field("folder", "Folder", { placeholder: "Microscope" })}
              <Button variant="outlined" disabled={busy || !form.app_key?.trim()} onClick={askDropbox}>
                1. Allow it in Dropbox
              </Button>
              {field("code", "2. Code that Dropbox shows", { disabled: !form.code_verifier })}
            </>
          )}
          {error && <Alert severity="error">{error}</Alert>}
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onCancel}>Back</Button>
        <Button type="submit" variant="contained" disabled={busy || !ready}>
          {busy ? "Trying…" : "Save"}
        </Button>
      </DialogActions>
    </form>
  );
};

export default TargetForm;
