import { InputBase, Tooltip } from "@mui/material";

// The inline name field of "New folder" and "Rename". `error` is shown under it
// (above it when there is no room) until the name changes.
const NameInput = ({
  inputRef,
  value,
  onChange,
  onKeyDown,
  onClick,
  error = "",
  multiline = false,
  maxLength,
}) => (
  <Tooltip
    open={!!error}
    title={error}
    placement="bottom-start"
    arrow
    disableFocusListener
    disableHoverListener
    disableTouchListener
    slotProps={{
      tooltip: {
        sx: { bgcolor: "error.main", color: "error.contrastText", typography: "body2" },
      },
      arrow: { sx: { color: "error.main" } },
    }}
  >
    <InputBase
      inputRef={inputRef}
      value={value}
      onChange={onChange}
      onKeyDown={onKeyDown}
      onClick={onClick}
      multiline={multiline}
      maxRows={multiline ? 3 : undefined}
      fullWidth
      inputProps={{ maxLength, spellCheck: false, "aria-label": "Name" }}
      sx={{
        fontSize: "inherit",
        px: 0.75,
        py: 0.25,
        border: 1,
        borderColor: error ? "error.main" : "primary.main",
        borderRadius: 1,
        bgcolor: "background.paper",
        "& .MuiInputBase-input": {
          p: 0,
          textAlign: multiline ? "center" : "left",
        },
      }}
    />
  </Tooltip>
);

export default NameInput;
