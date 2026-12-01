import { useTheme } from "@mui/material/styles";

// The app's UI size (Settings menu → UI size) for the File Manager's few fixed
// pixel sizes: everything else is rem, theme spacing or MUI's own (scaled) sizes.
export const useUiScale = () => useTheme().uiScale ?? 1;
