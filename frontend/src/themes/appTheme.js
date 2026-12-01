import { createTheme } from "@mui/material/styles";
import { deepmerge } from "@mui/utils";
import { darkTheme, darkThemeOptions } from "./darkTheme";
import { lightTheme, lightThemeOptions } from "./lightTheme";
import { withTouchOverrides } from "./touchTheme";

/**
 * The app theme at a UI size (Settings menu → UI size).
 *
 * The size scales the interface like the browser's own zoom, but without
 * zooming: the root font size scales everything given in rem (text, icons),
 * the spacing unit scales every margin and padding taken from the theme, and
 * the pixel sizes MUI hard-codes (button and input padding, toolbar, tab and
 * switch heights) are scaled here. Canvases keep measuring themselves in CSS
 * pixels, so maps and image overlays stay where they are — a CSS `zoom` on
 * the page would shift every click on them by the zoom factor.
 *
 * `theme.uiScale` carries the size for the app's own fixed sizes (top bar,
 * drawer).
 */
export const UI_SCALES = [0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25];

const px = (v) => `${Math.round(v * 100) / 100}px`;

// Transform of an input label (MUI v5 InputLabel) for one state, scaled.
function labelTransform({ variant, size, shrink, formControl }, s) {
  const small = size === "small";
  let t;
  if (variant === "outlined") t = shrink ? [14, -9, 0.75] : small ? [14, 9, 1] : [14, 16, 1];
  else if (variant === "filled")
    t = shrink ? (small ? [12, 4, 0.75] : [12, 7, 0.75]) : small ? [12, 13, 1] : [12, 16, 1];
  else if (formControl) t = shrink ? [0, -1.5, 0.75] : small ? [0, 17, 1] : [0, 20, 1];
  else return {};
  return { transform: `translate(${px(t[0] * s)}, ${px(t[1] * s)}) scale(${t[2]})` };
}

/** Theme options for UI size ``s``: the pixel sizes the root font size does not reach. */
export function scaledOptions(options, s) {
  const slider = options.components?.MuiSlider?.styleOverrides || {};
  const rail = slider.root?.height ?? 4;
  const thumb = slider.thumb?.width ?? 20;
  return deepmerge(options, {
    uiScale: s,
    spacing: 7 * s,
    components: {
      MuiButton: {
        styleOverrides: {
          root: { padding: `${px(6 * s)} ${px(14 * s)}`, minWidth: 64 * s },
          // A button's start / end icon
          iconSizeSmall: { "& > *:nth-of-type(1)": { fontSize: 18 * s } },
          iconSizeMedium: { "& > *:nth-of-type(1)": { fontSize: 20 * s } },
          iconSizeLarge: { "& > *:nth-of-type(1)": { fontSize: 22 * s } },
        },
      },
      MuiIconButton: {
        styleOverrides: {
          root: { padding: 8 * s },
          sizeSmall: { padding: 5 * s },
          sizeLarge: { padding: 12 * s },
        },
      },
      MuiToggleButton: {
        styleOverrides: {
          root: { padding: 11 * s },
          sizeSmall: { padding: 7 * s },
          sizeLarge: { padding: 15 * s },
        },
      },
      MuiOutlinedInput: {
        styleOverrides: {
          input: { padding: `${px(16.5 * s)} ${px(14 * s)}` },
          inputSizeSmall: { padding: `${px(8.5 * s)} ${px(14 * s)}` },
        },
      },
      MuiFilledInput: {
        styleOverrides: {
          input: { padding: `${px(25 * s)} ${px(12 * s)} ${px(8 * s)}` },
          inputSizeSmall: { padding: `${px(21 * s)} ${px(12 * s)} ${px(4 * s)}` },
        },
      },
      MuiInput: {
        styleOverrides: { root: { "label + &": { marginTop: 16 * s } } },
      },
      MuiInputLabel: {
        styleOverrides: { root: ({ ownerState }) => labelTransform(ownerState, s) },
      },
      MuiFormHelperText: {
        styleOverrides: {
          root: ({ ownerState }) => ({
            marginTop: (ownerState.size === "small" ? 4 : 3) * s,
            ...(ownerState.contained && { marginLeft: 14 * s, marginRight: 14 * s }),
          }),
        },
      },
      MuiToolbar: {
        styleOverrides: {
          gutters: { paddingLeft: 16 * s, paddingRight: 16 * s, "@media (min-width:600px)": { paddingLeft: 24 * s, paddingRight: 24 * s } },
          regular: { minHeight: 56 * s, "@media (min-width:600px)": { minHeight: 64 * s } },
          dense: { minHeight: 48 * s },
        },
      },
      MuiTabs: {
        styleOverrides: { root: { minHeight: 48 * s }, scrollButtons: { width: 40 * s } },
      },
      MuiTab: {
        styleOverrides: {
          root: { minHeight: 42 * s, minWidth: 90 * s, padding: `${px(12 * s)} ${px(16 * s)}` },
        },
      },
      MuiMenuItem: {
        styleOverrides: {
          root: { paddingTop: 6 * s, paddingBottom: 6 * s, "& .MuiListItemIcon-root": { minWidth: 36 * s } },
          gutters: { paddingLeft: 16 * s, paddingRight: 16 * s },
          dense: { minHeight: 32 * s, paddingTop: 4 * s, paddingBottom: 4 * s },
        },
      },
      MuiListItemButton: {
        styleOverrides: {
          root: { paddingTop: 8 * s, paddingBottom: 8 * s },
          gutters: { paddingLeft: 16 * s, paddingRight: 16 * s },
          dense: { paddingTop: 4 * s, paddingBottom: 4 * s },
        },
      },
      MuiListItem: {
        styleOverrides: {
          padding: { paddingTop: 8 * s, paddingBottom: 8 * s },
          dense: { paddingTop: 4 * s, paddingBottom: 4 * s },
          gutters: { paddingLeft: 16 * s, paddingRight: 16 * s },
        },
      },
      MuiListItemIcon: { styleOverrides: { root: { minWidth: 56 * s } } },
      MuiListSubheader: {
        styleOverrides: {
          root: { lineHeight: px(48 * s) },
          gutters: { paddingLeft: 16 * s, paddingRight: 16 * s },
        },
      },
      MuiChip: {
        styleOverrides: {
          root: { height: 32 * s },
          sizeSmall: { height: 24 * s },
          label: { paddingLeft: 12 * s, paddingRight: 12 * s },
          labelSmall: { paddingLeft: 8 * s, paddingRight: 8 * s },
        },
      },
      MuiCard: { styleOverrides: { root: { padding: px(14 * s) } } },
      MuiCardContent: {
        styleOverrides: { root: { padding: 16 * s, "&:last-child": { paddingBottom: 24 * s } } },
      },
      MuiCardHeader: { styleOverrides: { root: { padding: 16 * s } } },
      MuiCardActions: { styleOverrides: { root: { padding: 8 * s } } },
      MuiDialogTitle: { styleOverrides: { root: { padding: `${px(16 * s)} ${px(24 * s)}` } } },
      MuiDialogContent: { styleOverrides: { root: { padding: `${px(20 * s)} ${px(24 * s)}` } } },
      MuiDialogActions: { styleOverrides: { root: { padding: 8 * s } } },
      MuiTableCell: {
        styleOverrides: {
          root: { padding: 16 * s },
          sizeSmall: {
            padding: `${px(6 * s)} ${px(16 * s)}`,
            "&.MuiTableCell-paddingCheckbox": {
              width: px(24 * s),
              padding: `0 ${px(12 * s)} 0 ${px(16 * s)}`,
            },
          },
          // MUI applies these after root and sizeSmall: padding="checkbox" / "none" stay
          paddingCheckbox: { width: px(48 * s), padding: `0 0 0 ${px(4 * s)}` },
          paddingNone: { padding: 0 },
        },
      },
      MuiSwitch: {
        styleOverrides: {
          root: ({ ownerState }) =>
            ownerState.size === "small"
              ? {
                  width: 40 * s,
                  height: 24 * s,
                  padding: 7 * s,
                  "& .MuiSwitch-thumb": { width: 16 * s, height: 16 * s },
                  "& .MuiSwitch-switchBase": {
                    padding: 4 * s,
                    "&.Mui-checked": { transform: `translateX(${px(16 * s)})` },
                  },
                }
              : { width: 58 * s, height: 38 * s, padding: 12 * s },
          switchBase: {
            padding: 9 * s,
            "&.Mui-checked": { transform: `translateX(${px(20 * s)})` },
          },
          thumb: { width: 20 * s, height: 20 * s },
          track: { borderRadius: 7 * s },
        },
      },
      MuiCheckbox: { styleOverrides: { root: { padding: 9 * s } } },
      MuiRadio: { styleOverrides: { root: { padding: 9 * s } } },
      MuiSlider: {
        styleOverrides: {
          root: ({ ownerState }) => {
            const small = ownerState.size === "small";
            const h = (small ? 2 : rail) * s;
            const along = ownerState.orientation === "vertical";
            return {
              ...(along ? { width: h, padding: `0 ${px(13 * s)}` } : { height: h, padding: `${px(13 * s)} 0` }),
              ...(small && { "& .MuiSlider-thumb": { width: 12 * s, height: 12 * s } }),
            };
          },
          thumb: { width: thumb * s, height: thumb * s },
        },
      },
      MuiAccordionSummary: {
        styleOverrides: {
          root: { minHeight: 48 * s, padding: `0 ${px(16 * s)}`, "&.Mui-expanded": { minHeight: 64 * s } },
          content: { margin: `${px(12 * s)} 0`, "&.Mui-expanded": { margin: `${px(20 * s)} 0` } },
        },
      },
      MuiAccordionDetails: {
        styleOverrides: { root: { padding: `${px(8 * s)} ${px(16 * s)} ${px(16 * s)}` } },
      },
      MuiTooltip: { styleOverrides: { tooltip: { padding: `${px(4 * s)} ${px(8 * s)}` } } },
      MuiAlert: {
        styleOverrides: {
          root: { padding: `${px(6 * s)} ${px(16 * s)}` },
          icon: { padding: `${px(7 * s)} 0`, marginRight: 12 * s },
          message: { padding: `${px(8 * s)} 0` },
        },
      },
      MuiFab: {
        styleOverrides: {
          root: { width: 56 * s, height: 56 * s, minHeight: 36 * s },
          sizeSmall: { width: 40 * s, height: 40 * s },
          sizeMedium: { width: 48 * s, height: 48 * s },
        },
      },
      MuiAvatar: { styleOverrides: { root: { width: 40 * s, height: 40 * s } } },
      MuiBadge: {
        styleOverrides: {
          badge: { height: 20 * s, minWidth: 20 * s, padding: `0 ${px(6 * s)}`, borderRadius: 10 * s },
          dot: { height: 8 * s, minWidth: 8 * s, padding: 0, borderRadius: 4 * s },
        },
      },
    },
  });
}

const cache = new Map();

/** The theme for dark/light, a UI size and the touch UI (memoised). Size 1 is
 * the unchanged light or dark theme. */
export function makeAppTheme({ dark = true, uiScale = 1, touch = false } = {}) {
  const s = Number(uiScale) > 0 ? Number(uiScale) : 1;
  const key = `${dark ? "d" : "l"}:${s}:${touch ? 1 : 0}`;
  if (!cache.has(key)) {
    let theme;
    if (s === 1) theme = dark ? darkTheme : lightTheme;
    else theme = createTheme(scaledOptions(dark ? darkThemeOptions : lightThemeOptions, s));
    cache.set(key, touch ? withTouchOverrides(theme) : theme);
  }
  return cache.get(key);
}
