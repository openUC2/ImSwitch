import { render, screen } from "@testing-library/react";
import { Table, TableBody, TableCell, TableRow } from "@mui/material";
import { ThemeProvider } from "@mui/material/styles";
import { makeAppTheme, UI_SCALES } from "./appTheme";
import { darkTheme, lightTheme } from "./index";
import reducer, { setUiScale } from "../state/slices/UIPreferencesSlice";

describe("UI size", () => {
  test("100 % is the theme as designed", () => {
    expect(makeAppTheme({ dark: true, uiScale: 1 })).toBe(darkTheme);
    expect(makeAppTheme({ dark: false })).toBe(lightTheme);
    expect(UI_SCALES).toEqual([0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25]);
  });

  test("80 % scales the spacing and the pixel sizes MUI hard-codes", () => {
    const t = makeAppTheme({ dark: true, uiScale: 0.8 });
    expect(t.uiScale).toBe(0.8);
    expect(t.palette.mode).toBe("dark");
    expect(parseFloat(t.spacing(2))).toBeCloseTo(11.2);
    const button = t.components.MuiButton.styleOverrides.root;
    expect(button.padding).toBe("4.8px 11.2px");
    expect(t.components.MuiButton.styleOverrides.iconSizeSmall["& > *:nth-of-type(1)"].fontSize)
      .toBeCloseTo(14.4); // a button's icon: 18 px at 100 %
    // rem sizes follow the root font size, which the app scales instead
    expect(button.fontSize).toBe("0.8rem");
    // the dark theme's larger slider thumb keeps its proportion
    expect(t.components.MuiSlider.styleOverrides.thumb.width).toBeCloseTo(19.2);
    expect(makeAppTheme({ dark: false, uiScale: 0.8 }).components.MuiSlider.styleOverrides.thumb.width)
      .toBeCloseTo(16);
  });

  test("labels sit where the scaled inputs put them", () => {
    const label = makeAppTheme({ dark: false, uiScale: 0.8 }).components.MuiInputLabel.styleOverrides.root;
    expect(label({ ownerState: { variant: "outlined", size: "small", shrink: false } }).transform).toBe(
      "translate(11.2px, 7.2px) scale(1)",
    );
    expect(label({ ownerState: { variant: "outlined", shrink: true } }).transform).toBe(
      "translate(11.2px, -7.2px) scale(0.75)",
    );
    expect(label({ ownerState: { variant: "standard", formControl: false } })).toEqual({});
  });

  test("a switch keeps its thumb inside the track", () => {
    const sw = makeAppTheme({ dark: true, uiScale: 1.25 }).components.MuiSwitch.styleOverrides;
    expect(sw.switchBase["&.Mui-checked"].transform).toBe("translateX(25px)");
    const small = sw.root({ ownerState: { size: "small" } });
    expect(small.width).toBeCloseTo(50);
    expect(small["& .MuiSwitch-switchBase"]["&.Mui-checked"].transform).toBe("translateX(20px)");
  });

  test("table cells without padding keep none at any size", () => {
    const cell = (padding) => {
      render(
        <ThemeProvider theme={makeAppTheme({ dark: true, uiScale: 0.8 })}>
          <Table size="small">
            <TableBody>
              <TableRow>
                <TableCell padding={padding}>{padding}</TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </ThemeProvider>,
      );
      return screen.getByText(padding);
    };
    expect(cell("none")).toHaveStyle({ padding: "0px" });
    expect(cell("checkbox")).toHaveStyle({ padding: "0px 9.6px 0px 12.8px", width: "19.2px" });
    expect(cell("normal")).toHaveStyle({ padding: "4.8px 12.8px" });
  });

  test("themes are made once per combination", () => {
    const a = makeAppTheme({ dark: true, uiScale: 0.9, touch: true });
    expect(makeAppTheme({ dark: true, uiScale: 0.9, touch: true })).toBe(a);
    expect(a.components.MuiButton.styleOverrides.root.minHeight).toBe(40); // touch on top
  });

  test("the preference keeps sensible sizes only", () => {
    let s = reducer(undefined, { type: "init" });
    expect(s.uiScale).toBe(1);
    s = reducer(s, setUiScale(0.8));
    expect(s.uiScale).toBe(0.8);
    s = reducer(s, setUiScale(5));
    expect(s.uiScale).toBe(0.8);
    s = reducer(s, setUiScale("x"));
    expect(s.uiScale).toBe(0.8);
    s = reducer(s, setUiScale(0.5));
    expect(s.uiScale).toBe(0.5);
    s = reducer(s, setUiScale(0.4));
    expect(s.uiScale).toBe(0.5);
  });
});
