import { useEffect, useState } from "react";

// Below 900 px the File Manager uses its narrow (touch) layout: folder tree as a
// drawer, details as a sheet, a "more" button on every row. Keep in sync with
// $fm-narrow-max in styles/_variables.scss.
export const NARROW_SCREEN_QUERY = "(max-width: 899.98px)";

// A finger is the primary pointer (phone, tablet): there is no right click, so
// the rows get their "more" button at any width.
export const COARSE_POINTER_QUERY = "(pointer: coarse)";

const canMatchMedia = () =>
  typeof window !== "undefined" && typeof window.matchMedia === "function";

const getMatches = (query) => canMatchMedia() && window.matchMedia(query).matches;

// True while the media query matches; follows resizes and rotation.
export const useMediaQuery = (query) => {
  const [matches, setMatches] = useState(() => getMatches(query));

  useEffect(() => {
    if (!canMatchMedia()) return undefined;
    const mediaQueryList = window.matchMedia(query);
    const update = () => setMatches(mediaQueryList.matches);
    update();
    if (mediaQueryList.addEventListener) {
      mediaQueryList.addEventListener("change", update);
      return () => mediaQueryList.removeEventListener("change", update);
    }
    // Safari < 14
    mediaQueryList.addListener(update);
    return () => mediaQueryList.removeListener(update);
  }, [query]);

  return matches;
};
