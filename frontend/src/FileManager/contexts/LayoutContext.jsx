import { createContext, useContext, useState } from "react";

const LayoutContext = createContext();

// isNarrow: viewport below 900 px (touch layout); isPhone: below 600 px;
// isTouch: the primary pointer is a finger.
export const LayoutProvider = ({
  children,
  layout,
  isNarrow = false,
  isPhone = false,
  isTouch = false,
}) => {
  const [activeLayout, setActiveLayout] = useState(() => validateLayout(layout));

  function validateLayout(layout) {
    const acceptedValue = ["list", "grid"];
    return acceptedValue.includes(layout) ? layout : "list"; // Default to "list" instead of "grid"
  }

  return (
    <LayoutContext.Provider
      value={{ activeLayout, setActiveLayout, isNarrow, isPhone, isTouch }}
    >
      {children}
    </LayoutContext.Provider>
  );
};

export const useLayout = () => useContext(LayoutContext);
