import { createContext, useContext, useState } from "react";

const LayoutContext = createContext();

// isNarrow: viewport below 900 px (touch layout); isTouch: the primary pointer is a finger.
export const LayoutProvider = ({ children, layout, isNarrow = false, isTouch = false }) => {
  const [activeLayout, setActiveLayout] = useState(() => validateLayout(layout));

  function validateLayout(layout) {
    const acceptedValue = ["list", "grid"];
    return acceptedValue.includes(layout) ? layout : "list"; // Default to "list" instead of "grid"
  }

  return (
    <LayoutContext.Provider value={{ activeLayout, setActiveLayout, isNarrow, isTouch }}>
      {children}
    </LayoutContext.Provider>
  );
};

export const useLayout = () => useContext(LayoutContext);
