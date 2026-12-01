import { useEffect, useRef, useState } from "react";

const TREE_MIN = 15; // % of the File Manager's width
const TREE_MAX = 60;
const DETAILS_MIN = 200; // px at UI size 100 %
const DETAILS_MAX = 0.6; // of the File Manager's width

// Desktop column widths, dragged on the columns' edges: the folder tree in % of
// the File Manager's width, the details pane in px at UI size 100 % (`uiScale`
// scales it like every other fixed size). The drag follows the mouse outside the
// File Manager too.
export const useColumnResize = ({ treeWidth = 20, detailsWidth = 280, uiScale = 1 } = {}) => {
  const containerRef = useRef(null);
  const [treePercent, setTreePercent] = useState(treeWidth);
  const [detailsPx, setDetailsPx] = useState(detailsWidth);
  const [dragging, setDragging] = useState(null); // "tree" | "details" | null

  useEffect(() => {
    if (!dragging) return undefined;

    const handleMouseMove = (e) => {
      const rect = containerRef.current?.getBoundingClientRect();
      if (!rect || rect.width === 0) return;
      e.preventDefault(); // no text selection while dragging
      if (dragging === "tree") {
        const percent = ((e.clientX - rect.left) / rect.width) * 100;
        setTreePercent(Math.min(TREE_MAX, Math.max(TREE_MIN, percent)));
      } else {
        const width = (rect.right - e.clientX) / uiScale;
        const max = (rect.width * DETAILS_MAX) / uiScale;
        setDetailsPx(Math.min(max, Math.max(DETAILS_MIN, width)));
      }
    };
    const handleMouseUp = () => setDragging(null);

    const { cursor } = document.body.style;
    document.body.style.cursor = "col-resize";
    window.addEventListener("mousemove", handleMouseMove);
    window.addEventListener("mouseup", handleMouseUp);
    return () => {
      document.body.style.cursor = cursor;
      window.removeEventListener("mousemove", handleMouseMove);
      window.removeEventListener("mouseup", handleMouseUp);
    };
  }, [dragging, uiScale]);

  return {
    containerRef,
    treeWidth: treePercent, // %
    detailsWidth: detailsPx * uiScale, // px
    dragging,
    startDragging: (column) => (e) => {
      e.preventDefault();
      setDragging(column);
    },
  };
};
