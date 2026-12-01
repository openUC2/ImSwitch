import { useEffect, useState } from "react";
import { FaChevronRight } from "react-icons/fa6";
import SubMenu from "./SubMenu";
import "./ContextMenu.scss";

// Distance kept from the screen edges by the narrow-screen menu
const VIEWPORT_MARGIN = 8;

const clampToViewport = (start, size, viewportSize) =>
  Math.max(VIEWPORT_MARGIN, Math.min(start, viewportSize - size - VIEWPORT_MARGIN));

const ContextMenu = ({
  filesViewRef,
  contextMenuRef,
  menuItems,
  visible,
  clickPosition,
  isNarrow = false,
}) => {
  const [left, setLeft] = useState(0);
  const [top, setTop] = useState(0);
  const [activeSubMenuIndex, setActiveSubMenuIndex] = useState(null);

  const contextMenuPosition = () => {
    const { clickX, clickY } = clickPosition;

    const container = filesViewRef.current;
    const containerRect = container.getBoundingClientRect();
    const scrollBarWidth = container.offsetWidth - container.clientWidth;

    // Context menu size
    const contextMenuContainer = contextMenuRef.current.getBoundingClientRect();
    const menuWidth = contextMenuContainer.width;
    const menuHeight = contextMenuContainer.height;

    // Check if there is enough space at the right for the context menu
    const leftToCursor = clickX - containerRect.left;
    const right = containerRect.width - (leftToCursor + scrollBarWidth) > menuWidth;
    const left = !right;

    const topToCursor = clickY - containerRect.top;
    const top = containerRect.height - topToCursor > menuHeight;
    const bottom = !top;

    if (right) {
      setLeft(`${leftToCursor}px`);
    } else if (left) {
      // Location: -width of the context menu from cursor's position i.e. left side
      setLeft(`${leftToCursor - menuWidth}px`);
    }

    if (top) {
      setTop(`${topToCursor + container.scrollTop}px`);
    } else if (bottom) {
      setTop(`${topToCursor + container.scrollTop - menuHeight}px`);
    }
  };

  // Narrow screens: the menu is fixed to the screen and kept inside it, also when the
  // file list is shorter than the menu (it scrolls then).
  const viewportMenuPosition = () => {
    const { clickX, clickY } = clickPosition;
    const { width: menuWidth, height: menuHeight } =
      contextMenuRef.current.getBoundingClientRect();
    const viewportWidth = document.documentElement.clientWidth || window.innerWidth;
    const viewportHeight = window.innerHeight;

    const x = clickX + menuWidth <= viewportWidth - VIEWPORT_MARGIN ? clickX : clickX - menuWidth;
    const y =
      clickY + menuHeight <= viewportHeight - VIEWPORT_MARGIN ? clickY : clickY - menuHeight;
    setLeft(`${clampToViewport(x, menuWidth, viewportWidth)}px`);
    setTop(`${clampToViewport(y, menuHeight, viewportHeight)}px`);
  };

  const handleContextMenu = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const handleMouseOver = (index) => {
    setActiveSubMenuIndex(index);
  };

  useEffect(() => {
    if (visible && contextMenuRef.current) {
      if (isNarrow) {
        viewportMenuPosition();
      } else {
        contextMenuPosition();
      }
    } else {
      setTop(0);
      setLeft(0);
      setActiveSubMenuIndex(null);
    }
  }, [visible]);

  // Narrow screens open a submenu inline (on tap, not on hover: a menu that moves
  // under the pointer would open and close it in turn), which makes the menu taller
  useEffect(() => {
    if (isNarrow && visible && contextMenuRef.current) viewportMenuPosition();
    // Only when the submenu opens or closes; the position is computed from scratch
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeSubMenuIndex]);

  if (visible) {
    return (
      <div
        ref={contextMenuRef}
        onContextMenu={handleContextMenu}
        onClick={(e) => e.stopPropagation()}
        className={`fm-context-menu${isNarrow ? " fm-context-menu-viewport" : ""} ${
          top ? "visible" : "hidden"
        }`}
        style={{
          top: top,
          left: left,
        }}
      >
        <div className="file-context-menu-list">
          <ul>
            {menuItems
              .filter((item) => !item.hidden)
              .map((item, index) => {
                const hasChildren = item.hasOwnProperty("children");
                const activeSubMenu = activeSubMenuIndex === index;
                return (
                  <div key={item.title}>
                    <li
                      onClick={
                        hasChildren && isNarrow
                          ? () => setActiveSubMenuIndex(activeSubMenu ? null : index)
                          : item.onClick
                      }
                      className={`${item.className ?? ""} ${activeSubMenu ? "active" : ""}`}
                      onMouseOver={isNarrow ? undefined : () => handleMouseOver(index)}
                    >
                      {item.icon}
                      <span>{item.title}</span>
                      {hasChildren && (
                        <>
                          <FaChevronRight size={14} className="list-expand-icon" />
                          {activeSubMenu && <SubMenu list={item.children} />}
                        </>
                      )}
                    </li>
                    {item.divider && <div className="divider"></div>}
                  </div>
                );
              })}
          </ul>
        </div>
      </div>
    );
  }
};

export default ContextMenu;
