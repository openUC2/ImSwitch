import {
  Divider,
  ListItemIcon,
  ListItemText,
  ListSubheader,
  Menu,
  MenuItem,
} from "@mui/material";
import CheckIcon from "@mui/icons-material/Check";

// The right-click menu of the file list, also opened by a row's "more" button.
// It opens at `position` (screen coordinates; `alignRight` puts its right edge
// there) and MUI keeps it inside the screen. Items: { title, icon, onClick,
// hidden, disabled, divider, children: [{ title, icon, onClick, selected }] };
// children are listed under their item's title, the selected one checked.
const ContextMenu = ({ items, open, onClose, position, isNarrow = false }) => {
  const entries = [];
  items
    .filter((item) => !item.hidden)
    .forEach((item) => {
      if (item.children) {
        entries.push(
          <ListSubheader
            key={item.title}
            disableSticky
            sx={{ lineHeight: 2, bgcolor: "transparent" }}
          >
            {item.title}
          </ListSubheader>,
        );
        item.children.forEach((child) =>
          entries.push(
            <MenuItem
              key={`${item.title}/${child.title}`}
              role="menuitemradio"
              aria-checked={!!child.selected}
              onClick={child.onClick}
            >
              <ListItemIcon>{child.icon}</ListItemIcon>
              <ListItemText>{child.title}</ListItemText>
              {child.selected && (
                <CheckIcon fontSize="small" sx={{ ml: 2, color: "text.secondary" }} />
              )}
            </MenuItem>,
          ),
        );
      } else {
        entries.push(
          <MenuItem key={item.title} disabled={!!item.disabled} onClick={item.onClick}>
            <ListItemIcon>{item.icon}</ListItemIcon>
            <ListItemText>{item.title}</ListItemText>
          </MenuItem>,
        );
      }
      if (item.divider) entries.push(<Divider key={`${item.title}-divider`} />);
    });
  // No divider at the end of the menu
  if (entries.at(-1)?.type === Divider) entries.pop();

  return (
    <Menu
      open={open}
      onClose={onClose}
      anchorReference="anchorPosition"
      anchorPosition={{ top: position.clickY, left: position.clickX }}
      transformOrigin={{ vertical: "top", horizontal: position.alignRight ? "right" : "left" }}
      PaperProps={{ className: "fm-context-menu" }}
      // Touch-sized rows on narrow screens, compact ones under a mouse
      MenuListProps={{ dense: !isNarrow }}
      // The menu is a child of the file list in React: its clicks must not reach
      // the list (a click there clears the selection the menu acts on), and a
      // right click outside it just closes it.
      onClick={(e) => e.stopPropagation()}
      onContextMenu={(e) => {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }}
    >
      {entries}
    </Menu>
  );
};

export default ContextMenu;
