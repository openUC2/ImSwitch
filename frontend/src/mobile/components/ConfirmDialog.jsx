// Touch-friendly confirmation dialog: two equal thumb-sized buttons.
import {
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogContentText,
  DialogTitle,
} from "@mui/material";
import WarningAmberRoundedIcon from "@mui/icons-material/WarningAmberRounded";
import { useT } from "../../i18n";

const ConfirmDialog = ({
  open,
  title,
  text,
  confirmLabel,
  danger = false,
  onCancel,
  onConfirm,
  children,
}) => {
  const t = useT();
  return (
    <Dialog open={open} onClose={onCancel} fullWidth maxWidth="xs">
      <DialogTitle sx={{ display: "flex", alignItems: "center", gap: 1 }}>
        {danger && <WarningAmberRoundedIcon color="warning" />}
        {title}
      </DialogTitle>
      <DialogContent>
        <DialogContentText>{text}</DialogContentText>
        {children}
      </DialogContent>
      <DialogActions>
        <Button size="large" onClick={onCancel} sx={{ flex: 1 }}>
          {t("Cancel")}
        </Button>
        <Button
          size="large"
          variant="contained"
          color={danger ? "error" : "primary"}
          onClick={onConfirm}
          sx={{ flex: 1 }}
        >
          {confirmLabel || t("Confirm")}
        </Button>
      </DialogActions>
    </Dialog>
  );
};

export default ConfirmDialog;
