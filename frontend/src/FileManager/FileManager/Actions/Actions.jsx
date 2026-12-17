import { Box, Dialog, DialogTitle, IconButton } from "@mui/material";
import CloseIcon from "@mui/icons-material/Close";
import DeleteAction from "./Delete/Delete.action";
import CopyToAction from "./CopyTo/CopyTo.action";
import UploadFileAction from "./UploadFile/UploadFile.action";
import PreviewFileAction from "./PreviewFile/PreviewFile.action";
import ImagePreviewAction from "./ImagePreview/ImagePreview.action";
import { useSelection } from "../../contexts/SelectionContext";
import { useLayout } from "../../contexts/LayoutContext";
import { useShortcutHandler } from "../../hooks/useShortcutHandler";

// The actions that open a dialog (new folder and rename are edited in the list)
const Actions = ({
  fileUploadConfig,
  onFileUploading,
  onFileUploaded,
  onDelete,
  onRefresh,
  maxFileSize,
  filePreviewPath,
  acceptedFileTypes,
  triggerAction,
  onOpenWithVizarr,
  onOpenInNapari,
}) => {
  const { selectedFiles } = useSelection();
  const { isPhone } = useLayout();

  // Triggers all the keyboard shortcuts based actions
  useShortcutHandler(triggerAction, onRefresh);

  const actionTypes = {
    uploadFile: {
      title: "Upload",
      component: (
        <UploadFileAction
          fileUploadConfig={fileUploadConfig}
          maxFileSize={maxFileSize}
          acceptedFileTypes={acceptedFileTypes}
          onFileUploading={onFileUploading}
          onFileUploaded={onFileUploaded}
        />
      ),
      maxWidth: "sm",
    },
    delete: {
      title: "Delete",
      component: <DeleteAction triggerAction={triggerAction} onDelete={onDelete} />,
      maxWidth: "xs",
    },
    copyTo: {
      title: "Copy to",
      component: <CopyToAction triggerAction={triggerAction} />,
      maxWidth: "sm",
    },
    previewFile: {
      title: selectedFiles[0]?.name ?? "Preview",
      component: <PreviewFileAction filePreviewPath={filePreviewPath} />,
      maxWidth: "md",
      preview: true, // full screen on phones
    },
    imagePreview: {
      title: selectedFiles[0]?.name ?? "Image Preview",
      component: (
        <ImagePreviewAction
          onOpenWithVizarr={onOpenWithVizarr}
          onOpenInNapari={onOpenInNapari}
          triggerAction={triggerAction}
        />
      ),
      maxWidth: "lg",
      preview: true,
    },
  };

  const activeAction = triggerAction.isActive && actionTypes[triggerAction.actionType];
  if (!activeAction) return null;

  return (
    <Dialog
      open
      // Escape and the close button close it; a click beside it does not (an
      // upload in progress would lose its list)
      onClose={(_, reason) => reason !== "backdropClick" && triggerAction.close()}
      maxWidth={activeAction.maxWidth}
      fullWidth
      fullScreen={isPhone && !!activeAction.preview}
    >
      <DialogTitle sx={{ display: "flex", alignItems: "center", gap: 1, py: 1, pr: 1 }}>
        <Box
          component="span"
          title={activeAction.title}
          sx={{ flex: 1, minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
        >
          {activeAction.title}
        </Box>
        <IconButton size="small" aria-label="Close" onClick={() => triggerAction.close()}>
          <CloseIcon fontSize="small" />
        </IconButton>
      </DialogTitle>
      {activeAction.component}
    </Dialog>
  );
};

export default Actions;
