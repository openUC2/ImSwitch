import { useEffect, useRef, useState } from "react";
import {
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogContentText,
  DialogTitle,
} from "@mui/material";
import WarningAmberOutlined from "@mui/icons-material/WarningAmberOutlined";
import { useDetectOutsideClick } from "../../../hooks/useDetectOutsideClick";
import { getFileExtension } from "../../../utils/getFileExtension";
import NameInput from "../../../components/NameInput";
import { useFileNavigation } from "../../../contexts/FileNavigationContext";
import { useLayout } from "../../../contexts/LayoutContext";
import { validateApiCallback } from "../../../utils/validateApiCallback";

const maxNameLength = 220;

const RenameAction = ({ file, onRename, triggerAction }) => {
  const [renameFile, setRenameFile] = useState(file?.name);
  const [renameFileWarning, setRenameFileWarning] = useState(false);
  const [renameErrorMessage, setRenameErrorMessage] = useState("");
  const { currentPathFiles, setCurrentPathFiles } = useFileNavigation();
  const { activeLayout } = useLayout();

  const warningModalRef = useRef(null);
  const outsideClick = useDetectOutsideClick((e) => {
    if (!warningModalRef.current?.contains(e.target)) {
      e.preventDefault();
      e.stopPropagation();
    }
  });

  const handleValidateFolderRename = (e) => {
    e.stopPropagation();
    if (e.key === "Enter") {
      e.preventDefault();
      outsideClick.setIsClicked(true);
      return;
    }

    const invalidCharsRegex = /[\\/:*?"<>|]/;
    if (invalidCharsRegex.test(e.key)) {
      e.preventDefault();
      setRenameErrorMessage(
        "A file name can't contain any of the following characters: \\ / : * ? \" < > |",
      );
    } else {
      setRenameErrorMessage("");
    }
  };

  // Auto hide error message after 7 seconds
  useEffect(() => {
    if (renameErrorMessage) {
      const autoHideError = setTimeout(() => setRenameErrorMessage(""), 7000);
      return () => clearTimeout(autoHideError);
    }
  }, [renameErrorMessage]);

  const stopEditing = () => {
    setCurrentPathFiles((prev) =>
      prev.map((f) => {
        if (f.key === file.key) {
          f.isEditing = false;
        }
        return f;
      }),
    );
    triggerAction.close();
  };

  function handleFileRenaming(isConfirmed) {
    if (renameFile === "" || renameFile === file.name) {
      stopEditing();
      return;
    } else if (currentPathFiles.some((file) => file.name === renameFile)) {
      setRenameErrorMessage(`This destination already contains a folder named '${renameFile}'.`);
      outsideClick.setIsClicked(false);
      return;
    } else if (!file.isDirectory && !isConfirmed) {
      const fileExtension = getFileExtension(file.name);
      const renameFileExtension = getFileExtension(renameFile);
      if (fileExtension !== renameFileExtension) {
        setRenameFileWarning(true);
        return;
      }
    }
    setRenameErrorMessage("");
    validateApiCallback(onRename, "onRename", file, renameFile);
    setCurrentPathFiles((prev) => prev.filter((f) => f.key !== file.key)); // Todo: Should only filter on success API call
    triggerAction.close();
  }

  const focusName = () => {
    outsideClick.ref?.current?.focus();

    if (file.isDirectory) {
      outsideClick.ref?.current?.select();
    } else {
      const fileExtension = getFileExtension(file.name);
      const fileNameLength = file.name.length - fileExtension.length - 1;
      outsideClick.ref?.current?.setSelectionRange(0, fileNameLength);
    }
  };

  useEffect(() => {
    focusName();
  }, []);

  useEffect(() => {
    if (outsideClick.isClicked) {
      handleFileRenaming(false);
    }
    focusName();
  }, [outsideClick.isClicked]);

  return (
    <>
      <NameInput
        inputRef={outsideClick.ref}
        maxLength={maxNameLength}
        value={renameFile}
        onChange={(e) => {
          setRenameFile(e.target.value);
          setRenameErrorMessage("");
        }}
        onKeyDown={handleValidateFolderRename}
        onClick={(e) => e.stopPropagation()}
        error={renameErrorMessage}
        multiline={activeLayout === "grid"}
      />

      <Dialog
        open={renameFileWarning}
        // Escape goes back to the name field
        onClose={(_, reason) => {
          if (reason === "backdropClick") return;
          setRenameFileWarning(false);
          outsideClick.setIsClicked(false);
        }}
        maxWidth="xs"
        PaperProps={{ ref: warningModalRef }}
      >
        <DialogTitle>Rename</DialogTitle>
        <DialogContent sx={{ display: "flex", gap: 2, alignItems: "flex-start" }}>
          <WarningAmberOutlined color="warning" sx={{ fontSize: "2.5rem", flex: "none" }} />
          <DialogContentText>
            If you change a file name extension, the file might become unusable. Are you sure you
            want to change it?
          </DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button
            onClick={() => {
              setRenameFileWarning(false);
              stopEditing();
            }}
          >
            No
          </Button>
          <Button
            variant="contained"
            color="warning"
            onClick={() => {
              setRenameFileWarning(false);
              handleFileRenaming(true);
            }}
          >
            Yes
          </Button>
        </DialogActions>
      </Dialog>
    </>
  );
};

export default RenameAction;
