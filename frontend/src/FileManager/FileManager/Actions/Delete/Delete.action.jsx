import { useEffect, useState } from "react";
import { Button, DialogActions, DialogContent, DialogContentText } from "@mui/material";
import { useSelection } from "../../../contexts/SelectionContext";

const DeleteAction = ({ triggerAction, onDelete }) => {
  const [deleteMsg, setDeleteMsg] = useState("");
  const { selectedFiles, setSelectedFiles } = useSelection();

  useEffect(() => {
    setDeleteMsg(() => {
      if (selectedFiles.length === 1) {
        return `Are you sure you want to delete "${selectedFiles[0].name}"?`;
      } else if (selectedFiles.length > 1) {
        return `Are you sure you want to delete these ${selectedFiles.length} items?`;
      }
    });
  }, []);

  const handleDeleting = () => {
    onDelete(selectedFiles);
    setSelectedFiles([]);
    triggerAction.close();
  };

  return (
    <>
      <DialogContent>
        <DialogContentText sx={{ overflowWrap: "anywhere" }}>{deleteMsg}</DialogContentText>
      </DialogContent>
      <DialogActions>
        <Button onClick={() => triggerAction.close()}>Cancel</Button>
        <Button variant="contained" color="error" onClick={handleDeleting}>
          Delete
        </Button>
      </DialogActions>
    </>
  );
};

export default DeleteAction;
