import ContentCopyOutlined from "@mui/icons-material/ContentCopyOutlined";
import ContentCutOutlined from "@mui/icons-material/ContentCutOutlined";
import ContentPasteOutlined from "@mui/icons-material/ContentPasteOutlined";
import CreateNewFolderOutlined from "@mui/icons-material/CreateNewFolderOutlined";
import DeleteOutlined from "@mui/icons-material/DeleteOutlined";
import DriveFileMoveOutlined from "@mui/icons-material/DriveFileMoveOutlined";
import DriveFileRenameOutlineOutlined from "@mui/icons-material/DriveFileRenameOutlineOutlined";
import FileDownloadOutlined from "@mui/icons-material/FileDownloadOutlined";
import FileUploadOutlined from "@mui/icons-material/FileUploadOutlined";
import FolderOpenOutlined from "@mui/icons-material/FolderOpenOutlined";
import GridViewOutlined from "@mui/icons-material/GridViewOutlined";
import InsertDriveFileOutlined from "@mui/icons-material/InsertDriveFileOutlined";
import OpenWithOutlined from "@mui/icons-material/OpenWithOutlined";
import RefreshOutlined from "@mui/icons-material/RefreshOutlined";
import SelectAllOutlined from "@mui/icons-material/SelectAllOutlined";
import TerminalOutlined from "@mui/icons-material/TerminalOutlined";
import ViewInArOutlined from "@mui/icons-material/ViewInArOutlined";
import ViewListOutlined from "@mui/icons-material/ViewListOutlined";
import { useClipBoard } from "../../contexts/ClipboardContext";
import { useEffect, useState } from "react";
import { useSelection } from "../../contexts/SelectionContext";
import { useLayout } from "../../contexts/LayoutContext";
import { useFileNavigation } from "../../contexts/FileNavigationContext";
import { duplicateNameHandler } from "../../utils/duplicateNameHandler";
import { validateApiCallback } from "../../utils/validateApiCallback";
import { getFileExtension } from "../../utils/getFileExtension";

// Image extensions supported by ImJoy
const imjoyImageExtensions = ["jpg", "jpeg", "png", "gif", "tif", "tiff", "bmp"];

// Helper function to check if a file can be opened with ImJoy
const canOpenWithImJoy = (file) => {
  if (!file || file.isDirectory) return false;
  const extension = getFileExtension(file.name)?.toLowerCase();
  return imjoyImageExtensions.includes(extension);
};

// The dataset viewer opens OME-Zarr folders and, through the server, TIFF files
const canOpenWithVizarr = (file) => /\.(zarr|tiff?)$/i.test(file?.name || "");

const useFileList = (onRefresh, enableFilePreview, triggerAction, onFileOpen, onOpenWithVizarr, onOpenInNapari) => {
  const [selectedFileIndexes, setSelectedFileIndexes] = useState([]);
  const [visible, setVisible] = useState(false);
  const [isSelectionCtx, setIsSelectionCtx] = useState(false);
  const [clickPosition, setClickPosition] = useState({ clickX: 0, clickY: 0, alignRight: false });
  const [lastSelectedFile, setLastSelectedFile] = useState(null);

  const { clipBoard, setClipBoard, handleCutCopy, handlePasting } = useClipBoard();
  const { selectedFiles, setSelectedFiles, handleDownload } = useSelection();
  const { currentPath, setCurrentPath, currentPathFiles, setCurrentPathFiles } =
    useFileNavigation();
  const { activeLayout, setActiveLayout } = useLayout();

  // Context Menu
  const handleFileOpen = () => {
    if (lastSelectedFile.isDirectory) {
      setCurrentPath(lastSelectedFile.path);
      setSelectedFileIndexes([]);
      setSelectedFiles([]);
    } else if (lastSelectedFile.isImage) {
      triggerAction.show("imagePreview");
    } else {
      enableFilePreview && triggerAction.show("previewFile");
    }
    setVisible(false);
  };

  const handleOpenWithImJoy = () => {
    if (lastSelectedFile && !lastSelectedFile.isDirectory && onFileOpen) {
      onFileOpen(lastSelectedFile);
    }
    setVisible(false);
  };

  // Handler for opening OME-Zarr files with integrated Vizarr viewer
  const handleOpenWithVizarr = () => {
    if (lastSelectedFile && canOpenWithVizarr(lastSelectedFile) && onOpenWithVizarr) {
      onOpenWithVizarr(lastSelectedFile);
    }
    setVisible(false);
  };

  // Handler for copying a `napari --plugin openuc2-processor <url>` command
  const handleOpenInNapari = () => {
    if (lastSelectedFile && onOpenInNapari) {
      onOpenInNapari(lastSelectedFile);
    }
    setVisible(false);
  };

  const handleMoveOrCopyItems = (isMoving) => {
    handleCutCopy(isMoving);
    setVisible(false);
  };

  const handleFilePasting = () => {
    handlePasting(lastSelectedFile);
    setVisible(false);
  };

  const handleRenaming = () => {
    setVisible(false);
    triggerAction.show("rename");
  };

  const handleDownloadItems = () => {
    handleDownload();
    setVisible(false);
  };

  const handleDelete = () => {
    setVisible(false);
    triggerAction.show("delete");
  };

  const handleRefresh = () => {
    setVisible(false);
    validateApiCallback(onRefresh, "onRefresh");
    setClipBoard(null);
  };

  const handleCreateNewFolder = () => {
    triggerAction.show("createFolder");
    setVisible(false);
  };

  const handleUpload = () => {
    setVisible(false);
    triggerAction.show("uploadFile");
  };

  const handleselectAllFiles = () => {
    setSelectedFiles(currentPathFiles);
    setVisible(false);
  };

  const emptySelecCtxItems = [
    {
      title: "View",
      divider: true,
      children: [
        {
          title: "Grid",
          icon: <GridViewOutlined fontSize="small" />,
          selected: activeLayout === "grid",
          onClick: () => {
            setActiveLayout("grid");
            setVisible(false);
          },
        },
        {
          title: "List",
          icon: <ViewListOutlined fontSize="small" />,
          selected: activeLayout === "list",
          onClick: () => {
            setActiveLayout("list");
            setVisible(false);
          },
        },
      ],
    },
    {
      title: "Refresh",
      icon: <RefreshOutlined fontSize="small" />,
      onClick: handleRefresh,
      divider: true,
    },
    {
      title: "New folder",
      icon: <CreateNewFolderOutlined fontSize="small" />,
      onClick: handleCreateNewFolder,
    },
    {
      title: "Upload",
      icon: <FileUploadOutlined fontSize="small" />,
      onClick: handleUpload,
      divider: true,
    },
    {
      title: "Select all",
      icon: <SelectAllOutlined fontSize="small" />,
      onClick: handleselectAllFiles,
    },
  ];

  const selecCtxItems = [
    {
      title: "Open",
      icon: lastSelectedFile?.isDirectory ? (
        <FolderOpenOutlined fontSize="small" />
      ) : (
        <InsertDriveFileOutlined fontSize="small" />
      ),
      onClick: handleFileOpen,
      divider: true,
    },
    {
      title: "Open with ImJoy",
      icon: <OpenWithOutlined fontSize="small" />,
      onClick: handleOpenWithImJoy,
      hidden: !canOpenWithImJoy(lastSelectedFile) || selectedFiles.length > 1,
      divider: !canOpenWithVizarr(lastSelectedFile),
    },
    {
      title: "Open in OME-Zarr Viewer",
      icon: <ViewInArOutlined fontSize="small" />,
      onClick: handleOpenWithVizarr,
      hidden: !canOpenWithVizarr(lastSelectedFile) || selectedFiles.length > 1 || !onOpenWithVizarr,
      divider: !onOpenInNapari,
    },
    {
      title: "Open in napari",
      // napari opens it from a command to copy (App.jsx), not from the browser
      icon: <TerminalOutlined fontSize="small" />,
      onClick: handleOpenInNapari,
      hidden: !onOpenInNapari || selectedFiles.length > 1,
      divider: true,
    },
    {
      title: "Cut",
      icon: <ContentCutOutlined fontSize="small" />,
      onClick: () => handleMoveOrCopyItems(true),
    },
    {
      title: "Copy",
      icon: <ContentCopyOutlined fontSize="small" />,
      onClick: () => handleMoveOrCopyItems(false),
      divider: !lastSelectedFile?.isDirectory,
    },
    {
      title: "Paste",
      icon: <ContentPasteOutlined fontSize="small" />,
      onClick: handleFilePasting,
      disabled: !clipBoard,
      hidden: !lastSelectedFile?.isDirectory,
      divider: true,
    },
    {
      title: "Rename",
      icon: <DriveFileRenameOutlineOutlined fontSize="small" />,
      onClick: handleRenaming,
      hidden: selectedFiles.length > 1,
    },
    {
      title: "Download",
      icon: <FileDownloadOutlined fontSize="small" />,
      onClick: handleDownloadItems,
    },
    {
      title: "Copy to",
      icon: <DriveFileMoveOutlined fontSize="small" />,
      onClick: () => {
        setVisible(false);
        triggerAction.show("copyTo");
      },
    },
    {
      title: "Delete",
      icon: <DeleteOutlined fontSize="small" />,
      onClick: handleDelete,
    },
  ];
  //

  const handleFolderCreating = () => {
    setCurrentPathFiles((prev) => {
      return [
        ...prev,
        {
          name: duplicateNameHandler("New Folder", true, prev),
          isDirectory: true,
          path: currentPath,
          isEditing: true,
          key: new Date().valueOf(),
        },
      ];
    });
  };

  const handleItemRenaming = () => {
    setCurrentPathFiles((prev) => {
      if (prev[selectedFileIndexes.at(-1)]) {
        prev[selectedFileIndexes.at(-1)].isEditing = true;
      }
      return prev;
    });

    setSelectedFileIndexes([]);
    setSelectedFiles([]);
  };

  const unselectFiles = () => {
    setSelectedFileIndexes([]);
    setSelectedFiles((prev) => (prev.length > 0 ? [] : prev));
  };

  // e: a contextmenu event, or { clientX, clientY, alignRight } of a row's "more"
  // button (the menu then opens under it, right-aligned)
  const handleContextMenu = (e, isSelection = false) => {
    e.preventDefault?.();
    setClickPosition({ clickX: e.clientX, clickY: e.clientY, alignRight: !!e.alignRight });
    setIsSelectionCtx(isSelection);
    !isSelection && unselectFiles();
    setVisible(true);
  };

  useEffect(() => {
    if (triggerAction.isActive) {
      switch (triggerAction.actionType) {
        case "createFolder":
          handleFolderCreating();
          break;
        case "rename":
          handleItemRenaming();
          break;
      }
    }
  }, [triggerAction.isActive]);

  useEffect(() => {
    setSelectedFileIndexes([]);
    setSelectedFiles([]);
  }, [currentPath]);

  useEffect(() => {
    if (selectedFiles.length > 0) {
      setSelectedFileIndexes(() => {
        return selectedFiles.map((selectedFile) => {
          return currentPathFiles.findIndex((f) => f.path === selectedFile.path);
        });
      });
    } else {
      setSelectedFileIndexes([]);
    }
  }, [selectedFiles, currentPathFiles]);

  return {
    emptySelecCtxItems,
    selecCtxItems,
    handleContextMenu,
    unselectFiles,
    visible,
    setVisible,
    setLastSelectedFile,
    selectedFileIndexes,
    clickPosition,
    isSelectionCtx,
  };
};

export default useFileList;
