import { useState } from "react";
import { BsCopy, BsFolderPlus, BsGridFill, BsScissors } from "react-icons/bs";
import { FiRefreshCw } from "react-icons/fi";
import {
  MdClear,
  MdOutlineAccountTree,
  MdOutlineDelete,
  MdOutlineFileDownload,
  MdOutlineFileUpload,
  MdOutlineInfo,
} from "react-icons/md";
import { BiRename } from "react-icons/bi";
import { FaListUl, FaRegPaste } from "react-icons/fa6";
import LayoutToggler from "./LayoutToggler";
import { useFileNavigation } from "../../contexts/FileNavigationContext";
import { useSelection } from "../../contexts/SelectionContext";
import { useClipBoard } from "../../contexts/ClipboardContext";
import { useLayout } from "../../contexts/LayoutContext";
import { validateApiCallback } from "../../utils/validateApiCallback";
import "./Toolbar.scss";

const Toolbar = ({
  allowCreateFolder = true,
  allowUploadFile = true,
  onLayoutChange,
  onRefresh,
  triggerAction,
  showMetadataPane,
  onToggleMetadataPane,
  showFolderDrawer = false,
  onToggleFolderDrawer,
}) => {
  const [showToggleViewMenu, setShowToggleViewMenu] = useState(false);
  const { currentFolder } = useFileNavigation();
  const { selectedFiles, setSelectedFiles, handleDownload } = useSelection();
  const { clipBoard, setClipBoard, handleCutCopy, handlePasting } = useClipBoard();
  const { activeLayout, isNarrow } = useLayout();

  // Narrow screens show icons only: name the buttons for tooltips and screen readers
  const narrowLabel = (text) => (isNarrow ? { title: text, "aria-label": text } : {});
  const detailsTitle = showMetadataPane ? "Hide details" : "Show details";

  // Toolbar Items
  const toolbarLeftItems = [
    {
      icon: <BsFolderPlus size={17} strokeWidth={0.3} />,
      text: "New folder",
      permission: allowCreateFolder,
      onClick: () => triggerAction.show("createFolder"),
    },
    {
      icon: <MdOutlineFileUpload size={18} />,
      text: "Upload",
      permission: allowUploadFile,
      onClick: () => triggerAction.show("uploadFile"),
    },
    {
      icon: <FaRegPaste size={18} />,
      text: "Paste",
      permission: !!clipBoard,
      onClick: handleFilePasting,
    },
  ];

  const toolbarRightItems = [
    {
      icon: <MdOutlineInfo size={18} />,
      title: detailsTitle,
      onClick: onToggleMetadataPane,
      active: showMetadataPane,
    },
    {
      icon: activeLayout === "grid" ? <BsGridFill size={16} /> : <FaListUl size={16} />,
      title: "Change View",
      onClick: () => setShowToggleViewMenu((prev) => !prev),
    },
    {
      icon: <FiRefreshCw size={16} />,
      title: "Refresh",
      onClick: () => {
        validateApiCallback(onRefresh, "onRefresh");
        setClipBoard(null);
      },
    },
  ];

  function handleFilePasting() {
    handlePasting(currentFolder);
  }

  const handleDownloadItems = () => {
    handleDownload();
    setSelectedFiles([]);
  };

  // Selected File/Folder Actions
  if (selectedFiles.length > 0) {
    return (
      <div className="toolbar file-selected">
        <div className="file-action-container">
          <div>
            <button
              className="item-action file-action"
              onClick={() => handleCutCopy(true)}
              {...narrowLabel("Cut")}
            >
              <BsScissors size={18} />
              <span>Cut</span>
            </button>
            <button
              className="item-action file-action"
              onClick={() => handleCutCopy(false)}
              {...narrowLabel("Copy")}
            >
              <BsCopy strokeWidth={0.1} size={17} />
              <span>Copy</span>
            </button>
            {clipBoard?.files?.length > 0 && (
              <button
                className="item-action file-action"
                onClick={handleFilePasting}
                {...narrowLabel("Paste")}
                // disabled={!clipBoard}
              >
                <FaRegPaste size={18} />
                <span>Paste</span>
              </button>
            )}
            {selectedFiles.length === 1 && (
              <button
                className="item-action file-action"
                onClick={() => triggerAction.show("rename")}
                {...narrowLabel("Rename")}
              >
                <BiRename size={19} />
                <span>Rename</span>
              </button>
            )}
            {!selectedFiles.isDirectory && (
              <button
                className="item-action file-action"
                onClick={handleDownloadItems}
                {...narrowLabel("Download")}
              >
                <MdOutlineFileDownload size={19} />
                <span>Download</span>
              </button>
            )}
            <button
              className="item-action file-action"
              onClick={() => triggerAction.show("delete")}
              {...narrowLabel("Delete")}
            >
              <MdOutlineDelete size={19} />
              <span>Delete</span>
            </button>
            {/* Narrow screens: the details sheet is closed by default, open it from here */}
            {isNarrow && (
              <button
                className={`item-action file-action ${showMetadataPane ? "active" : ""}`}
                onClick={onToggleMetadataPane}
                aria-pressed={!!showMetadataPane}
                {...narrowLabel(detailsTitle)}
              >
                <MdOutlineInfo size={19} />
                <span>Details</span>
              </button>
            )}
          </div>
          <button
            className="item-action file-action fm-clear-selection"
            title="Clear selection"
            onClick={() => setSelectedFiles([])}
          >
            <span>
              {selectedFiles.length}
              <span className="fm-selected-label">
                {" "}
                item{selectedFiles.length > 1 && "s"} selected
              </span>
            </span>
            <MdClear size={18} />
          </button>
        </div>
      </div>
    );
  }
  //

  return (
    <div className="toolbar">
      <div className="fm-toolbar">
        <div>
          {/* Narrow screens: the folder tree is a drawer, opened from here */}
          {isNarrow && onToggleFolderDrawer && (
            <button
              className={`item-action icon-only ${showFolderDrawer ? "active" : ""}`}
              onClick={onToggleFolderDrawer}
              aria-expanded={showFolderDrawer}
              {...narrowLabel(showFolderDrawer ? "Hide folders" : "Show folders")}
            >
              <MdOutlineAccountTree size={19} />
            </button>
          )}
          {toolbarLeftItems
            .filter((item) => item.permission)
            .map((item, index) => (
              <button
                className="item-action"
                key={index}
                onClick={item.onClick}
                {...narrowLabel(item.text)}
              >
                {item.icon}
                <span>{item.text}</span>
              </button>
            ))}
        </div>
        <div>
          {toolbarRightItems.map((item, index) => (
            <div key={index} className="toolbar-left-items">
              <button
                className={`item-action icon-only ${item.active ? "active" : ""}`}
                title={item.title}
                onClick={item.onClick}
              >
                {item.icon}
              </button>
              {index !== toolbarRightItems.length - 1 && <div className="item-separator"></div>}
            </div>
          ))}

          {showToggleViewMenu && (
            <LayoutToggler
              setShowToggleViewMenu={setShowToggleViewMenu}
              onLayoutChange={onLayoutChange}
            />
          )}
        </div>
      </div>
    </div>
  );
};

export default Toolbar;
