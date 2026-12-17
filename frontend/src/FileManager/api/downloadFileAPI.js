import { getFileManagerBaseUrl } from "./api";

// A file as it is, or a folder as a zip that is made while it is sent
export const downloadUrl = (path) =>
  `${getFileManagerBaseUrl()}/download/${path
    .replace(/^\//, "")
    .split("/")
    .map(encodeURIComponent)
    .join("/")}`;

export const downloadFile = async (files) => {
  for (const file of files) {
    const link = document.createElement("a");
    link.href = downloadUrl(file.path);
    link.setAttribute("download", file.name);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    // the browser drops downloads that start at the same moment
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
};
