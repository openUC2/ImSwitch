import { api } from "./api";
import { downloadUrl } from "./downloadFileAPI";

// Chrome and Edge, on https or localhost, let a page write into a folder the user picks: the
// files arrive one by one, without a zip.
export const canSaveToFolder = () => typeof window.showDirectoryPicker === "function";

const below = (path) => path.replace(/^\//, "");

// The files of a selection: [{path, size, name}], name with the folders below the selected item
async function filesOf(items) {
  const lists = await Promise.all(
    items.map(async (item) => {
      if (!item.isDirectory) return [{ path: item.path, size: item.size, name: item.name }];
      const found = (await api.get("/files", { params: { path: item.path } })).data;
      const parent = below(item.path).split("/").slice(0, -1).join("/");
      return found.map((f) => ({
        ...f,
        name: below(f.path).slice(parent ? parent.length + 1 : 0),
      }));
    }),
  );
  return lists.flat();
}

/** Save files and folders into a folder the user picks; a file that is there with the same size
 * is skipped. `onProgress` gets what the upload status has; `signal` stops it. */
export async function saveToFolder(items, { onProgress, signal }) {
  const root = await window.showDirectoryPicker({ mode: "readwrite" });
  const files = await filesOf(items);
  const started = Date.now();
  let sent = 0;
  const status = {
    state: "running",
    target: root.name,
    files: files.length,
    filesDone: 0,
    skipped: 0,
    bytes: files.reduce((sum, f) => sum + (f.size || 0), 0),
    bytesDone: 0,
    bytesPerSecond: 0,
  };
  const report = (change) => onProgress(Object.assign(status, change) && { ...status });

  for (const file of files) {
    report({ current: file.name });
    const folders = file.name.split("/");
    const name = folders.pop();
    let folder = root;
    for (const f of folders) folder = await folder.getDirectoryHandle(f, { create: true });
    const handle = await folder.getFileHandle(name, { create: true });
    const before = status.bytesDone;
    if (file.size > 0 && (await handle.getFile()).size === file.size) {
      status.skipped += 1;
    } else {
      const response = await fetch(downloadUrl(file.path), { signal });
      if (!response.ok) throw new Error(`${file.name}: the microscope answers ${response.status}`);
      // written to a temporary file by the browser, and put in place when it is whole
      const target = await handle.createWritable();
      let here = 0;
      const count = new TransformStream({
        transform(chunk, controller) {
          here += chunk.byteLength;
          sent += chunk.byteLength;
          report({
            bytesDone: before + here,
            bytesPerSecond: sent / Math.max((Date.now() - started) / 1000, 0.1),
          });
          controller.enqueue(chunk);
        },
      });
      await response.body.pipeThrough(count).pipeTo(target, { signal });
    }
    report({ filesDone: status.filesDone + 1, bytesDone: before + (file.size || 0) });
  }
  report({ state: "done", current: null });
}
