// src/utils/copyText.js
// Copy text to the clipboard from a click handler. navigator.clipboard exists only in a
// secure context (https or localhost); the microscope is usually opened over plain http on
// its IP, where it is undefined. Then a hidden textarea and document.execCommand("copy")
// do it, which browsers allow while the click is being handled.
// Resolves true when the text was copied; on false, show it for the user to select.

const copyWithTextarea = (text) => {
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  Object.assign(area.style, { position: "fixed", top: "0", left: "0", opacity: "0" });
  document.body.appendChild(area);
  area.select();
  area.setSelectionRange(0, text.length);
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch (_) {
    ok = false;
  }
  document.body.removeChild(area);
  return ok;
};

export const copyText = async (text) => {
  if (window.isSecureContext && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_) {
      // permission denied or document not focused: try the textarea
    }
  }
  return copyWithTextarea(text);
};

export default copyText;
