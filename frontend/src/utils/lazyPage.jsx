import { lazy } from "react";
import { Alert, Button } from "@mui/material";
import { useT } from "../i18n";

const NotLoaded = () => {
  const t = useT();
  return (
    <Alert
      severity="warning"
      action={<Button color="inherit" size="small" onClick={() => window.location.reload()}>{t("Reload")}</Button>}
    >
      {t("This page could not be loaded: ImSwitch does not answer, or the web app was updated meanwhile.")}
    </Alert>
  );
};

/**
 * A part of the app that the browser loads when it is first shown, not at the start:
 * lazyPage(() => import("./Page")). Needs a <Suspense> around it. All in one file the app had
 * 10 MB, half of it libraries for pages that most users never open.
 */
const lazyPage = (load) => lazy(() => load().catch((error) => {
  console.error(error);
  return { default: NotLoaded };
}));

export default lazyPage;
