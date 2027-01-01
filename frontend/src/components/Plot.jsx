import { Suspense } from "react";
import lazyPage from "../utils/lazyPage";

const Plotly = lazyPage(() => import("react-plotly.js"));

/** <Plot> of react-plotly.js. Its library has 4.5 MB and is loaded with the first plot. */
const Plot = (props) => (
  <Suspense fallback={<div style={props.style} />}>
    <Plotly {...props} />
  </Suspense>
);

export default Plot;
