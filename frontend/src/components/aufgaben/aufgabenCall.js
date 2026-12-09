// src/components/aufgaben/aufgabenCall.js
// How to run a saved job or macro from outside the browser: a cURL command and the
// imswitchclient call, for the "Call from outside" dialog.
//
// Which values go in: what the operator set, plus every "choice" parameter (it picks
// what the macro does, e.g. the shutter slot). Numbers left at their default stay out,
// so retuning the macro in ImSwitch (a shutter's timing) needs no new command.
import store from "../../state/store";

export const apiBaseUrl = () => {
  const { ip, apiPort } = store.getState().connectionSettingsState;
  return `${ip}:${apiPort}/imswitch/api`;
};

export const callValues = (parameters = {}, set = {}) => {
  const out = {};
  for (const [name, spec] of Object.entries(parameters)) {
    if (name in set && set[name] !== undefined) out[name] = set[name];
    else if (spec?.type === "choice" && spec.default !== undefined && spec.default !== null)
      out[name] = spec.default;
  }
  return out;
};

const shellQuote = (text) => `'${text.replace(/'/g, `'\\''`)}'`;

const pyValue = (v) => {
  if (v === true) return "True";
  if (v === false) return "False";
  if (v === null || v === undefined) return "None";
  return JSON.stringify(v);
};
const pyIdentifier = /^[A-Za-z_][A-Za-z0-9_]*$/;
const pyArgs = (values) => {
  const entries = Object.entries(values);
  if (entries.every(([k]) => pyIdentifier.test(k)))
    return entries.map(([k, v]) => `, ${k}=${pyValue(v)}`).join("");
  const dict = entries.map(([k, v]) => `${JSON.stringify(k)}: ${pyValue(v)}`).join(", ");
  return `, parameters={${dict}}`;
};

const curl = (endpoint, body) =>
  `curl -sk -X POST ${shellQuote(`${apiBaseUrl()}/AufgabenController/${endpoint}`)} \\\n` +
  `  -H 'Content-Type: application/json' \\\n` +
  `  -d ${shellQuote(JSON.stringify(body))}`;

const pythonHeader = () =>
  "import imswitchclient.ImSwitchClient as imc\n\n" +
  `client = imc.ImSwitchClient(${JSON.stringify(apiBaseUrl())})\n`;

// name: file name of the job (listAufgabenJobs / listAufgabenMacros), job: its document,
// saved: false for a bundled example, which runAufgabenMacro does not find by name
export const buildCall = (name, job, set = {}, saved = true) => {
  const values = callValues(job?.parameters, set);
  if (job?.metadata?.macro && saved) {
    return {
      values,
      curl: curl("runAufgabenMacro", { name, parameters: values, confirmed: false }),
      python:
        pythonHeader() +
        `print(client.aufgabenManager.macros[${JSON.stringify(name)}])   # parameters, units, choices\n` +
        `client.aufgabenManager.runMacro(${JSON.stringify(name)}${pyArgs(values)})   # waits until it ended\n`,
    };
  }
  return {
    values,
    curl: curl("startAufgabenJob", { job, parameters: values, confirmed: false }),
    python:
      pythonHeader() +
      `run = client.aufgabenManager.startJob(${JSON.stringify(name)}${pyArgs(values)})\n` +
      "client.aufgabenManager.waitForRun(run[\"run_id\"])\n",
  };
};
