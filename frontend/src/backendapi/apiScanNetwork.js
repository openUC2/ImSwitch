// Find ImSwitch servers in the connected server's subnets (ports 80 and 8001):
// GET /imswitch/api/scanNetwork -> { networks: ["192.168.1.0/24"],
//   instances: [{ url: "http://192.168.1.20", host, port, version, hostname }] }.
// Registered directly on the API router (ImSwitchServer.py), hence the bare path.
import createAxiosInstance from "./createAxiosInstance";

const apiScanNetwork = async () => {
  const axiosInstance = createAxiosInstance();
  const response = await axiosInstance.get("/scanNetwork");
  return response.data;
};

export default apiScanNetwork;
