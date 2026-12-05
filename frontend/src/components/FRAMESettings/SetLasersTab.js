import React, { useState, useEffect, useRef } from 'react';
import { 
  Box, 
  Button, 
  Typography, 
  Grid, 
  Paper,
  Alert,
  TextField,
  FormControlLabel,
  Switch,
  Select,
  MenuItem,
  FormControl,
  InputLabel
} from '@mui/material';
import { useDispatch, useSelector, useStore } from 'react-redux';
import { getConnectionSettingsState } from '../../state/slices/ConnectionSettingsSlice';
import * as liveStreamSlice from '../../state/slices/LiveStreamSlice';

import IlluminationController from '../IlluminationController';
import LiveViewControlWrapper from '../../axon/LiveViewControlWrapper';
import apiLaserControllerSetLaserChannelIndex from '../../backendapi/apiLaserControllerSetLaserChannelIndex';
import apiLaserControllerGetLaserNames from '../../backendapi/apiLaserControllerGetLaserNames';
import apiLEDMatrixControllerSetAllLED from '../../backendapi/apiLEDMatrixControllerSetAllLED';
import apiLiveViewControllerStopLiveView from '../../backendapi/apiLiveViewControllerStopLiveView';
import { selectedLiveDetector, switchLiveDetector } from '../../utils/liveDetector';

/**
 * SetLasersTab - Laser channel configuration and testing
 * 
 * Features:
 * - Laser control using IlluminationController sliders
 * - Live stream viewing during laser setup
 * - LED matrix control (turn off for laser testing)
 * - Laser channel index mapping
 */
const SetLasersTab = () => {
  const connectionSettings = useSelector(getConnectionSettingsState);
  const liveStreamState = useSelector(liveStreamSlice.getLiveStreamState);
  const dispatch = useDispatch();
  const store = useStore();
  const hostIP = connectionSettings.ip;
  const hostPort = connectionSettings.apiPort;

  // Overview stream state
  const [overviewStreamActive, setOverviewStreamActive] = useState(false);
  const prevDetectorRef = useRef(null); // Saves detector name active before switching to ObservationCamera

  // LED matrix state
  const [ledEnabled, setLedEnabled] = useState(false);
  
  // Laser names and channel mapping
  const [availableLasers, setAvailableLasers] = useState([]);
  const [laserName, setLaserName] = useState('');
  const [channelIndex, setChannelIndex] = useState(0);
  
  // Status
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  // Fetch available laser names on mount
  useEffect(() => {
    const fetchLaserNames = async () => {
      try {
        setLoading(true);
        const names = await apiLaserControllerGetLaserNames();
        setAvailableLasers(names);
        
        // Set first laser as default if available
        if (names.length > 0 && !laserName) {
          setLaserName(names[0]);
        }
      } catch (err) {
        console.error('Failed to fetch laser names:', err);
        setError('Failed to load laser names');
      } finally {
        setLoading(false);
      }
    };
    
    if (hostIP && hostPort) {
      fetchLaserNames();
    }
  }, [hostIP, hostPort]);

  // Handle overview stream toggle: reuses the existing WebSocket live stream by switching the
  // live view to ObservationCamera (it shows only the selected camera's frames). Switches
  // back to the previous camera on stop.
  const handleOverviewStreamToggle = async () => {
    try {
      const newStreamState = !overviewStreamActive;

      if (newStreamState) {
        prevDetectorRef.current = selectedLiveDetector(store.getState());
        // jpeg with 1x subsampling: the overview box shows the JPEG frames
        await switchLiveDetector(dispatch, store.getState, 'ObservationCamera', {
          start: true,
          protocol: 'jpeg',
          params: { subsampling_factor: 1 },
        });
      } else if (prevDetectorRef.current) {
        await switchLiveDetector(dispatch, store.getState, prevDetectorRef.current);
      } else {
        await apiLiveViewControllerStopLiveView('ObservationCamera');
      }

      setOverviewStreamActive(newStreamState);
      setStatus(newStreamState ? 'Overview stream started' : 'Overview stream stopped');
    } catch (err) {
      setError(`Failed to toggle overview stream: ${err.message}`);
    }
  };

  // Toggle LED matrix
  const handleLedToggle = async (event) => {
    const enabled = event.target.checked;
    try {
      await apiLEDMatrixControllerSetAllLED(enabled ? 255 : 0);
      setLedEnabled(enabled);
      setStatus(`LED matrix ${enabled ? 'enabled' : 'disabled'}`);
    } catch (err) {
      setError(`Failed to toggle LED: ${err.message}`);
    }
  };

  // Set laser channel index
  const handleSetLaserChannel = async () => {
    try {
      if (!laserName.trim()) {
        setError('Please enter a laser name');
        return;
      }
      
      await apiLaserControllerSetLaserChannelIndex(laserName, channelIndex);
      setStatus(`Laser "${laserName}" mapped to channel ${channelIndex}`);
      setError('');
    } catch (err) {
      setError(`Failed to set laser channel: ${err.message}`);
    }
  };

  return (
    <Box>
      <Grid container spacing={3}>
        {/* Left: Laser Controls */}
        <Grid item xs={12} md={5}>
          <Paper sx={{ p: 2, mb: 2 }}>
            <Typography variant="h6" gutterBottom>
              Laser Control
            </Typography>
            
            {/* Illumination Controller (reusable component) */}
            <IlluminationController 
              hostIP={hostIP} 
              hostPort={hostPort}
            />
          </Paper>

          {/* LED Matrix Control */}
          <Paper sx={{ p: 2, mb: 2 }}>
            <Typography variant="h6" gutterBottom>
              LED Matrix
            </Typography>
            
            <FormControlLabel
              control={
                <Switch
                  checked={ledEnabled}
                  onChange={handleLedToggle}
                />
              }
              label="Enable LED Matrix"
            />
            
            <Typography variant="caption" display="block" sx={{ mt: 1, color: 'text.secondary' }}>
              Turn off LED matrix when testing lasers
            </Typography>
          </Paper>

          {/* Laser Channel Mapping */}
          <Paper sx={{ p: 2 }}>
            <Typography variant="h6" gutterBottom>
              Laser Channel Mapping
            </Typography>
            
            <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
              Associate laser names with channel indices (Becomes available after restarting ImSwitch)
            </Typography>
            
            <FormControl fullWidth sx={{ mb: 2 }}>
              <InputLabel id="laser-name-select-label">Laser Name</InputLabel>
              <Select
                labelId="laser-name-select-label"
                id="laser-name-select"
                value={laserName}
                label="Laser Name"
                onChange={(e) => setLaserName(e.target.value)}
                disabled={loading || availableLasers.length === 0}
              >
                {availableLasers.length > 0 ? (
                  availableLasers.map((name) => (
                    <MenuItem key={name} value={name}>
                      {name}
                    </MenuItem>
                  ))
                ) : (
                  <MenuItem value="" disabled>
                    No lasers available
                  </MenuItem>
                )}
              </Select>
            </FormControl>
            
            <TextField
              label="Channel Index"
              type="number"
              value={channelIndex}
              onChange={(e) => setChannelIndex(parseInt(e.target.value) || 0)}
              fullWidth
              sx={{ mb: 2 }}
            />
            
            <Button 
              variant="contained" 
              onClick={handleSetLaserChannel}
              fullWidth
            >
              Set Laser Channel
            </Button>
          </Paper>

          {/* Status Messages */}
          {status && (
            <Alert severity="info" sx={{ mt: 2 }} onClose={() => setStatus('')}>
              {status}
            </Alert>
          )}
          
          {error && (
            <Alert severity="error" sx={{ mt: 2 }} onClose={() => setError('')}>
              {error}
            </Alert>
          )}
        </Grid>

        {/* Right: Live Streams */}
        <Grid item xs={12} md={7}>
          {/* Overview Camera Stream */}
          <Paper sx={{ p: 2, mb: 2 }}>
            <Typography variant="h6" gutterBottom>
              Overview Camera Stream
            </Typography>
            
            <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
              Wide field view to see laser illumination pattern
            </Typography>
            
            <Box sx={{ mb: 2 }}>
              <Button 
                variant="contained" 
                onClick={handleOverviewStreamToggle}
              >
                {overviewStreamActive ? 'Stop Overview Stream' : 'Start Overview Stream'}
              </Button>
            </Box>

            <Box 
              sx={{ 
                backgroundColor: 'black', 
                minHeight: 300,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center'
              }}
            >
              {overviewStreamActive && liveStreamState.liveViewImage ? (
                <img
                  src={`data:image/jpeg;base64,${liveStreamState.liveViewImage}`}
                  alt="Overview Camera"
                  style={{ 
                    display: 'block',
                    margin: 'auto',
                    maxWidth: '100%', 
                    maxHeight: 300,
                    objectFit: 'contain',
                    WebkitUserSelect: 'none'
                  }}
                />
              ) : (
                <Typography color="white">
                  {overviewStreamActive ? 'Waiting for image...' : 'Stream not active'}
                </Typography>
              )}
            </Box>
          </Paper>

          {/* Detector Stream */}
          <Paper sx={{ p: 2 }}>
            <Typography variant="h6" gutterBottom>
              Detector Stream
            </Typography>
            
            <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
              High-resolution view to verify laser illumination and channel mapping
            </Typography>

            <Box 
              sx={{ 
                border: '1px solid #ddd',
                borderRadius: 2,
                overflow: 'hidden',
                minHeight: 400,
                maxHeight: 500,
                backgroundColor: '#000'
              }}
            >
              <LiveViewControlWrapper useFastMode={true} />
            </Box>
          </Paper>
        </Grid>
      </Grid>
    </Box>
  );
};

export default SetLasersTab;
