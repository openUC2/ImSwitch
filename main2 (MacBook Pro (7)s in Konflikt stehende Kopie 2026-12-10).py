if __name__ == '__main__':
    from imswitch.__main__ import main
    '''
    To start imswitch with a remote config file, you can add additional arguments:
    main(default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/example_virtual_microscope.json", http_port=8001, ssl=True, data_folder="/Users/bene/Downloads")
    - default_config: path to the config file
    - http_port: port number
    - ssl: True or False
    - data_folder: path to the data folder => in docker this could be e.g. Volumes, media in combination with external scanning or any other volume that is directly mapped as a folder to Imswitch
    - scan_ext_data_folder: True or False => we will look for any externally connected devices (usb) that is mounted under /Volumes or /media
    example:
    main(data_folder="/Users/bene/Downloads")
    
     kill -9 $(lsof -ti:8000)
     kill -9 $(lsof -ti:8001)
     kill -9 $(lsof -ti:3000)

    '''
    #main(ssl=0, default_config="/Users/bene/Dropbox/Dokumente/Promotion/PROJECTS/MicronController/ImSwitch/imswitch/_data/user_defaults/imcontrol_setups/example_virtual_lightsheet.json")
    #main(ssl=0, default_config="/Users/bene/Dropbox/Dokumente/Promotion/PROJECTS/MicronController/ImSwitch/imswitch/_data/user_defaults/imcontrol_setups/example_uc2_lightsheethik.json")
    #main(ssl=0, default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/shitscope_hik.json")
    #main(ssl=0, default_config="/Users/bene/Dropbox/Dokumente/Promotion/PROJECTS/MicronController/ImSwitch/imswitch/_data/user_defaults/imcontrol_setups/miniFRAME_DPC.json")
    #main(ssl=0, default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/canopen.json")
    #main(ssl=0, default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/FRAME_separate-bath-30666.json", http_port=8001)
    #main(ssl=0, default_config="/Users/bene/Dropbox/Dokumente/Promotion/PROJECTS/MicronController/ImSwitch/imswitch/_data/user_defaults/imcontrol_setups/example_FRAME_spectrometer.json", http_port=8001)
    #main(ssl=0, default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/FRAME0007-long-comfort-3229.json", http_port=8001)
    #main(ssl=0, default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/FRAME2b_2cam.json", http_port=8001)
    # main(ssl=0, default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/example_geodome_dpc_webcam.json", http_port=8001)
    main(ssl=0, default_config="/Users/bene/Dropbox/Dokumente/Promotion/PROJECTS/MicronController/ImSwitch/imswitch/_data/user_defaults/imcontrol_setups/FRAME-berry-muscle.json", http_port=8001)
    
    
    main(ssl=0, default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/example_virtual_microscope.json", http_port=8001)
    #main(ssl=0, default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/example_remote_focussensor.json", http_port=8001)
    #main(ssl=0, default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/goniometer.json")
    #main(ssl=0, default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/example_virtual_microscope_overviewcam.json", is_headless=True, http_port=8001) ## this has to be maintained for DOCKER!
    #main(default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/HOLGER.json", is_headless=True, http_port=8001, socket_port=8002, scan_ext_data_folder=True, data_folder="~/Downloads", ext_drive_mount="/Volumes") ## this has to be maintained for DOCKER!
    #main(default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/piholo.json", is_headless=True, ssl=0, http_port=8001)#, scan_ext_data_folder=True, data_folder="~/Downloads", ext_drive_mount="/Volumes") ## this has to be maintained for DOCKER!
    #main(default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/multiwebcam.json", is_headless=True, http_port=8001, socket_port=8002, scan_ext_data_folder=True, data_folder="~/Downloads", ext_drive_mount="/Volumes") ## this has to be maintained for DOCKER!
    #main(default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/example_uc2_holisheet_daheng.json",  http_port=8001, ssl=0) ## this has to be maintained for DOCKER!
    #/Users/bene/ImSwitchConfig/imcontrol_setups/example_uc2_storm_alliedvision.json
    
    


    # python3 -m imswitch --headless --http-port 8001 --no-ssl --config-folder /Users/bene/ImSwitchConfig --config-file example_virtual_microscope.json --data-folder /Users/bene/ImSwitchConfig  --scan-ext-data-folder --ext-data-folder /Volumes
    #main(is_headless=True, http_port=8001, ssl=0, config_folder="/Users/bene/ImSwitchConfig", data_folder="/Users/bene/ImSwitchConfig/recordings", scan_ext_data_folder=True, ext_data_folder="/Volumes") ## this has to be maintained for DOCKER!
