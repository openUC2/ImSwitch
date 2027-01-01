if __name__ == '__main__':
    from imswitch.__main__ import main
    '''
    To start imswitch with a remote config file, you can add additional arguments:
    main(default_config="/Users/bene/ImSwitchConfig/imcontrol_setups/example_virtual_microscope.json", 
         http_port=8001, ssl=True, data_folder="/Users/bene/Downloads", jupyter_port=8888)
    - default_config: path to the config file
    - http_port: port number
    - ssl: True or False
    - data_folder: path to the data folder
    - jupyter_port: Jupyter notebook port number (default: 8888)
    example:
    main(data_folder="/Users/bene/Downloads")
    
    # Anything firewall related
     sudo firewall-cmd --add-port=8000/tcp --permanent
     sudo firewall-cmd --reload

     sudo firewall-cmd --add-port=8001/tcp --permanent
     sudo firewall-cmd --add-port=8001/udp --permanent
     sudo firewall-cmd --add-port=9000/tcp --permanent     
     sudo firewall-cmd --add-port=31950/tcp --permanent # for esp ota
     sudo firewall-cmd --add-port=3333/tcp --permanent # for esp ota
     sudo firewall-cmd --add-port=8888/tcp --permanent # for jupyter notebook
     sudo firewall-cmd --add-port=5249/tcp --permanent # for flimlabs
     sudo firewall-cmd --add-port=5249/udp --permanent # for flimlabs
     sudo firewall-cmd --reload
     sudo firewall-cmd --list-ports | grep 8001

     # kill -9 $(lsof -ti:8001)

    '''
    # DON'T CHANGE THIS!!!!
    # This has to be maintained for DOCKER!
    main(ssl=0)
