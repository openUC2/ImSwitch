## ImSwitch in Docker

ImSwitch provides comprehensive Docker support for easy deployment and cross-platform compatibility. The Docker implementation uses UV (fast Rust-based package manager) for improved build times and dependency management.

### Features
- **Headless Operation**: Run ImSwitch without GUI for automated systems and remote control
- **Web Interface**: Access ImSwitch through web browsers via the integrated REST API
- **Hardware Access**: Direct USB and serial device access for camera and stage control
- **Persistent Storage**: Configurable data and configuration persistence
- **Multi-architecture Support**: Compatible with ARM64 (Raspberry Pi, Jetson) and x86_64 systems
- **Fast Package Management**: Uses UV for 10-100x faster package installation compared to pip

### Key Capabilities
- HTTP/HTTPS REST API server for remote control
- WebSocket communication for real-time data streaming  
- Configurable port mapping and SSL support
- External drive mounting for data storage
- Pip package installation for custom extensions
- Git repository updates for development workflows

### Quick Start
```bash
# Pull and run the latest ImSwitch Docker image
docker pull openuc2/imswitch:latest
docker run -p 8001:8001 openuc2/imswitch:latest
```

For detailed Docker documentation and configuration options, visit: https://openuc2.github.io/docs/ImSwitch/ImSwitchDocker


### Image layers and update size
A Pi only downloads the layers that changed, so the `Dockerfile` orders them from rarely to often
changing: base image (pinned by digest, moved monthly by Dependabot), drivers, Micro-Manager, the
largest Python packages (`docker/requirements-heavy.txt`), the remaining dependencies (`uv.lock`),
then the ImSwitch source. A source-only change is about 60 MB to download.

`docker/requirements-heavy.txt` is generated from `uv.lock`. When CI warns that it is stale,
regenerate it with `python3 docker/update-heavy-requirements.py`, ideally together with other
changes that rebuild the lower layers anyway.
