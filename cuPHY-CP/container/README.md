# NVIDIA Aerial SDK Container Configuration

This directory contains Docker container configurations for building and running the NVIDIA Aerial SDK. The containers use [HPCCM](https://github.com/NVIDIA/hpc-container-maker) (HPC Container Maker) to generate Dockerfiles with consistent, reproducible builds.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Container Types](#container-types)
- [Building Containers](#building-containers)
- [Running Containers](#running-containers)
- [Dependencies and Patches](#dependencies-and-patches)

## Prerequisites

### Install Docker and NVIDIA Container Toolkit

```bash
# Install Docker
curl https://get.docker.com | sh
sudo systemctl start docker && sudo systemctl enable docker

# Add your user to docker group
sudo usermod -aG docker $USER
newgrp docker

# Install NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### Install GDRCopy

GDRCopy is required for GPU-direct memory access:

- [GDRCopy](https://github.com/NVIDIA/gdrcopy)

```bash
# Check the installed GDRCopy driver version
apt list --installed | grep gdrdrv-dkms

# Remove the driver, if you have the older version installed.
sudo apt purge gdrdrv-dkms
sudo apt autoremove

# Detect system architecture and install the matching GDRCopy driver
ARCH=$(uname -m)
case $ARCH in
  x86_64)
    wget https://developer.nvidia.com/w/compute/redist/gdrcopy/CUDA%2013.0/ubuntu24_04/x64/gdrdrv-dkms_2.6-1_amd64.Ubuntu24_04.deb
    sudo dpkg -i gdrdrv-dkms_2.6-1_amd64.Ubuntu24_04.deb
    ;;
  aarch64)
    wget https://developer.nvidia.com/w/compute/redist/gdrcopy/CUDA%2013.0/ubuntu24_04/aarch64/gdrdrv-dkms_2.6-1_arm64.Ubuntu24_04.deb
    sudo dpkg -i gdrdrv-dkms_2.6-1_arm64.Ubuntu24_04.deb
    ;;
  *)
    echo "Unsupported architecture: $ARCH"
    exit 1
    ;;
esac
```

### Install HPCCM

- [HPCCM Documentation](https://github.com/NVIDIA/hpc-container-maker)

```bash
sudo apt install python3-venv
python3 -m venv .venv
source .venv/bin/activate
pip install hpccm
```

The virtual environment avoids modifying Ubuntu's externally managed system Python installation. Activate it using `source .venv/bin/activate` before using `hpccm` to build a container.

### Verify GPU and Driver

```bash
nvidia-smi
```

## Container Types

This directory supports building multiple container types:

| Container Type | Script | Purpose |
|---------------|--------|---------|
| **aerial_base** | `build_base.sh` | Base container with CUDA, system libraries, and common dependencies |
| **aerial-cuda-accelerated-ran** | `build_devel.sh` | Development container for building and testing Aerial SDK |

## Building Containers

To build the Aerial development container, follow these instructions on the platform you will run Aerial on.

```bash
./build_base.sh
./build_devel.sh
```

The release does not publish a container image, so you build it once on the machine that will run it. In the release, `setup.sh` leaves `AERIAL_REPO` empty and names the image `aerial-cuda-accelerated-ran:<version>`, which is stored locally; no tag needs to be set.

- **`AERIAL_VERSION_TAG`**: Version tag for the container images. It is required only when `AERIAL_REPO` in `setup.sh` names a registry, so that the build does not overwrite the image that `run_aerial.sh` pulls from it. Set it to any custom tag.

This builds the base container, `aerial_base`, and the development container, `aerial-cuda-accelerated-ran`. The base container must be built first, as the development container depends on it.

Run the two scripts one after the other. Both write and remove `Dockerfile_tmp` in this directory, so building two images at the same time from one clone fails the build that finishes second, even though its image is complete.

When built on an x86_64 machine (e.g. the R750), then the container will be amd64 based. When built on an arm machine (e.g. the SMC), then the container will be arm64 based.

## Running Containers

### Interactive Development Container

Now that the containers are built, start an interactive bash shell in the development container:

```bash
./run_aerial.sh
```

If you built the images under a custom `AERIAL_VERSION_TAG`, export the same value first, or set it in `setup.sh` to persist it.

With an empty `AERIAL_REPO` (the release), `run_aerial.sh` starts the local image and does not pull. When `AERIAL_REPO` names a registry, `run_aerial.sh` runs `docker pull` first. For a tag that exists only locally the pull fails and the script asks `Do you want to continue? y/n`; answer `y`. For a non-interactive run, pipe the answer in: `echo y | ./run_aerial.sh '<command>'`. With stdin closed the script exits.

The source code from the repository is mounted at `/opt/nvidia/cuBB` inside the container. Changes made inside the container are available on the host and vice versa.

### Detached Mode

Run the container in the background:

```bash
./run_aerial.sh --detached
```

Attach to the running container:

```bash
./attach_aerial.sh
# or
docker exec -it c_aerial_$USER /bin/bash
```

Stop the detached container:

```bash
docker stop c_aerial_$USER
```

### Run Command in Container

Execute a specific command when container is not running:

```bash
./run_aerial.sh testBenches/phase4_test_scripts/build_aerial_sdk.sh
```

Execute a specific command when the container is running:

```bash
docker exec -it c_aerial_$USER /bin/bash -c 'echo CMD'
```

### Custom Prompt

Show the host SDK path in the container prompt:

```bash
./run_aerial.sh --modify-prompt
```

### Help

```bash
./run_aerial.sh --help
```

## Dependencies and Patches

### Python Dependencies

- `requirements.txt`: Pinned Python packages installed in the development container on both architectures

### External GitHub Repositories

The development container builds several external repositories from GitHub directly into the container. Two of these repositories require patches for compatibility with the Aerial SDK:

The `patches/` directory contains modifications to these external dependencies:

- **mimalloc.patch**: Memory allocator optimizations and customizations
- **fmtlog.patch**: Logging library modifications for Aerial SDK

These patches are automatically applied during the container build process via HPCCM recipes.

## Building Aerial SDK from Inside Container

Once inside the development container, build the Aerial SDK:

```bash
# Container automatically mounts the host SDK at /opt/nvidia/cuBB
./testBenches/phase4_test_scripts/build_aerial_sdk.sh
```

### Separate cuPHY and cuMAC containers

From `cuPHY-CP/container` on the host, start both containers in detached mode
from the same terminal:

```bash
./run_aerial.sh -d --container-name-padding cuphy
./run_aerial.sh -d --container-name-padding cumac
```

These names are `c_aerial_${USER}_cuphy` and `c_aerial_${USER}_cumac`.
With `-d` and no trailing command, each container stays alive in the background;
no container shells need to remain open. Both containers use the standard
launcher's image, GPU access, host IPC, and SDK mount. The benchmark runner
configures MPS and starts the cuPHY/cuMAC workloads.

Enter the cuPHY or cuMAC container when a shell is needed:

```bash
# Enter the cuPHY container
docker exec -it "c_aerial_${USER}_cuphy" /bin/bash

# Enter the cuMAC container
docker exec -it "c_aerial_${USER}_cumac" /bin/bash
```

Use `exit` to leave a container shell; the detached container keeps running.
After all benchmark work is done, stop both containers from the host:

```bash
docker stop "c_aerial_${USER}_cuphy" "c_aerial_${USER}_cumac"
```
