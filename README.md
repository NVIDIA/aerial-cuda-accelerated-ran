# NVIDIA Aerial™ CUDA-Accelerated RAN

## Overview
NVIDIA Aerial™ CUDA-Accelerated RAN is a part of [NVIDIA AI Aerial™](https://developer.nvidia.com/industries/telecommunications/ai-aerial), a portfolio of accelerated computing platforms, software and tools to build, train, simulate, and deploy AI-native wireless networks.

Documentation for AI Aerial™ can be found [here](https://docs.nvidia.com/aerial/index.html).

The following AI Aerial™ software is available as open source:
- NVIDIA Aerial™ CUDA-Accelerated RAN (this repository)
- [NVIDIA Aerial™ Framework](https://github.com/NVIDIA/aerial-framework)
- [NVIDIA Aerial™ Omniverse Digital Twin (client)](https://github.com/NVIDIA/aerial-omniverse-digital-twin)
- [NVIDIA AI Aerial™ Sample Applications](https://github.com/NVIDIA/aerial-sample-apps)
- [NVIDIA Agentic System Level Optimizer (ASLO)](https://github.com/NVIDIA/aslo)

Updates on new software releases, NVIDIA 6G events and technical training for AI Aerial™ are available via the [NVIDIA 6G Developer Program](https://developer.nvidia.com/6g-program).

The **Aerial CUDA-Accelerated RAN** SDK includes:

- **GPU-Accelerated 5G PHY (cuPHY)**: CUDA-based physical layer processing for 5G NR including channel coding (LDPC, Polar), modulation/demodulation, MIMO processing, and channel estimation
- **GPU-Accelerated MAC Scheduler (cuMAC)**: High-performance L2 scheduler acceleration for resource allocation and scheduling
- **Python API (pyAerial)**: Python bindings for AI/ML research and integration with frameworks like TensorFlow and Sionna
- **5G Reference Models (5GModel)**: MATLAB-based 5G waveform generation and test vector creation based on 3GPP specifications
- **Containerized Environment**: Docker-based development and deployment; the container image is built from this repository

### Repository Structure

```
aerial-cuda-accelerated-ran/
├── cuPHY/              # CUDA-accelerated Physical Layer (L1)
├── cuPHY-CP/           # Control Plane and integration components
│   ├── aerial-fh-driver/    # Fronthaul driver for O-RAN interfaces
│   ├── cuphycontroller/     # PHY controller
│   ├── cuphydriver/         # PHY driver
│   ├── cuphyl2adapter/      # L2 adapter
│   ├── ru-emulator/         # Radio Unit emulator
│   ├── testMAC/            # Test MAC implementation
│   ├── container/          # Container build scripts and recipes
│   ├── data_lake/          # data lake and E3 agent
│   └── e3agent-standalone/ # E3 Agent standalone
├── cuMAC/              # CUDA-accelerated L2 Layer
├── cuMAC-CP/           # MAC Control Plane components
├── pyaerial/           # Python API and ML/AI tools
├── 5GModel/            # TV generation for cuPHY and cuBB verification
├── testBenches/        # Test benches and performance measurement tools
├── testVectors/        # Test vectors for validation
├── agentic_workflows/  # Agentic optimization tasks (ASLO)
└── cubb_scripts/       # Build and automation scripts
```

## Getting Started

### Third-party software and materials

This project will download and install additional third-party open source software projects. Review the license terms of these open source projects before use.

The container build recipes also retrieve separately licensed NVIDIA software. See the notice and disclaimer in [LICENSE](LICENSE).

### Building and Using the Container

```bash
# Clone repository
git clone --recurse-submodules https://github.com/NVIDIA/aerial-cuda-accelerated-ran.git
cd aerial-cuda-accelerated-ran

# Enable git LFS and pull files
sudo apt install git-lfs && git lfs pull

# Build the container image once, on the machine that will run it (about 10 minutes).
# See cuPHY-CP/container/README.md for the prerequisites.
(cd cuPHY-CP/container && ./build_base.sh && ./build_devel.sh)

# Start interactive development container
./cuPHY-CP/container/run_aerial.sh

# Inside container: Build SDK
./testBenches/phase4_test_scripts/build_aerial_sdk.sh
```

### Running the Control-Plane Unit Tests

The control-plane (cuPHY-CP) unit and integration tests run with CTest inside the container, on a server with an
NVIDIA GPU. For the presets, filters, test vectors and side effects, see
[Running the control-plane tests](cmake/README.md#running-the-control-plane-tests-ctest).

The [Quickstart Guide](https://docs.nvidia.com/aerial/) in the documentation covers the same steps for a provisioned server.

- For a persistent/detached container and attach workflow, see `AGENTS.md` -> Container -> Detached mode.

### Further Information

Visit the full documentation at [NVIDIA Docs Hub](https://docs.nvidia.com/aerial/)

## Contribution Guidelines
- This project is currently not accepting contributions.

## Security
- Vulnerability disclosure: [SECURITY.md](SECURITY.md)
- **Do not file public issues for security reports.**

## Support
- **Level**: Maintained
- **How to get help**:
  - File issues on GitHub for bugs and feature requests
  - Join discussions for questions and community support

## License
This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

The agent skill in `skills/aerial-sdk-troubleshooting/` is dual-licensed under
CC-BY-4.0 AND Apache-2.0. See [the skill LICENSE](skills/aerial-sdk-troubleshooting/LICENSE)
for the copyright notice, scope, and full license texts. All other repository
content remains licensed under Apache 2.0 as described in [LICENSE](LICENSE).

**Note**: Some dependencies may have different licenses. See [ATTRIBUTION.rst](ATTRIBUTION.rst) for third-party attributions in the source repository.

## Citation

If you use NVIDIA Aerial™ CUDA-Accelerated RAN in your research, please cite:

```bibtex
@software{nvidia_aerial_cuda_accelerated_ran,
  title = {NVIDIA Aerial™ CUDA-Accelerated RAN},
  author = {NVIDIA Corporation},
  year = {2025-2026},
  url = {https://github.com/NVIDIA/aerial-cuda-accelerated-ran}
}
```
