<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# gpu3GPPChan documentation

This directory contains the Fern documentation site for gpu3GPPChan. The
implementation lives in `simulators/channels/gpu3GPPChan/`.

- `pages/` contains the overview, installation, user guide, API reference,
  tutorials, calibration and performance methodology.
- `assets/` contains the site's images and logos.
- `figures/` contains calibration CDFs, TDL/CDL verification, scaling plots and
  machine-readable measurement records.
- `../test/run_scaling.py` runs the documented GPU scaling matrix and
  preserves inputs, logs, timing summaries and sampled memory usage.
- `fern/docs.yml` defines the navigation and site appearance.
  `fern/fern.config.json` pins the Fern CLI version.

The Overview group follows Aerial LLS: Overview, Installation, Capabilities and
Architecture. Quickstart lives under Tutorials. The site also follows its format: a shared reading width,
NVIDIA typography, icon navigation, overview cards and selectable installation
methods. Local styles live in `assets/handbook.css`.

The site configuration uses the NVIDIA Fern organization. The configured
instance name does not imply that a production site has been published.
Production publishing is not automated.

## Validate locally

Install Node.js 22 or newer and npm. From the SDK root, run:

```bash
cd simulators/channels/gpu3GPPChan/docs
npx --yes fern-api@5.201.0 check --local --warnings
```

Local validation does not require publishing. Without Fern authentication, the
remote redirects check is skipped.

## Preview locally

From this directory, run:

```bash
npx --yes fern-api@5.201.0 docs dev --port 3188
```

Open `http://localhost:3188/overview` when the command reports that the server
is ready. Keep the terminal running. Press Ctrl+C to stop the preview. The first
run downloads Fern's preview bundle. Local preview does not publish the site.

If the preview runs on a remote server, open another terminal on your local
computer and forward the port using the SSH alias you normally use for that
server:

```bash
ssh -N -L 3188:127.0.0.1:3188 <server-alias>
```

Keep that SSH connection running, then open `http://localhost:3188/overview`
in your local browser. If local port 3188 is already in use, change the first
port to 3189 and open `http://localhost:3189/overview` instead.

## Notes on tutorials and API reference

The site includes a feature-coverage table, calibration figures, KS comparisons, runnable tutorials and measured runtime/memory scaling with a reproducible protocol. Interpret the
results using the stated scenario and measurement limits. The API section includes wrapper descriptions,
configuration tables, and native operations. Review the API reference when the
implementation changes.

The NVIDIA wordmark SVGs in `assets/` are the same public assets used by the
Aerial LLS documentation: [black wordmark](https://www.nvidia.com/content/dam/en-zz/Solutions/about-nvidia/nvidia-brochure/images/nvidia-logo-black.svg)
and [white wordmark](https://www.nvidia.com/content/dam/en-zz/Solutions/about-nvidia/nvidia-brochure/images/nvidia-logo-white.svg).
