#!/usr/bin/env bash
set -euo pipefail
podman compose up -d personaplex protocol-adapter
podman compose logs -f personaplex protocol-adapter
