#!/usr/bin/env bash
set -euo pipefail
podman compose up -d
podman compose ps
