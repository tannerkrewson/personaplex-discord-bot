#!/usr/bin/env bash
set -euo pipefail
podman compose logs -f --tail=200
