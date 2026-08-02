# Upstream versions

Pinned submodules and their exact commits. Update this file whenever a submodule is bumped.

## vendor/personaplex

- Repository: https://github.com/NVIDIA/personaplex
- Commit: `3428dfd95309a7f3c84fd93259ded0f810d1ff91`
- Role: protocol and behavior reference; official model checkpoint definition and Mimi/Moshi runtime.

## vendor/ComfyUI_PersonaPlexMF

- Repository: https://github.com/squarewulf/ComfyUI_PersonaPlexMF
- Commit: `3607fa0e1b9e94a924b58962bd6a39f6c3e6a0c6`
- Role: community quantized (bitsandbytes 8-bit) PersonaPlex implementation; candidate loader/server code for the GPU container.

## Reference client (behavioral, not vendored)

- LiveKit NVIDIA plugin (`livekit-plugins-nvidia[personaplex]`): used as a behavioral reference for the native PersonaPlex WebSocket client protocol. Not committed; see `diagnostics/livekit-personaplex-protocol.txt`.
