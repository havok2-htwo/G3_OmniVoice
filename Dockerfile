# syntax=docker/dockerfile:1.7
#
# G3 OmniVoice TTS Server — GPU text-to-speech / voice-cloning service.
# Target host: Linux + NVIDIA driver + nvidia-container-toolkit (RTX 5090 / sm_120 OK).
# The image ships NO models: k2-fsa/OmniVoice (~3 GB) is downloaded from Hugging Face
# into the mounted /app/models volume on first boot (OMNIVOICE_TTS_ALLOW_MODEL_DOWNLOADS=true).

############################  1) Frontend build  ############################
FROM node:22-bookworm-slim AS frontend
WORKDIR /build/frontend

# Install deps from the lockfile first (better layer caching). Vite 7 needs Node >=20.19.
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

# Build the multi-page dashboard (index/admin/demo) -> /build/frontend/dist
COPY frontend/ ./
RUN npm run build


############################  2) Python runtime  ############################
FROM python:3.12-slim-bookworm AS runtime

# FlashInfer packed attention for OmniVoice (upstream omnivoice_flashinfer). On by default
# for the Linux image; build with --build-arg ENABLE_FLASHINFER=false to leave it out.
ARG ENABLE_FLASHINFER=true

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/models/.hf \
    # Server config (env_prefix OMNIVOICE_TTS_). Paths match the editable-install
    # PROJECT_ROOT (=/app), so the frontend/dist default resolves correctly too.
    OMNIVOICE_TTS_HOST=0.0.0.0 \
    OMNIVOICE_TTS_PORT=8091 \
    # The TTS engine (omnivoice / ming / audio8_* / phonon) is saved in /app/data/runtime_settings.json and
    # switched live in the admin UI; set OMNIVOICE_TTS_RUNTIME_BACKEND at run time only to pin one.
    OMNIVOICE_TTS_MODELS_ROOT_DIR=/app/models \
    OMNIVOICE_TTS_DATA_DIR=/app/data \
    OMNIVOICE_TTS_ALLOW_MODEL_DOWNLOADS=true \
    # Trim the CUDA caching-allocator reserved pool (lower idle VRAM; shares the GPU
    # with the Whisper container). expandable_segments is fine on Linux.
    PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:256 \
    # numpy/scipy OpenBLAS would start one thread per core, each with its own buffer;
    # inference runs in torch, so cap it (torch intra-op threads are not affected).
    OPENBLAS_NUM_THREADS=4 \
    # Load the model in fp16 and patch it with FlashInfer when the wheels below are
    # installed. The server skips torch.compile for that path and falls back to
    # attention_implementation (sdpa, bf16, compile) if FlashInfer cannot load or its
    # smoke-test generation fails; the effective backend shows in /api/admin/settings.
    OMNIVOICE_TTS_ENABLE_FLASHINFER=${ENABLE_FLASHINFER}

# System libraries:
#   ffmpeg         -> audio container decode (imageio-ffmpeg also bundles a binary)
#   libsndfile1    -> soundfile
#   build-essential-> g++/gcc toolchain torch.compile / Inductor needs when compile_model is
#                     enabled; without it compile silently falls back to eager (suppress_errors),
#                     so ship it to get the real speedup on GPU.
#   curl           -> container HEALTHCHECK
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        build-essential \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch CUDA 13.0 wheels — the exact known-good stack from requirements-lock.txt.
# (Linux Triton for torch.compile is pulled in automatically as a torch dependency;
#  compile_model defaults to on; build-essential above lets Inductor compile, and the
#  first request after a cold start pays the one-time compile cost.)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip setuptools wheel && \
    pip install --index-url https://download.pytorch.org/whl/cu130 \
        torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0

# Backend package. Editable install keeps config.py's PROJECT_ROOT resolving to /app
# (parents[3] of backend/src/omnivoice_tts_server/config.py) — matching start_server.bat —
# so DEFAULT_FRONTEND_DIST = /app/frontend/dist works out of the box.
#
# This pulls omnivoice (upstream master 08be0b4 via its GitHub archive URL, so no git is
# needed in the image), kernels, transformers, etc. Without pins those float to the
# newest PyPI release, which does NOT reproduce the machine-verified stack (the fp8/kernels/
# transformers combo is version-sensitive). So constrain the whole dependency set with
# requirements-lock.txt via -c (NOT -r: the lock is a Windows conda snapshot pinning
# triton-windows and +cu130 torch, which -r would try to install and fail on). As a
# constraints file it only caps versions of packages actually pulled — forcing
# transformers==5.10.2, huggingface_hub==1.18.0, accelerate==1.13.0, tokenizers==0.22.2,
# kernels==0.14.1, numpy==2.4.4, ... — while the Windows-only lines stay inert and the
# already-installed +cu130 torch trio (above) satisfies its pins untouched.
#
# [ming] adds the Ming-3.0-tts engine's dependencies (onnxruntime CPU for the CAM++
# speaker encoder, soxr). Its weights are not in the image: put them into the models volume
# (models/Ming-3.0-tts-0.5b) or download them from the admin UI after switching to Ming.
# [phonon] adds ptts, the Gradium Phonon runtime. Its checkpoint is gated and CC-BY-NC-4.0, so
# it is never in the image either: put it into the models volume (models/phonon-40m-multilingual).
# [audio8] adds the Audio8 CPU engine's dependencies (onnxruntime, onnx, tokenizers) and soxr. Its
# weights are not in the image either: download them from the admin UI (pinned revisions).
COPY backend/ ./backend/
COPY requirements-lock.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -e "./backend[ming,phonon,audio8]" \
        -c requirements-lock.txt \
        --extra-index-url https://download.pytorch.org/whl/cu130

# FlashInfer 0.6.15.post1 is the version upstream OmniVoice validated. flashinfer-python is a
# py3-none-any wheel binding through tvm-ffi (no torch ABI pin, fine with torch 2.10);
# flashinfer-jit-cache ships the precompiled cu130 kernels, so no nvcc is needed as long as
# the kernels OmniVoice uses (fp16 ragged prefill head_dim 128, rmsnorm, rope, silu_and_mul)
# are in the cache. If one is missing, its JIT build fails without a CUDA toolkit and the
# server falls back to SDPA (see above); use an nvidia/cuda:13.0-devel base to JIT instead.
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "$ENABLE_FLASHINFER" = "true" ]; then \
        pip install "flashinfer-python[cu13]==0.6.15.post1" "flashinfer-jit-cache==0.6.15.post1+cu130" \
            -c requirements-lock.txt \
            --extra-index-url https://flashinfer.ai/whl/cu130/ ; \
    fi

# Built frontend + helper tools.
COPY --from=frontend /build/frontend/dist ./frontend/dist
COPY tools/ ./tools/

# Thin entrypoint: admin access is the username/password login (default admin/admin, forced
# change on first login); client API keys are optional and created in the admin UI.
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

# Run as non-root; pre-own the volume mountpoints so named volumes inherit ownership.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/models /app/data /app/frontend \
    && chown -R app:app /app
USER app

# 18091: optional HTTPS port (G3_TLS_ENABLED=1, off by default)
EXPOSE 8091 18091
VOLUME ["/app/models", "/app/data"]

# First boot downloads ~3 GB + warms up the model, so allow a long startup grace period.
HEALTHCHECK --interval=30s --timeout=5s --start-period=1800s --retries=5 \
    CMD curl -fsS http://localhost:8091/openapi.json >/dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python", "-u", "-m", "omnivoice_tts_server.main"]
