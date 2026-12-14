from __future__ import annotations

import functools
import shutil
import subprocess

# Ogg/Opus bitrates (kbit/s) a request may pick with opus_bitrate; 64 when it picks none.
OPUS_BITRATES_KBPS = (64, 96, 128)
OPUS_DEFAULT_KBPS = 64


def _ffmpeg_executable() -> str | None:
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def mp3_export_available() -> bool:
    return _ffmpeg_executable() is not None


@functools.lru_cache(maxsize=4)
def _has_encoder(ffmpeg: str, encoder: str) -> bool:
    try:
        completed = subprocess.run(
            [ffmpeg, '-hide_banner', '-encoders'],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return any(line.split()[1:2] == [encoder] for line in completed.stdout.decode('utf-8', errors='replace').splitlines())


def opus_export_available() -> bool:
    ffmpeg = _ffmpeg_executable()
    return ffmpeg is not None and _has_encoder(ffmpeg, 'libopus')


def _encode(wav_bytes: bytes, *, label: str, codec_args: list[str], timeout_seconds: int) -> bytes:
    if not wav_bytes:
        raise RuntimeError(f'Cannot export empty audio as {label}.')
    ffmpeg = _ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError(f'{label} export requires ffmpeg or imageio-ffmpeg in the runtime environment.')

    completed = subprocess.run(
        [ffmpeg, '-hide_banner', '-loglevel', 'error', '-i', 'pipe:0', '-vn', *codec_args, 'pipe:1'],
        input=wav_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_seconds,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout:
        stderr = completed.stderr.decode('utf-8', errors='replace').strip()
        detail = f': {stderr}' if stderr else ''
        raise RuntimeError(f'FFmpeg {label} export failed{detail}')
    return completed.stdout


def wav_to_mp3(wav_bytes: bytes, *, bitrate: str = '192k', timeout_seconds: int = 120) -> bytes:
    return _encode(
        wav_bytes,
        label='MP3',
        codec_args=['-codec:a', 'libmp3lame', '-b:a', bitrate, '-f', 'mp3'],
        timeout_seconds=timeout_seconds,
    )


def wav_to_opus(wav_bytes: bytes, *, bitrate_kbps: int = OPUS_DEFAULT_KBPS, timeout_seconds: int = 120) -> bytes:
    """Ogg/Opus (RFC 7845), as OpenAI's response_format "opus" delivers it."""
    if bitrate_kbps not in OPUS_BITRATES_KBPS:
        raise ValueError(f'opus_bitrate must be one of {list(OPUS_BITRATES_KBPS)}')
    if not opus_export_available():
        raise RuntimeError('Opus export requires an ffmpeg build with the libopus encoder.')
    return _encode(
        wav_bytes,
        label='Opus',
        codec_args=['-codec:a', 'libopus', '-b:a', f'{bitrate_kbps}k', '-f', 'ogg'],
        timeout_seconds=timeout_seconds,
    )
