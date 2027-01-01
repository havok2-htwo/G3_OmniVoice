"""Decode an inline reference at the API boundary, before it reaches any engine."""
from __future__ import annotations

import base64
import binascii
import io

import soundfile

WAV_DATA_URL_PREFIX = 'data:audio/wav;base64,'
MAX_REFERENCE_BYTES = 1_000_000
MAX_REFERENCE_SECONDS = 10
MAX_BASE64_CHARS = 4 * ((MAX_REFERENCE_BYTES + 2) // 3)


def decode_reference_audio(value: object) -> bytes:
    if not isinstance(value, str) or not value.startswith(WAV_DATA_URL_PREFIX):
        raise ValueError('ref_audio must be a data:audio/wav;base64, URL. File paths and remote URLs are not accepted.')
    if len(value) > len(WAV_DATA_URL_PREFIX) + MAX_BASE64_CHARS:
        raise ValueError('ref_audio must be at most 1 MB (1,000,000 decoded bytes).')
    try:
        raw = base64.b64decode(value[len(WAV_DATA_URL_PREFIX):], validate=True)
    except (binascii.Error, ValueError):
        raise ValueError('ref_audio must contain valid base64 audio.') from None
    if len(raw) > MAX_REFERENCE_BYTES:
        raise ValueError('ref_audio must be at most 1 MB (1,000,000 decoded bytes).')

    invalid_wav = 'ref_audio must contain a complete WAV recording.'
    if raw[:4] != b'RIFF' or raw[8:12] != b'WAVE' or int.from_bytes(raw[4:8], 'little') + 8 > len(raw):
        raise ValueError(invalid_wav)
    try:
        info = soundfile.info(io.BytesIO(raw))
    except (RuntimeError, ValueError):
        raise ValueError(invalid_wav) from None
    if info.format not in {'WAV', 'WAVEX'} or info.frames <= 0 or info.samplerate <= 0:
        raise ValueError(invalid_wav)
    if info.frames > MAX_REFERENCE_SECONDS * info.samplerate:
        raise ValueError('ref_audio must be at most 10 seconds long.')
    return raw
