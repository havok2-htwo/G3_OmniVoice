"""Incremental Ogg/Opus (RFC 7845) for the streaming routes.

Each stream gets its own encoder that turns s16le mono PCM, as the engine produces it, into Ogg pages with one Opus
packet (20 ms) per page, handed on as soon as the packet exists. A clean end writes the last page with the
end-of-stream flag; an abort stops without it, so a stream lacking that flag was cut.

Two encoders, the first one available wins:
- PyAV (`av`, libopus in process): every complete 20 ms frame becomes a packet at once (about 0.1 ms), paged by
  `OggOpusWriter` here. Nothing but the unfinished frame is held back.
- ffmpeg with libopus as a child process (the fallback where `av` is missing): started before the first audio exists,
  so its start-up never delays the first sound, but its pipeline holds about 40 ms of audio back. Its PCM reader hands
  on 1/10 s of input at a time (rounded to a power of two), so the input is declared at a tenth of the real rate and
  `asetrate` restores the real one (no resampling, only the timestamps); that shrinks the step to about 10 ms.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import random
import struct
import subprocess
import threading
from typing import Any

from .audio_export import OPUS_BITRATES_KBPS, OPUS_DEFAULT_KBPS, _ffmpeg_executable, opus_export_available

LOGGER = logging.getLogger(__name__)

OGG_OPUS_CONTENT_TYPE = 'audio/ogg; codecs=opus'
OPUS_FRAME_MS = 20
# Ogg header_type flag of the page that ends the logical stream.
OGG_EOS_FLAG = 0x04


# Input rates libopus takes as they are; any other rate is resampled to 48 kHz first.
LIBOPUS_RATES = (8000, 12000, 16000, 24000, 48000)
OPUS_GRANULE_RATE = 48000


@functools.lru_cache(maxsize=1)
def av_opus_available() -> bool:
    try:
        import av
    except Exception:
        return False
    try:
        return 'libopus' in av.codecs_available
    except Exception:
        return False


def opus_stream_available() -> bool:
    return av_opus_available() or opus_export_available()


def stream_formats() -> list[str]:
    """What a stream request may name as response_format (other formats stream as PCM, as before)."""
    return ['pcm', 'opus'] if opus_stream_available() else ['pcm']


def wants_opus_stream(response_format: str | None) -> bool:
    return (response_format or '').strip().lower() == 'opus'


class OggPageSplitter:
    """Cuts a byte stream into whole Ogg pages (pages may arrive split across pipe reads)."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.eos_seen = False

    def push(self, data: bytes) -> list[bytes]:
        self._buffer.extend(data)
        pages: list[bytes] = []
        while True:
            if len(self._buffer) < 27:
                break
            if self._buffer[:4] != b'OggS':
                raise ValueError('ffmpeg wrote something other than an Ogg page')
            segments = self._buffer[26]
            if len(self._buffer) < 27 + segments:
                break
            length = 27 + segments + sum(self._buffer[27 : 27 + segments])
            if len(self._buffer) < length:
                break
            page = bytes(self._buffer[:length])
            del self._buffer[:length]
            if page[5] & OGG_EOS_FLAG:
                self.eos_seen = True
            pages.append(page)
        return pages

    @property
    def pending_bytes(self) -> int:
        return len(self._buffer)


def ogg_page_granule(page: bytes) -> int:
    return struct.unpack('<q', page[6:14])[0]


class OggOpusStreamEncoder:
    """PCM in (write), whole Ogg pages out (the `on_pages` callback, called on the event loop).

    `on_end(clean)` fires once on the loop after the last page: clean=True when ffmpeg finished after `finish()` and
    wrote the end-of-stream page, False after `abort()`, a crash or a write error."""

    def __init__(
        self,
        *,
        sample_rate: int,
        bitrate_kbps: int = OPUS_DEFAULT_KBPS,
        channels: int = 1,
        loop: asyncio.AbstractEventLoop,
        on_pages: Any,
        on_end: Any,
    ) -> None:
        if bitrate_kbps not in OPUS_BITRATES_KBPS:
            raise ValueError(f'opus_bitrate must be one of {list(OPUS_BITRATES_KBPS)}')
        self.sample_rate = int(sample_rate)
        self.bitrate_kbps = bitrate_kbps
        self.channels = channels
        self._loop = loop
        self._on_pages = on_pages
        self._on_end = on_end
        self._process: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        # Set by discard(): the reader then reports nothing more (a replaced encoder stays silent).
        self._silenced = False
        self._aborted = False
        self._finishing = False
        self._write_lock = asyncio.Lock()
        self.pages_out = 0

    def _command(self) -> list[str]:
        ffmpeg = _ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError('Opus streaming requires ffmpeg or imageio-ffmpeg in the runtime environment.')
        rate = self.sample_rate
        # The tenth-rate input (see the module note) only where the rate divides evenly.
        declared, rate_filter = (rate // 10, ['-af', f'asetrate={rate}']) if rate % 10 == 0 else (rate, [])
        return [
            ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-probesize', '32', '-analyzeduration', '0', '-fflags', 'nobuffer',
            '-f', 's16le', '-ar', str(declared), '-ac', str(self.channels), '-i', 'pipe:0',
            *rate_filter,
            '-c:a', 'libopus', '-b:a', f'{self.bitrate_kbps}k', '-frame_duration', str(OPUS_FRAME_MS),
            '-map_metadata', '-1', '-fflags', '+bitexact', '-flags:a', '+bitexact',
            # One packet per page (page_duration is in microseconds), each page written out at once.
            '-f', 'ogg', '-page_duration', str(OPUS_FRAME_MS * 1000), '-flush_packets', '1',
            'pipe:1',
        ]

    def start(self) -> None:
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0
        self._process = subprocess.Popen(
            self._command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=creationflags,
        )
        self._reader = threading.Thread(target=self._read_loop, name='opus-stream-reader', daemon=True)
        self._reader.start()

    def _report(self, callback: Any, *args: Any) -> None:
        if self._silenced:
            return
        try:
            self._loop.call_soon_threadsafe(callback, *args)
        except RuntimeError:
            # The loop is closed (server shutdown): nobody waits for this stream any more.
            pass

    def _read_loop(self) -> None:
        process = self._process
        assert process is not None and process.stdout is not None
        splitter = OggPageSplitter()
        broken = False
        try:
            while True:
                data = process.stdout.read(65536)
                if not data:
                    break
                if broken:
                    continue
                try:
                    pages = splitter.push(data)
                except ValueError:
                    LOGGER.warning('Opus stream: ffmpeg output is not Ogg; stream ends without its last page')
                    broken = True
                    continue
                if pages:
                    self.pages_out += len(pages)
                    self._report(self._on_pages, pages)
        except (OSError, ValueError):
            broken = True
        returncode = process.wait()
        stderr = b''
        try:
            stderr = process.stderr.read() if process.stderr else b''
        except (OSError, ValueError):
            pass
        clean = not broken and not self._aborted and self._finishing and returncode == 0 and splitter.eos_seen
        if not clean and not self._aborted and not self._silenced:
            LOGGER.warning(
                'Opus stream encoder ended unclean (exit %s): %s',
                returncode,
                stderr.decode('utf-8', errors='replace').strip()[:300],
            )
        self._report(self._on_end, clean)

    def _write_blocking(self, pcm: bytes) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise BrokenPipeError('encoder not running')
        process.stdin.write(pcm)

    async def write(self, pcm: bytes) -> None:
        """Hand PCM to ffmpeg. The pipe write may block while ffmpeg is busy, so it runs off the loop."""
        if not pcm or self._aborted or self._finishing:
            return
        async with self._write_lock:
            try:
                await asyncio.to_thread(self._write_blocking, pcm)
            except (BrokenPipeError, OSError, ValueError):
                self.abort()

    async def finish(self) -> None:
        """No more PCM: ffmpeg encodes the rest and writes the end-of-stream page, then on_end(True) follows."""
        if self._aborted or self._finishing:
            return
        self._finishing = True
        async with self._write_lock:
            process = self._process
            if process is not None and process.stdin is not None:
                try:
                    await asyncio.to_thread(process.stdin.close)
                except (OSError, ValueError):
                    self.abort()

    def abort(self) -> None:
        """Stop at once: kill ffmpeg (no end-of-stream page). on_end(False) follows unless the encoder is discarded."""
        self._aborted = True
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            try:
                process.kill()
            except OSError:
                pass
        for pipe in (process.stdin,):
            try:
                if pipe is not None:
                    pipe.close()
            except (OSError, ValueError):
                pass

    def discard(self) -> None:
        """Abort and report nothing more (the encoder is replaced or its stream is already over)."""
        self._silenced = True
        self.abort()

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None


_OGG_CRC_TABLE: list[int] = []
for _byte in range(256):
    _crc = _byte << 24
    for _ in range(8):
        _crc = ((_crc << 1) ^ 0x04C11DB7) if _crc & 0x80000000 else (_crc << 1)
    _OGG_CRC_TABLE.append(_crc & 0xFFFFFFFF)


def ogg_crc(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ _OGG_CRC_TABLE[((crc >> 24) & 0xFF) ^ byte]
    return crc


class OggOpusWriter:
    """Pages for one logical Ogg stream: one packet per page, page numbers, CRC (RFC 3533)."""

    def __init__(self, serial: int | None = None) -> None:
        self.serial = random.getrandbits(32) if serial is None else serial
        self.sequence = 0

    def page(self, packet: bytes, *, granule: int, bos: bool = False, eos: bool = False) -> bytes:
        lacing = [255] * (len(packet) // 255) + [len(packet) % 255]
        if len(lacing) > 255:
            raise ValueError('packet too large for one Ogg page')
        flags = (0x02 if bos else 0) | (OGG_EOS_FLAG if eos else 0)
        header = struct.pack('<4sBBqIIIB', b'OggS', 0, flags, granule, self.serial, self.sequence, 0, len(lacing))
        page = bytearray(header + bytes(lacing) + packet)
        struct.pack_into('<I', page, 22, ogg_crc(bytes(page)))
        self.sequence += 1
        return bytes(page)


def opus_tags(vendor: str = 'omnivoice') -> bytes:
    raw = vendor.encode('utf-8')
    return b'OpusTags' + struct.pack('<I', len(raw)) + raw + struct.pack('<I', 0)


class AvOpusStreamEncoder:
    """libopus through PyAV, in process: same interface as OggOpusStreamEncoder (write / finish / abort / discard).

    The header pages go out with the first audio, so a stream that never gets audio sends nothing before its end."""

    def __init__(
        self,
        *,
        sample_rate: int,
        bitrate_kbps: int = OPUS_DEFAULT_KBPS,
        channels: int = 1,
        loop: asyncio.AbstractEventLoop,
        on_pages: Any,
        on_end: Any,
    ) -> None:
        if bitrate_kbps not in OPUS_BITRATES_KBPS:
            raise ValueError(f'opus_bitrate must be one of {list(OPUS_BITRATES_KBPS)}')
        if channels != 1:
            raise ValueError('Opus streaming is mono')
        self.sample_rate = int(sample_rate)
        self.bitrate_kbps = bitrate_kbps
        self._loop = loop
        self._on_pages = on_pages
        self._on_end = on_end
        self._codec: Any = None
        self._resampler: Any = None
        self._writer = OggOpusWriter()
        self._headers_sent = False
        self._ended = False
        self._silenced = False
        self._samples_in = 0  # real samples given to the codec, at its rate (padding not counted)
        self._pts = 0
        self._packets = 0
        self._remainder = b''
        self.pages_out = 0

    def start(self) -> None:
        import av

        rate = self.sample_rate if self.sample_rate in LIBOPUS_RATES else OPUS_GRANULE_RATE
        codec = av.CodecContext.create('libopus', 'w')
        codec.sample_rate = rate
        codec.layout = 'mono'
        codec.format = 's16'
        codec.bit_rate = self.bitrate_kbps * 1000
        codec.options = {'frame_duration': str(OPUS_FRAME_MS), 'application': 'audio'}
        codec.open()
        if rate != self.sample_rate:
            self._resampler = av.AudioResampler(format='s16', layout='mono', rate=rate)
        self._codec = codec
        self._codec_rate = rate
        self._frame_samples = codec.frame_size or rate * OPUS_FRAME_MS // 1000
        head = bytes(codec.extradata or b'')
        if head[:8] != b'OpusHead':
            raise RuntimeError('libopus gave no OpusHead')
        self._head = head
        self._pre_skip = struct.unpack('<H', head[10:12])[0]

    @property
    def running(self) -> bool:
        return self._codec is not None and not self._ended

    def _emit(self, pages: list[bytes]) -> None:
        if pages and not self._silenced:
            self.pages_out += len(pages)
            self._on_pages(pages)

    def _end(self, clean: bool) -> None:
        if self._ended:
            return
        self._ended = True
        self._codec = None
        if not self._silenced:
            self._on_end(clean)

    def _header_pages(self) -> list[bytes]:
        if self._headers_sent:
            return []
        self._headers_sent = True
        return [self._writer.page(self._head, granule=0, bos=True), self._writer.page(opus_tags(), granule=0)]

    def _at_codec_rate(self, pcm: bytes, *, flush: bool = False) -> bytes:
        """s16 mono at the codec's rate (resampled only for rates libopus does not take)."""
        if self._resampler is None:
            return pcm
        import av
        import numpy as np

        frames: list[Any] = []
        samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype='<i2')
        if len(samples):
            frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format='s16', layout='mono')
            frame.sample_rate = self.sample_rate
            frames.extend(self._resampler.resample(frame))
        if flush:
            frames.extend(self._resampler.resample(None))
        return b''.join(frame.to_ndarray().astype('<i2').tobytes() for frame in frames)

    def _encode(self, data: bytes, *, flush: bool = False) -> list[bytes]:
        """Whole 20 ms frames into libopus; the rest waits for more audio. flush pads the rest (the last granule
        trims the padding again) and drains the codec."""
        import av
        import numpy as np

        data = self._remainder + data
        frame_bytes = 2 * self._frame_samples
        if flush:
            self._samples_in += len(data) // 2
            if len(data) % frame_bytes:
                data += b'\0' * (frame_bytes - len(data) % frame_bytes)
            self._remainder = b''
        else:
            usable = len(data) - len(data) % frame_bytes
            data, self._remainder = data[:usable], data[usable:]
            self._samples_in += len(data) // 2
        packets: list[bytes] = []
        if data:
            frame = av.AudioFrame.from_ndarray(np.frombuffer(data, dtype='<i2').reshape(1, -1), format='s16', layout='mono')
            frame.sample_rate = self._codec_rate
            frame.pts = self._pts
            self._pts += len(data) // 2
            packets.extend(bytes(packet) for packet in self._codec.encode(frame))
        if flush:
            packets.extend(bytes(packet) for packet in self._codec.encode(None))
        return packets

    def _pages(self, packets: list[bytes], *, last: bool = False) -> list[bytes]:
        # The headers go out with the first packet: a write that gave none (a piece shorter than a frame, or the
        # resampler still holding it) sends nothing yet, so finish() can still end a stream without audio.
        pages = self._header_pages() if packets else []
        frame_48k = OPUS_GRANULE_RATE * OPUS_FRAME_MS // 1000
        end = None
        if last:
            # End trimming (RFC 7845 4.4): the last granule names where the real audio ends (pre-skip included).
            # The final packets come from the padding and the codec's look-ahead; one that starts past the end
            # holds nothing to play and is left out, so only the last page's granule lies inside its packet.
            end = self._pre_skip + self._samples_in * OPUS_GRANULE_RATE // self._codec_rate
            packets = [packet for index, packet in enumerate(packets) if (self._packets + index) * frame_48k < end]
        for index, packet in enumerate(packets):
            self._packets += 1
            granule = self._packets * frame_48k
            is_last = last and index == len(packets) - 1
            if end is not None:
                granule = min(granule, end)
            pages.append(self._writer.page(packet, granule=granule, eos=is_last))
        return pages

    async def write(self, pcm: bytes) -> None:
        if not pcm or self._ended:
            return
        try:
            self._emit(self._pages(self._encode(self._at_codec_rate(pcm))))
        except Exception:
            LOGGER.warning('Opus stream: libopus encoding failed', exc_info=True)
            self.abort()

    async def finish(self) -> None:
        if self._ended:
            return
        try:
            packets = self._encode(self._at_codec_rate(b'', flush=True), flush=True)
            if packets:
                self._emit(self._pages(packets, last=True))
            elif not self._headers_sent:
                # No audio at all: the stream is only its headers, and the second one ends it.
                self._headers_sent = True
                head = self._writer.page(self._head, granule=0, bos=True)
                self._emit([head, self._writer.page(opus_tags(), granule=0, eos=True)])
            else:
                # Audio pages went out but the drain gave no last packet: no page can carry the end flag.
                LOGGER.warning('Opus stream: libopus gave no last packet; stream ends without its end page')
                self._end(False)
                return
        except Exception:
            LOGGER.warning('Opus stream: libopus flush failed', exc_info=True)
            self._end(False)
            return
        self._end(True)

    def abort(self) -> None:
        self._end(False)

    def discard(self) -> None:
        self._silenced = True
        self._end(False)


def _discard_started_encoder(starting: asyncio.Future) -> None:
    if not starting.cancelled() and starting.exception() is None:
        starting.result().discard()


class OpusStreamSession:
    """One stream's encoder plus the queue its output lands in, for the HTTP handlers.

    Built when the request is accepted (no resources yet); `open()` starts the encoder when the response body starts,
    so a body that never runs leaves no ffmpeg behind, and the start-up still happens before the job's first audio.
    `output` yields ('pages', list[bytes]) while audio is encoded and exactly one ('end', clean) last. Should the
    first audio carry another sample rate than expected, the idle encoder is replaced (its start-up then delays the
    first page once)."""

    def __init__(self, *, sample_rate: int, bitrate_kbps: int | None) -> None:
        self.expected_sample_rate = int(sample_rate)
        self.bitrate_kbps = bitrate_kbps or OPUS_DEFAULT_KBPS
        self.output: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._encoder: AvOpusStreamEncoder | OggOpusStreamEncoder | None = None
        self._audio_started = False
        self._closed = False
        # Set by the event feeder (NDJSON): what to send once the encoder has delivered its last page.
        self.terminal_event: dict[str, Any] | None = None

    def _new_encoder(self, sample_rate: int, loop: asyncio.AbstractEventLoop) -> AvOpusStreamEncoder | OggOpusStreamEncoder:
        encoder_type = AvOpusStreamEncoder if av_opus_available() else OggOpusStreamEncoder
        encoder = encoder_type(
            sample_rate=sample_rate,
            bitrate_kbps=self.bitrate_kbps,
            loop=loop,
            on_pages=lambda pages: self.output.put_nowait(('pages', pages)),
            on_end=lambda clean: self.output.put_nowait(('end', clean)),
        )
        encoder.start()
        return encoder

    async def _start_encoder(self, sample_rate: int) -> None:
        starting = asyncio.ensure_future(asyncio.to_thread(self._new_encoder, sample_rate, asyncio.get_running_loop()))
        try:
            encoder = await asyncio.shield(starting)
        except asyncio.CancelledError:
            # The client left during the start-up (the response task is cancelled): the thread still finishes it,
            # and nobody would keep that encoder (an ffmpeg would wait on its stdin forever). Stop it once it exists.
            starting.add_done_callback(_discard_started_encoder)
            raise
        if self._closed:
            encoder.discard()
            return
        self._encoder = encoder

    async def open(self) -> None:
        """Start the encoder (raises when it cannot start)."""
        if self._encoder is None and not self._closed:
            await self._start_encoder(self.expected_sample_rate)

    async def write(self, pcm: bytes, sample_rate: int | None) -> None:
        if self._closed or self._encoder is None or not pcm:
            return
        rate = int(sample_rate or 0)
        if rate and rate != self._encoder.sample_rate:
            if self._audio_started:
                LOGGER.warning('Opus stream: sample rate changed mid-stream (%s -> %s Hz)', self._encoder.sample_rate, rate)
            else:
                self._encoder.discard()
                self._encoder = None
                await self._start_encoder(rate)
                if self._encoder is None:
                    return
        self._audio_started = True
        await self._encoder.write(pcm)

    async def finish(self) -> None:
        if self._encoder is not None:
            await self._encoder.finish()

    def abort(self) -> None:
        if self._encoder is not None:
            self._encoder.abort()
        elif not self._closed:
            self.output.put_nowait(('end', False))

    def close(self) -> None:
        """The handler is done with this stream: kill ffmpeg if it still runs, report nothing more."""
        self._closed = True
        if self._encoder is not None:
            self._encoder.discard()
