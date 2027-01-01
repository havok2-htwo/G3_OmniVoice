"""Which model the language-model calls name: the one that is loaded at ``vllm_base_url`` right now.

``vllm_model`` empty or ``auto`` (the default) means the first model of ``/v1/models``. The list is asked again for every
speech request with a table to narrate and every sentence generation, so a model change at the LLM server needs nothing
here. A model picked by hand counts while that server lists it; once it is gone the loaded model is used, because the call
could only end in a 404.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger('omnivoice_tts_server.llm_model')

AUTO_MODEL = 'auto'

# The last list of every server, for the moments it does not answer in time.
_LAST_LISTED: dict[str, list[str]] = {}


def picked_model(value: Any) -> str:
    """The model picked by hand, or '' for the automatic choice (empty or 'auto')."""
    name = str(value or '').strip()
    return '' if name.lower() == AUTO_MODEL else name


def listed_models(payload: Any) -> list[str]:
    """The model names of a ``/v1/models`` answer, in its order and without repeats."""
    items = payload.get('data') if isinstance(payload, dict) else None
    names = (str(item.get('id') or item.get('model') or '').strip() for item in items or [] if isinstance(item, dict))
    return list(dict.fromkeys(name for name in names if name))


async def current_model(client: httpx.AsyncClient, base_url: str, picked: Any = '', *, timeout: float = 15) -> str:
    """The model to name in a call to ``base_url``."""
    name = picked_model(picked)
    try:
        response = await client.get(f'{base_url}/v1/models', timeout=timeout)
        response.raise_for_status()
        listed = _LAST_LISTED[base_url] = listed_models(response.json())
    except Exception:
        listed = _LAST_LISTED.get(base_url, [])
        if not name and not listed:
            raise
    if name and (name in listed or not listed):  # without any list the picked name is all there is
        return name
    if not listed:
        raise RuntimeError('The LLM server lists no model at /v1/models.')
    if name:
        logger.warning('The picked LLM model %s is not loaded at %s; using %s.', name, base_url, listed[0])
    return listed[0]
