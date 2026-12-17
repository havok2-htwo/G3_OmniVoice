"""Which models this server serves, and which of them a request names.

Only the admin decides what is loaded: settings.loaded_models (persisted, each entry with its own overrides). A request
picks one of those entries by its model id and never makes the server load anything else. The three OmniVoice ids
(AutoVoice, VoiceDesign, Base) are task variants of one checkpoint: one of them in loaded_models serves all three.
"""
from __future__ import annotations

from typing import Any

from collections.abc import Mapping

from .config import MODEL_OVERRIDE_FIELDS, Settings

OMNIVOICE_MODEL_ID = 'k2-fsa/OmniVoice'
OMNIVOICE_AUTO_ALIAS = 'k2-fsa/OmniVoice-AutoVoice'
OMNIVOICE_DESIGN_ALIAS = 'k2-fsa/OmniVoice-VoiceDesign'
OMNIVOICE_BASE_ALIAS = 'k2-fsa/OmniVoice-Base'
OMNIVOICE_ALIASES = (OMNIVOICE_AUTO_ALIAS, OMNIVOICE_DESIGN_ALIAS, OMNIVOICE_BASE_ALIAS)
# OpenAI's own model names (Open WebUI, OpenAI SDKs): they mean "the default model".
GENERIC_MODEL_ALIASES = frozenset({'tts-1', 'tts-1-hd', 'gpt-4o-mini-tts'})


class ModelNotLoadedError(LookupError):
    """A request named a model this server does not serve. Never a reason to load it."""

    def __init__(self, model: str | None, loaded: list[str]) -> None:
        self.model = model or ''
        self.loaded = list(loaded)
        super().__init__(f"model '{self.model}' is not loaded on this server")

    def payload(self) -> dict[str, Any]:
        message = str(self)
        return {
            'error': {
                'code': 'model_not_loaded',
                'message': message,
                'type': 'invalid_request_error',
                'loaded_models': self.loaded,
            },
            # The error field every other error of this API carries.
            'detail': f'{message}; loaded: {", ".join(self.loaded)}',
        }


def checkpoint_key(model_id: str) -> str:
    """The weights behind an id: the OmniVoice aliases share one checkpoint, every other id is its own."""
    return OMNIVOICE_MODEL_ID if model_id in OMNIVOICE_ALIASES else model_id


def _entries(raw: list[Any]) -> list[dict[str, Any]]:
    """The entries as stored (checked when saved: config.clean_loaded_models); a bare id string is an entry too."""
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            item = {'id': item}
        if not isinstance(item, Mapping):
            continue
        model_id = str(item.get('id') or '').strip()
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        entries.append({'id': model_id, **{name: item[name] for name in MODEL_OVERRIDE_FIELDS if item.get(name) is not None}})
    return entries


def loaded_entries(settings: Settings) -> list[dict[str, Any]]:
    """settings.loaded_models with the default model first ([active_model] when none are set, as before the setting)."""
    entries = _entries(getattr(settings, 'loaded_models', None) or [])
    active = settings.active_model or ''
    if not entries:
        return [{'id': active}] if active else []
    default = next((entry for entry in entries if entry['id'] == active), None)
    if default is None and active:
        default = next((entry for entry in entries if checkpoint_key(entry['id']) == checkpoint_key(active)), None)
    if default is None:
        return entries
    return [default, *(entry for entry in entries if entry is not default)]


def loaded_model_ids(settings: Settings) -> list[str]:
    return [entry['id'] for entry in loaded_entries(settings)]


def default_model_id(settings: Settings) -> str:
    ids = loaded_model_ids(settings)
    return ids[0] if ids else (settings.active_model or '')


def model_entry(settings: Settings, model_id: str) -> dict[str, Any] | None:
    return next((entry for entry in loaded_entries(settings) if entry['id'] == model_id), None)


def model_overrides(entry: dict[str, Any] | None) -> dict[str, Any]:
    return {name: entry[name] for name in MODEL_OVERRIDE_FIELDS if entry and name in entry}


def model_settings(settings: Settings, overrides: dict[str, Any]) -> Settings:
    """The settings one model loads and renders with: the global values, its overrides on top."""
    return settings.model_copy(update=overrides) if overrides else settings.model_copy()


def model_setting(settings: Settings, model: str | None, name: str) -> Any:
    """`name` for the entry that serves `model` (its override, else the global value)."""
    entry_id = served_entry(settings, model)
    entry = model_entry(settings, entry_id) if entry_id else None
    if entry is not None and name in entry:
        return entry[name]
    return getattr(settings, name)


def _engine_aliases() -> set[str]:
    """The ids the engines serve by name (the OmniVoice aliases, Ming's and Audio8's clone aliases, Phonon's checkpoint).
    A client set up for another engine names these; the engine that runs serves them with its default, as it did
    before (engines.map_request_model). They never load anything."""
    from .audio8.variants import AUDIO8_VARIANTS
    from .engines import MING_BASE_ALIAS

    return {*OMNIVOICE_ALIASES, MING_BASE_ALIAS, *(variant.base_alias for variant in AUDIO8_VARIANTS.values())}


def served_entry(settings: Settings, model: str | None) -> str | None:
    """The loaded_models entry that serves a request for `model`, or None when no loaded model does.

    Empty -> the default. A loaded id (any case) -> that entry. An OmniVoice alias -> the loaded entry of that checkpoint.
    OpenAI's generic names and the other engines' aliases -> the default. Anything else -> None (refuse, never load)."""
    ids = loaded_model_ids(settings)
    if not ids:
        return None
    requested = (model or '').strip()
    if not requested:
        return ids[0]
    lowered = requested.casefold()
    for model_id in ids:
        if model_id.casefold() == lowered:
            return model_id
    alias = next((name for name in OMNIVOICE_ALIASES if name.casefold() == lowered), None)
    if alias is not None:
        family = next((model_id for model_id in ids if checkpoint_key(model_id) == OMNIVOICE_MODEL_ID), None)
        if family is not None:
            return family
    phonon = str(getattr(settings, 'phonon_model_id', '') or '').casefold()
    if lowered in GENERIC_MODEL_ALIASES or lowered == phonon or lowered in {name.casefold() for name in _engine_aliases()}:
        return ids[0]
    return None


def canonical_model(settings: Settings, model: str | None) -> str | None:
    """`model` as a request keeps it: a loaded id or OmniVoice alias in its own spelling (the alias decides the task
    type), anything else unchanged. Raises ModelNotLoadedError when no loaded model serves it."""
    if model is None or not str(model).strip():
        return None
    requested = str(model).strip()
    entry = served_entry(settings, requested)
    if entry is None:
        raise ModelNotLoadedError(requested, loaded_model_ids(settings))
    lowered = requested.casefold()
    if entry.casefold() == lowered:
        return entry
    return next((name for name in OMNIVOICE_ALIASES if name.casefold() == lowered), requested)


def served_model(settings: Settings, model: str | None) -> str | None:
    """The id the synthesizer runs a request on: an OmniVoice alias of the loaded OmniVoice checkpoint stays itself (it
    only picks the task), everything else becomes the entry that serves it (a client's OmniVoice-Base on a promoted
    local/... default, tts-1, ...). None stays None (the default). An id no loaded model serves comes back unchanged:
    the synthesizer refuses it."""
    if not model:
        return model
    entry = served_entry(settings, model)
    if entry is None:
        return model
    alias = next((name for name in OMNIVOICE_ALIASES if name.casefold() == model.strip().casefold()), None)
    if alias is not None and checkpoint_key(entry) == OMNIVOICE_MODEL_ID:
        return alias
    return entry


def served_ids(settings: Settings, entry_id: str) -> list[str]:
    """The ids a client can use for one loaded entry: the entry, and for the OmniVoice checkpoint its other aliases."""
    if checkpoint_key(entry_id) != OMNIVOICE_MODEL_ID:
        return [entry_id]
    return [entry_id, *(alias for alias in OMNIVOICE_ALIASES if alias != entry_id)]
