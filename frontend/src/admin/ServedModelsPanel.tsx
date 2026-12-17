import { useEffect, useMemo, useState } from "react";
import { formatMibAsGb, type LoadedModelEntry, type LoadedModelState, type ModelDownloadStatus, type RuntimeDeviceInfo, type ServerSettings } from "../shared/api";

const BOOLEAN_FIELDS = new Set(["enable_flashinfer", "compile_model", "packed_cfg"]);
const INTEGER_FIELDS = new Set(["cuda_graph_max_rows", "packed_length_bucket", "num_step", "max_batch_size", "vram_budget_mb"]);
const DTYPES = ["float16", "bfloat16", "float32", "fp8"];
/** Precisions that compute in bf16: a card before Ampere (compute capability < 8.0) cannot run them. */
const BF16_DTYPES = new Set(["bfloat16", "fp8"]);

function lacksBf16(device: RuntimeDeviceInfo | undefined): boolean {
  const major = Number.parseInt(String(device?.compute_capability ?? "").split(".")[0], 10);
  return Number.isFinite(major) && major < 8;
}
const ATTENTION = ["sdpa", "flex_attention", "eager"];

const FIELD_LABELS: Record<string, string> = {
  preferred_device: "Device",
  torch_dtype: "Precision",
  attention_implementation: "Attention",
  enable_flashinfer: "FlashInfer",
  compile_model: "torch.compile",
  packed_cfg: "Packed CFG",
  cuda_graph_max_rows: "CUDA graph rows",
  packed_length_bucket: "Length bucket",
  num_step: "Steps",
  guidance_scale: "Guidance",
  t_shift: "t-shift",
  position_temperature: "Position temp.",
  class_temperature: "Class temp.",
  max_batch_size: "Max batch",
  vram_budget_mb: "VRAM budget (MB)",
};

function stateBadge(state: LoadedModelState | undefined) {
  if (!state) return <span className="badge plain">Not loaded</span>;
  if (state.state === "ready") return <span className="badge ok">Loaded</span>;
  if (state.state === "loading") return <span className="badge warn">Loading…</span>;
  if (state.state === "failed") return <span className="badge danger" title={state.error ?? ""}>Failed</span>;
  return <span className="badge plain">Not loaded</span>;
}

function parseOverride(field: string, raw: string): string | number | boolean | null {
  const text = raw.trim();
  if (!text) return null;
  if (BOOLEAN_FIELDS.has(field)) return text === "true";
  if (INTEGER_FIELDS.has(field)) {
    const value = Number.parseInt(text, 10);
    return Number.isFinite(value) ? value : null;
  }
  if (field === "preferred_device" || field === "torch_dtype" || field === "attention_implementation") return text;
  const value = Number(text);
  return Number.isFinite(value) ? value : null;
}

/** Which models the server loads and serves (loaded_models), which is the default, and each model's own settings.
 *  Saving applies at once: added models load, removed ones unload, a model whose settings changed reloads; the others
 *  keep serving. Only downloaded models can be loaded. */
export function ServedModelsPanel({ settings, models, downloads, devices, saving, onSave }: {
  settings: ServerSettings;
  /** The catalog the admin can choose from (selectable_models). */
  models: string[];
  downloads: ModelDownloadStatus[];
  devices: RuntimeDeviceInfo[];
  saving: boolean;
  onSave: (entries: LoadedModelEntry[], defaultModel: string) => void;
}) {
  // The dashboard stream sends a fresh settings object every poll: compare the saved list by content, so a new
  // snapshot of the same list does not throw away what the admin is editing.
  const savedKey = JSON.stringify(settings.loaded_models ?? [{ id: settings.default_model }]);
  const saved = useMemo(() => JSON.parse(savedKey) as LoadedModelEntry[], [savedKey]);
  const fields = settings.model_override_fields ?? [];
  const [entries, setEntries] = useState<LoadedModelEntry[]>(saved);
  const [defaultModel, setDefaultModel] = useState(settings.default_model);
  const [open, setOpen] = useState<string | null>(null);

  useEffect(() => {
    setEntries(saved);
    setDefaultModel(settings.default_model);
  }, [saved, settings.default_model]);

  const states = new Map((settings.model_states ?? []).map((state) => [state.id, state]));
  const catalog = [...models, ...saved.map((entry) => entry.id).filter((id) => !models.includes(id))];
  const dirty = JSON.stringify(entries) !== JSON.stringify(saved) || defaultModel !== settings.default_model;

  const available = (id: string) => {
    if (id.startsWith("local/")) return true;
    const download = downloads.find((item) => item.id === id);
    // An engine without a managed download (or a list not read yet) has its weights elsewhere.
    return !download || download.status === "ready";
  };

  const toggle = (id: string, checked: boolean) => {
    setEntries((current) => {
      if (checked) return current.some((entry) => entry.id === id) ? current : [...current, { id }];
      const next = current.filter((entry) => entry.id !== id);
      if (id === defaultModel && next.length) setDefaultModel(next[0].id);
      return next;
    });
  };

  const setOverride = (id: string, field: string, raw: string) => {
    const value = parseOverride(field, raw);
    setEntries((current) => current.map((entry) => {
      if (entry.id !== id) return entry;
      const next: LoadedModelEntry = { ...entry };
      if (value === null) delete next[field];
      else next[field] = value;
      return next;
    }));
  };

  const deviceOf = (entry: LoadedModelEntry) => {
    const id = String(entry.preferred_device ?? settings.preferred_device ?? "");
    return devices.find((device) => device.id === id);
  };

  const overrideInput = (entry: LoadedModelEntry, field: string) => {
    const value = entry[field];
    const text = value === undefined ? "" : String(value);
    const global = (settings as unknown as Record<string, unknown>)[field];
    const globalText = global === undefined || global === null ? "" : String(global);
    const onChange = (raw: string) => setOverride(entry.id, field, raw);
    const label = FIELD_LABELS[field] ?? field;
    if (field === "preferred_device") {
      const options = devices.some((device) => device.id === text) || !text ? devices : [...devices, { id: text, label: text } as RuntimeDeviceInfo];
      return (
        <label key={field}>{label}<select value={text} onChange={(event) => onChange(event.target.value)}>
          <option value="">Global ({globalText || "—"})</option>
          {options.map((device) => <option key={device.id} value={device.id}>{device.label || device.id}</option>)}
        </select></label>
      );
    }
    const choices = BOOLEAN_FIELDS.has(field) ? ["true", "false"] : field === "torch_dtype" ? DTYPES : field === "attention_implementation" ? ATTENTION : null;
    if (choices) {
      // bf16 on a pre-Ampere card (RTX 2070 SUPER): not offered; the server would load it in float16 anyway.
      const noBf16 = field === "torch_dtype" && lacksBf16(deviceOf(entry));
      const effective = text || globalText;
      return (
        <label key={field}>{label}<select value={text} onChange={(event) => onChange(event.target.value)}>
          <option value="">Global ({globalText || "—"}{noBf16 && BF16_DTYPES.has(globalText) ? " → float16 on this GPU" : ""})</option>
          {choices.map((choice) => {
            const blocked = noBf16 && BF16_DTYPES.has(choice) && choice !== text;
            return <option key={choice} value={choice} disabled={blocked}>{BOOLEAN_FIELDS.has(field) ? (choice === "true" ? "On" : "Off") : choice}{blocked ? " (no bf16 on this GPU)" : ""}</option>;
          })}
        </select>{noBf16 && BF16_DTYPES.has(effective) ? <span className="hint">This GPU has no bf16: the model loads in float16.</span> : null}</label>
      );
    }
    return (
      <label key={field}>{label}<input type="number" step="any" value={text} placeholder={`Global (${globalText || "—"})`} onChange={(event) => onChange(event.target.value)} /></label>
    );
  };

  const loadedIds = entries.map((entry) => entry.id);
  const canSave = dirty && entries.length > 0 && loadedIds.includes(defaultModel) && !saving;

  return (
    <div className="panel" aria-labelledby="served-models-title">
      <div className="panel-head">
        <h2 id="served-models-title">Served models</h2>
        <div className="button-row">
          <button type="button" onClick={() => onSave(entries, defaultModel)} disabled={!canSave} aria-busy={saving}>{saving ? "Applying…" : "Save and apply"}</button>
          <button className="secondary-button" type="button" onClick={() => { setEntries(saved); setDefaultModel(settings.default_model); }} disabled={!dirty || saving}>Discard</button>
        </div>
      </div>
      <p className="hint">Only these models are loaded and offered to clients; a request for any other model is refused, never loaded. A request without a model uses the default. Each model can run with its own settings (e.g. another GPU or precision); an empty field uses the global setting. Saving loads added models, unloads removed ones and reloads a model whose settings changed; the others keep serving.</p>
      <div className="table-wrap">
      <table>
        <thead>
          <tr><th>Loaded</th><th>Default</th><th>Model</th><th>State</th><th>Device</th><th>VRAM</th><th /></tr>
        </thead>
        <tbody>
          {catalog.map((id) => {
            const entry = entries.find((item) => item.id === id);
            const state = states.get(id);
            const canLoad = available(id);
            return [
              <tr key={id}>
                <td><input type="checkbox" checked={!!entry} disabled={saving || (!entry && !canLoad)} title={canLoad ? "" : "Download the model first."} onChange={(event) => toggle(id, event.target.checked)} aria-label={`Load ${id}`} /></td>
                <td><input type="radio" name="served-default" checked={defaultModel === id} disabled={!entry || saving} onChange={() => setDefaultModel(id)} aria-label={`Default ${id}`} /></td>
                <td className="mono">{id}{!canLoad && !entry ? <span className="hint"> · not downloaded</span> : null}</td>
                <td>{entry ? stateBadge(state) : "—"}{state?.error ? <span className="hint" title={state.error}> {state.error.slice(0, 80)}</span> : null}</td>
                <td className="mono">{entry ? String(entry.preferred_device ?? state?.device ?? settings.preferred_device ?? "—") : "—"}{entry && state?.torch_dtype ? ` · ${state.torch_dtype}` : ""}{entry && state?.torch_dtype_note ? <span className="hint" title={state.torch_dtype_note}> (no bf16)</span> : null}</td>
                <td>{state?.vram_mb ? formatMibAsGb(state.vram_mb) : "—"}</td>
                <td>{entry && fields.length ? <button className="secondary-button" type="button" onClick={() => setOpen(open === id ? null : id)}>{open === id ? "Hide settings" : "Settings"}</button> : null}</td>
              </tr>,
              entry && open === id ? (
                <tr key={`${id}-settings`}>
                  <td colSpan={7}>
                    <div className="field-grid four">{fields.map((field) => overrideInput(entry, field))}</div>
                  </td>
                </tr>
              ) : null,
            ];
          })}
        </tbody>
      </table>
      </div>
    </div>
  );
}
