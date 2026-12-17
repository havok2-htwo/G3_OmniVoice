// Adapter: the OmniVoice admin API -> the shared ServedModelsPanel contract (STANDARD.md section 4.5).
// The backend payload stays as it is: loaded_models entries go out unchanged through PUT /api/admin/settings.
import type { LoadedModelState, ModelDownloadStatus, RuntimeDeviceInfo, ServerSettings } from "../shared/api";
import type {
  DownloadState,
  ServedCatalogModel,
  ServedEntry,
  ServedField,
  ServedFieldOption,
  ServedModelState,
  ServedSaved,
  ServingState,
} from "../ServedModelsPanel";

/** Precisions that compute in bf16: a card before Ampere (compute capability < 8.0) cannot run them. */
const BF16_DTYPES = new Set(["bfloat16", "fp8"]);
const DTYPES = ["float16", "bfloat16", "float32", "fp8"];
const ATTENTION = ["sdpa", "flex_attention", "eager"];

type FieldSpec = Omit<ServedField, "globalValue" | "options"> & { options?: string[] };

/** The 15 model_override_fields of the OmniVoice engine, device first, precision second. */
const FIELD_SPECS: Record<string, FieldSpec> = {
  preferred_device: { key: "preferred_device", label: "Device", kind: "select", group: "Hardware", role: "device" },
  torch_dtype: { key: "torch_dtype", label: "Precision", kind: "select", group: "Hardware", role: "precision" },
  attention_implementation: { key: "attention_implementation", label: "Attention", kind: "select", group: "Performance", options: ATTENTION },
  enable_flashinfer: { key: "enable_flashinfer", label: "FlashInfer", kind: "bool", group: "Performance" },
  compile_model: { key: "compile_model", label: "torch.compile", kind: "bool", group: "Performance" },
  packed_cfg: { key: "packed_cfg", label: "Packed CFG", kind: "bool", group: "Performance" },
  cuda_graph_max_rows: { key: "cuda_graph_max_rows", label: "CUDA graph rows", kind: "int", group: "Performance" },
  packed_length_bucket: { key: "packed_length_bucket", label: "Length bucket", kind: "int", group: "Performance" },
  max_batch_size: { key: "max_batch_size", label: "Max batch", kind: "int", group: "Performance" },
  vram_budget_mb: { key: "vram_budget_mb", label: "VRAM budget (MB)", kind: "int", group: "Performance" },
  num_step: { key: "num_step", label: "Steps", kind: "int", group: "Generation" },
  guidance_scale: { key: "guidance_scale", label: "Guidance", kind: "float", group: "Generation" },
  t_shift: { key: "t_shift", label: "t-shift", kind: "float", group: "Generation" },
  position_temperature: { key: "position_temperature", label: "Position temp.", kind: "float", group: "Generation" },
  class_temperature: { key: "class_temperature", label: "Class temp.", kind: "float", group: "Generation" },
};
const FIELD_ORDER = Object.keys(FIELD_SPECS);

function lacksBf16(device: RuntimeDeviceInfo | undefined): boolean {
  const major = Number.parseInt(String(device?.compute_capability ?? "").split(".")[0], 10);
  return Number.isFinite(major) && major < 8;
}

function globalOf(settings: ServerSettings, key: string): string | number | boolean | null {
  const value = (settings as unknown as Record<string, unknown>)[key];
  return typeof value === "string" || typeof value === "number" || typeof value === "boolean" ? value : null;
}

/** Field descriptors for the keys the server accepts per model (model_override_fields), in the standard's order. */
export function omnivoiceFields(settings: ServerSettings, devices: RuntimeDeviceInfo[]): ServedField[] {
  const keys = settings.model_override_fields ?? [];
  const ordered = [...FIELD_ORDER.filter((key) => keys.includes(key)), ...keys.filter((key) => !FIELD_SPECS[key])];
  const deviceOf = (entry: ServedEntry) => {
    const id = String(entry.preferred_device ?? settings.preferred_device ?? "");
    return devices.find((device) => device.id === id);
  };
  return ordered.map((key): ServedField => {
    // A key this bundle does not know yet (newer server): a plain number, as the old editor treated it.
    const spec = FIELD_SPECS[key] ?? { key, label: key, kind: "float", group: "Performance" };
    const globalValue = globalOf(settings, key);
    if (key === "preferred_device") {
      return {
        ...spec,
        globalValue,
        options: (entry: ServedEntry): ServedFieldOption[] => {
          const current = String(entry.preferred_device ?? "");
          const list = devices.map((device) => ({ value: device.id, label: device.label || device.id }));
          return current && !list.some((option) => option.value === current) ? [...list, { value: current, label: current }] : list;
        },
      };
    }
    if (key === "torch_dtype") {
      return {
        ...spec,
        globalValue,
        // bf16 on a pre-Ampere card (RTX 2070 SUPER): not offered; the server would load it in float16 anyway.
        options: (entry: ServedEntry): ServedFieldOption[] => {
          const noBf16 = lacksBf16(deviceOf(entry));
          return DTYPES.map((value) =>
            noBf16 && BF16_DTYPES.has(value) ? { value, label: value, disabled: true, note: "no bf16 on this GPU" } : { value, label: value },
          );
        },
      };
    }
    const options = spec.options ? spec.options.map((value) => ({ value, label: value })) : undefined;
    return { ...spec, globalValue, options };
  });
}

function downloadState(status: string | undefined): DownloadState {
  if (status === "ready" || status === "downloading" || status === "partial" || status === "error") return status;
  return "missing";
}

/** The catalog: selectable_models plus every saved model, with the cache state of /api/admin/models. */
export function omnivoiceCatalog(selectable: string[], saved: ServedSaved, downloads: ModelDownloadStatus[]): ServedCatalogModel[] {
  const ids = [...selectable, ...saved.entries.map((entry) => entry.id).filter((id) => !selectable.includes(id))];
  return ids.map((id) => {
    const download = downloads.find((item) => item.id === id);
    // A promoted local/* checkpoint, or a model without a managed download, has its weights elsewhere.
    const managed = Boolean(download) && !id.startsWith("local/");
    const state: DownloadState = managed ? downloadState(download?.status) : "ready";
    const onDisk = Number(download?.size_on_disk_gb);
    const approx = Number(download?.approx_size_gb);
    const measured = Number.isFinite(onDisk) && onDisk > 0;
    return {
      id,
      label: download?.label && download.label !== id ? download.label : id,
      sizeGb: measured ? onDisk : Number.isFinite(approx) && approx > 0 ? approx : null,
      sizeIsEstimate: !measured,
      download: state,
      downloadProgress: null,
      downloadError: download?.error ?? null,
      cachePath: download ? download.local_path || download.cache_path || download.storage_root || null : null,
      // The server deletes only what lives in the managed model directory; a local/* is deleted in the Training tab.
      canDelete: managed && Boolean(download?.cache_path) && state !== "downloading",
    };
  });
}

export function omnivoiceSaved(settings: ServerSettings): ServedSaved {
  const entries = (settings.loaded_models ?? [{ id: settings.default_model }]) as ServedEntry[];
  return { entries, defaultModel: settings.default_model };
}

function servingState(state: string): ServingState {
  if (state === "ready" || state === "loading" || state === "failed") return state;
  return "idle"; // unloaded
}

export function omnivoiceStates(settings: ServerSettings): ServedModelState[] {
  const entries = settings.loaded_models ?? [];
  return (settings.model_states ?? []).map((state: LoadedModelState) => {
    const entry = entries.find((item) => item.id === state.id);
    const requested = String(entry?.torch_dtype ?? settings.torch_dtype ?? "") || null;
    const effective = state.torch_dtype ?? null;
    return {
      id: state.id,
      state: servingState(state.state),
      device: state.device ?? null,
      precision: effective,
      requestedPrecision: requested && effective && requested !== effective ? requested : null,
      precisionNote: state.torch_dtype_note ?? null,
      vramMb: state.vram_mb ?? null,
      error: state.error ?? null,
    };
  });
}
