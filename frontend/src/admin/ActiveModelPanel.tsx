import { formatMibAsGb, type DashboardSnapshot, type EngineInfo, type ModelDownloadStatus } from "../shared/api";

const HELP = {
  modelSelect: "Loaded model for Preload, Warmup, Reload and Unload. Which models are loaded is set in the Models panel above.",
  preload: "Loads the selected model into memory without a test run.",
  warmup: "Runs a short test generation so CUDA kernels and caches are ready.",
  reload: "Unloads and loads the selected model again (only this one). Needed after dtype, compile or graph changes.",
  unload: "Removes the selected model from memory until its next request; the other loaded models keep serving.",
  freeMemory: "Releases unused VRAM. OmniVoice stays loaded; Ming and Audio8 close while idle and load again with the next request.",
  refreshCache: "Reads the local model cache again.",
  download: "Starts a Hugging Face download in the background. Afterwards load the model with Preload or Warmup.",
  deleteCache: "Deletes the local cache of this model in the model directory.",
};

function formatModelSize(model: ModelDownloadStatus) {
  const diskSize = Number(model.size_on_disk_gb);
  if (Number.isFinite(diskSize) && diskSize > 0) {
    return `${diskSize.toFixed(diskSize >= 10 ? 1 : 2)} GB`;
  }
  const approxSize = Number(model.approx_size_gb);
  if (Number.isFinite(approxSize) && approxSize > 0) {
    return `~${approxSize.toFixed(approxSize >= 10 ? 1 : 2)} GB`;
  }
  return "—";
}

function formatModelStatus(status: string) {
  if (status === "ready") return "Ready";
  if (status === "downloading") return "Downloading";
  if (status === "partial") return "Partial";
  if (status === "error") return "Error";
  return "Missing";
}

function resolveModelPath(model: ModelDownloadStatus) {
  return model.local_path || model.cache_path || model.storage_root || "—";
}

/** Model operations on a loaded model: only what can work on this engine. Download, delete, cache refresh and the default
 *  live in the shared Models panel when the engine serves several models (OmniVoice); a one-model engine keeps its
 *  file actions here (`fileActions`). */
export function ActiveModelPanel({ engine, snapshot, selectedModel, modelLabel, download, deviceLabel, busy, memoryBusy, cacheRefreshing, downloadingId, fileActions, onPickModel, onOperation, onDownload, onDelete, onRefreshCache, onFreeMemory }: {
  engine: EngineInfo;
  snapshot: DashboardSnapshot;
  selectedModel: string;
  /** Display label of a model id ("OmniVoice" for k2-fsa/OmniVoice), as the Models panel shows it. */
  modelLabel: (modelId: string) => string;
  download?: ModelDownloadStatus;
  deviceLabel: string;
  busy: boolean;
  memoryBusy: boolean;
  cacheRefreshing: boolean;
  downloadingId: string | null;
  /** Download, Delete cache and Refresh cache here (engines without the shared Models panel). */
  fileActions: boolean;
  onPickModel: (modelId: string) => void;
  onOperation: (kind: "preload" | "warmup" | "unload" | "reload") => void;
  onDownload: (modelId: string) => void;
  onDelete: (modelId: string) => void;
  onRefreshCache: () => void;
  onFreeMemory: () => void;
}) {
  const settings = snapshot.settings;
  const overview = snapshot.overview;
  // Model actions act on loaded models only (Served models decides which).
  const models = snapshot.models.map((model) => model.model_id);
  const fields = engine.settings_fields;
  // An engine without a device setting runs on the CPU, so nothing of it sits in VRAM.
  const usesGpu = fields.includes("preferred_device");
  const hasDtype = fields.includes("torch_dtype");
  const hasCompile = fields.includes("compile_model");
  // The server only deletes what lives in the managed model directory; other engines keep their own folder. That
  // cache is the base weights, so a promoted local/* has none here: it is deleted in the Training tab.
  const canDeleteCache = fileActions && fields.includes("model_directory") && !selectedModel.startsWith("local/");
  const attention = settings.attention_backend ?? (hasCompile ? settings.attention_implementation : null);
  const downloadStatus = download?.status || "missing";
  const actionBusy = busy || downloadingId === selectedModel;
  // A failure of the engine before a switch says nothing about this one.
  const lastJob = snapshot.jobs[0];
  const failedJob = lastJob?.status === "failed" && (!lastJob.model || snapshot.models.some((model) => model.model_id === lastJob.model)) ? lastJob.error_message : null;

  const processMb = overview.gpu_process_memory_mb;
  const vramText = usesGpu && overview.gpu_memory_total_mb > 0
    ? `This service ${formatMibAsGb(processMb)} · card ${formatMibAsGb(overview.gpu_memory_used_mb)} / ${formatMibAsGb(overview.gpu_memory_total_mb)}`
    : "—";
  const confirmUnload = () => {
    if (window.confirm(`Unload model "${modelLabel(selectedModel)}"?

Requests wait until it is loaded again (the next request or Preload loads it).`)) onOperation("unload");
  };
  const confirmDelete = () => {
    if (window.confirm(`Delete cached model "${modelLabel(selectedModel)}"?

It must be downloaded again before it can be loaded.`)) onDelete(selectedModel);
  };

  return (
    <div className="panel" aria-labelledby="active-model-title">
      <div className="panel-head">
        <h2 id="active-model-title">Model operations</h2>
        <div className="button-row panel-actions">
          <span className={`badge ${engine.loaded ? "ok" : "plain"}`}>{engine.loaded ? "Loaded" : "Not loaded"}</span>
          <span className={`badge ${downloadStatus === "ready" ? "ok" : downloadStatus === "downloading" ? "warn" : downloadStatus === "error" ? "danger" : "plain"}`}>{formatModelStatus(downloadStatus)}</span>
        </div>
      </div>
      {models.length > 1 ? (
        <div className="field-grid four">
          <label>Model<select value={selectedModel} onChange={(event) => onPickModel(event.target.value)}>{models.map((model) => <option key={model} value={model}>{modelLabel(model)}</option>)}</select><span className="hint">{HELP.modelSelect}</span></label>
        </div>
      ) : null}
      <dl className="kv-list">
        <div><dt>Model</dt><dd>{selectedModel ? <>{modelLabel(selectedModel)}{modelLabel(selectedModel) !== selectedModel ? <> <span className="mono dim">{selectedModel}</span></> : null}</> : "—"}</dd></div>
        <div><dt>Storage</dt><dd className="mono">{download ? resolveModelPath(download) : engine.model_dir || "—"}</dd></div>
        <div><dt>Size</dt><dd>{download ? formatModelSize(download) : "—"}</dd></div>
        <div><dt>Runtime</dt><dd title={deviceLabel}>{[engine.id, usesGpu ? deviceLabel : null, hasDtype ? settings.torch_dtype : null].filter(Boolean).join(" · ")}</dd></div>
        {attention ? <div><dt>Attention</dt><dd title={settings.attention_backend_note ?? ""}>{attention}{hasCompile && settings.attention_backend_note ? " (fallback)" : ""}</dd></div> : null}
        {usesGpu ? <div><dt>VRAM</dt><dd>{vramText}</dd></div> : null}
        {hasCompile ? <div><dt>Compile</dt><dd>{settings.compile_model ? "LLM on" : "LLM off"}</dd></div> : null}
      </dl>
      {download?.error ? <div className="banner danger">{download.error}</div> : null}
      {failedJob ? <div className="banner danger">Last job failed: {failedJob}</div> : null}
      <div className="button-row">
        <button type="button" onClick={() => onOperation("warmup")} disabled={actionBusy} title={HELP.warmup}>Warmup</button>
        <button className="secondary-button" type="button" onClick={() => onOperation("preload")} disabled={actionBusy} title={HELP.preload}>Preload</button>
        <button className="secondary-button" type="button" onClick={() => onOperation("reload")} disabled={actionBusy} title={HELP.reload}>Reload</button>
        {usesGpu ? <button className="secondary-button" type="button" onClick={onFreeMemory} disabled={memoryBusy || busy} aria-busy={memoryBusy} title={HELP.freeMemory}>{memoryBusy ? "Freeing…" : "Free VRAM"}</button> : null}
        {fileActions ? <button className="secondary-button" type="button" onClick={onRefreshCache} disabled={cacheRefreshing} aria-busy={cacheRefreshing} title={HELP.refreshCache}>{cacheRefreshing ? "Refreshing…" : "Refresh cache"}</button> : null}
        {fileActions && engine.downloadable ? (
          <button className="secondary-button" type="button" onClick={() => onDownload(selectedModel)} disabled={downloadStatus === "downloading" || actionBusy} title={HELP.download}>
            {downloadStatus === "downloading" ? "Downloading…" : downloadingId === selectedModel ? "Starting…" : downloadStatus === "ready" ? "Download again" : "Download"}
          </button>
        ) : null}
        <button className="danger-button" type="button" onClick={confirmUnload} disabled={actionBusy} title={HELP.unload}>Unload</button>
        {canDeleteCache ? <button className="danger-button" type="button" onClick={confirmDelete} disabled={!download?.cache_path || downloadStatus === "downloading" || actionBusy} title={HELP.deleteCache}>Delete cache</button> : null}
      </div>
      <p className="hint">Warmup runs a short test generation; Preload only loads the weights; Reload is needed after dtype, compile or graph changes. Unload frees the GPU until the next request; Free VRAM only releases unused memory.</p>
    </div>
  );
}
