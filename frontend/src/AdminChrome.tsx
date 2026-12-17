// G3 shared admin chrome (STANDARD.md schema 2, section 2): header block, status chips, tab bar, hash routing and the
// login frame. Copy verbatim to frontend/src/AdminChrome.tsx in G3_EMBED, G3_RERANK, G3_WHISPER and G3_OmniVoice.
// Do not edit per repo. The tab panels stay repo code:
//   <main role="tabpanel" id={`panel-${id}`} aria-labelledby={`tab-${id}`} className="tab-panel">
// Imports only from react and ./PerfPanel; must compile under React 18 and 19 types and target ES2020.
import { useCallback, useEffect, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, ReactNode } from "react";
import type { PerfSnapshot } from "./PerfPanel";

export type ChromeTab = { id: string; label: string; dirty?: boolean };
export type Tone = "ok" | "warn" | "danger" | "info" | "accent" | "plain";
export type StateBadge = { tone: Tone; label: string; title?: string };

function readHash(): string {
  return window.location.hash.replace(/^#/, "");
}

function focusTab(id: string) {
  window.requestAnimationFrame(() => {
    const element = document.getElementById(`tab-${id}`);
    if (element) element.focus();
  });
}

/** Selected tab from location.hash; select(id) writes the hash. Unknown ids fall back to tabs[0]. */
export function useHashTab(tabIds: readonly string[]): [string, (id: string, focus?: boolean) => void] {
  const [hash, setHash] = useState<string>(() => readHash());
  useEffect(() => {
    const onHash = () => setHash(readHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const active = tabIds.indexOf(hash) >= 0 ? hash : tabIds[0] ?? "";
  const select = useCallback((id: string, focus?: boolean) => {
    setHash(id);
    // A new history entry, so back/forward walk through the tabs.
    if (readHash() !== id) window.location.hash = id;
    if (focus) focusTab(id);
  }, []);
  return [active, select];
}

/** GPU chip text from the shared perf feed: the cards this service uses, "CPU" without one, "—" before a sample. */
export function gpuChipText(snapshot: PerfSnapshot | null): { text: string; title: string } {
  if (!snapshot) return { text: "—", title: "No GPU sample yet" };
  const used = snapshot.gpus.filter((gpu) => gpu.used_by_service);
  if (used.length === 0) return { text: "CPU", title: "This service uses no GPU" };
  const text = used
    .map((gpu) => {
      const name = gpu.name.replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "");
      return gpu.nvml_index !== null && gpu.nvml_index !== undefined ? `GPU ${gpu.nvml_index} · ${name}` : name;
    })
    .join(", ");
  return { text, title: text };
}

export function AdminHeader(props: {
  service: string; // "G3 Embed"
  state: StateBadge;
  models: { text: string; title?: string } | null;
  gpu: { text: string; title?: string };
  apiKeyCount: number | null; // null = not loaded yet
  version?: string | null;
  onLogout: () => void;
  docsHref?: string; // default "/docs"
}): ReactNode {
  const { service, state, models, gpu, apiKeyCount, version, onLogout, docsHref = "/docs" } = props;
  return (
    <header className="app-header">
      <div className="titles">
        <p className="eyebrow">G3 GPU service · Admin</p>
        <h1>{service}</h1>
        <div className="status-strip">
          <span className={`badge ${state.tone}`} title={state.title}>
            {state.label}
          </span>
          <span className="chip">
            <span className="card-label">Models</span>
            <span className="value" title={models ? models.title : undefined}>
              {models ? models.text : "—"}
            </span>
          </span>
          <span className="chip">
            <span className="card-label">GPU</span>
            <span className="value" title={gpu.title ?? gpu.text}>
              {gpu.text}
            </span>
          </span>
          <a className="chip" href="#api-keys" title="Manage API keys">
            <span className="card-label">API</span>
            {apiKeyCount === null ? (
              <span className="value">—</span>
            ) : (
              <span className={`badge ${apiKeyCount > 0 ? "ok" : "warn"}`}>{apiKeyCount > 0 ? "Protected" : "Open"}</span>
            )}
          </a>
          {version ? (
            <span className="chip">
              <span className="card-label">Version</span>
              <span className="value">{version.startsWith("v") ? version : `v${version}`}</span>
            </span>
          ) : null}
        </div>
      </div>
      <div className="actions">
        <a className="button-link ghost" href={docsHref} target="_blank" rel="noreferrer">
          API docs
        </a>
        <button className="ghost-button" type="button" onClick={onLogout}>
          Log out
        </button>
      </div>
    </header>
  );
}

export function TabBar(props: {
  tabs: ChromeTab[]; // already filtered (OmniVoice hides fine-tuning tabs)
  active: string;
  onSelect: (id: string, focus?: boolean) => void;
}): ReactNode {
  const { tabs, active, onSelect } = props;

  useEffect(() => {
    const element = document.getElementById(`tab-${active}`);
    if (element && typeof element.scrollIntoView === "function") element.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [active]);

  function onKeyDown(event: ReactKeyboardEvent<HTMLButtonElement>) {
    const index = tabs.findIndex((tab) => tab.id === active);
    let next = index;
    if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
    else if (event.key === "ArrowLeft") next = (index - 1 + tabs.length) % tabs.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = tabs.length - 1;
    else return;
    event.preventDefault();
    onSelect(tabs[next].id, true);
  }

  return (
    <nav className="tab-bar" role="tablist" aria-label="Sections">
      {tabs.map((tab) => {
        const selected = tab.id === active;
        return (
          <button
            key={tab.id}
            id={`tab-${tab.id}`}
            type="button"
            role="tab"
            className="tab-button"
            aria-selected={selected}
            aria-controls={`panel-${tab.id}`}
            tabIndex={selected ? 0 : -1}
            onClick={() => onSelect(tab.id)}
            onKeyDown={onKeyDown}
          >
            {tab.label}
            {tab.dirty ? <span className="tab-dot" aria-label="unsaved changes" /> : null}
          </button>
        );
      })}
    </nav>
  );
}

/** Login, first setup and forced password change: eyebrow + h1 in one centred panel. */
export function AuthFrame(props: { service: string; title: string; children: ReactNode; titleId?: string }): ReactNode {
  const { service, title, children, titleId = "auth-title" } = props;
  return (
    <div className="auth-frame">
      <main className="panel auth-panel" aria-labelledby={titleId} data-service={service}>
        <p className="eyebrow">G3 GPU service · Admin</p>
        <h1 id={titleId}>{title}</h1>
        {children}
      </main>
    </div>
  );
}
