// The debug switch (GET/PUT /api/admin/debug, backend g3_debug.py): the panel on the Settings tab and the banner that
// every page shows while it is on.
import { useState } from "react";
import { apiFetch } from "./shared/api";
import { toast } from "./Toasts";
import { useVisiblePolling } from "./usePolling";

const POLL_MS = 10_000;

export type DebugState = {
  on: boolean;
  until: number | null; // Unix seconds; null while on: until it is switched off
  records: string;
};

const DURATIONS: { label: string; hours: number | null }[] = [
  { label: "For 1 hour", hours: 1 },
  { label: "For 8 hours", hours: 8 },
  { label: "For 24 hours", hours: 24 },
  { label: "Until I switch it off", hours: null },
];

/** "18:30" in the browser's time, on another day with the date. */
function untilText(until: number | null): string {
  if (until === null) return "until you switch it off";
  const end = new Date(until * 1000);
  const pad = (value: number) => String(value).padStart(2, "0");
  const time = `${pad(end.getHours())}:${pad(end.getMinutes())}`;
  if (end.toDateString() === new Date().toDateString()) return `until ${time}`;
  return `until ${end.getFullYear()}-${pad(end.getMonth() + 1)}-${pad(end.getDate())} ${time}`;
}

/** null: not read yet. Only `on` says whether debug is on, not the clock. */
export function useDebugState(enabled: boolean) {
  const [debug, setDebug] = useState<DebugState | null>(null);
  useVisiblePolling(async (signal) => {
    const next = await apiFetch<DebugState>("/api/admin/debug", { signal });
    if (!signal.aborted) setDebug(next);
  }, POLL_MS, enabled);
  return [debug, setDebug] as const;
}

export function DebugBanner({ debug }: { debug: DebugState | null }) {
  if (!debug?.on) return null;
  return <div className="banner warn" role="status">Debug is on {untilText(debug.until)}. Being recorded: {debug.records}.</div>;
}

export function DebugPanel({ debug, onChange }: { debug: DebugState | null; onChange: (next: DebugState) => void }) {
  const [duration, setDuration] = useState(0);
  const [busy, setBusy] = useState(false);

  async function send(body: { on: boolean; hours?: number | null }) {
    setBusy(true);
    try {
      onChange(await apiFetch<DebugState>("/api/admin/debug", { method: "PUT", body }));
      if (!body.on) toast.ok("Debug is off. The recordings are deleted.");
    } catch (error) {
      toast.error(error instanceof Error && error.message ? error.message : "Could not switch debug.");
      // It can be off although a file could not be deleted: show what the server says now.
      await apiFetch<DebugState>("/api/admin/debug").then(onChange).catch(() => undefined);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel" aria-labelledby="debug-title">
      <div className="panel-head">
        <h2 id="debug-title">Debug recording</h2>
        {debug ? <span className={`badge ${debug.on ? "warn" : "plain"}`}>{debug.on ? `On ${untilText(debug.until)}` : "Off"}</span> : null}
        <p className="hint">Normally details of single requests are deleted after 5 minutes and never written to disk. Switch this on to look for a fault.</p>
      </div>
      {debug ? <p className="hint">While on, this is recorded: {debug.records}.</p> : null}
      <div className="button-row">
        {debug?.on ? (
          <button className="danger-button" type="button" disabled={busy} aria-busy={busy} onClick={() => void send({ on: false })}>Switch off and delete recordings</button>
        ) : (
          <>
            <select aria-label="How long" value={duration} disabled={!debug || busy} onChange={(event) => setDuration(Number(event.target.value))}>
              {DURATIONS.map((item, index) => <option key={item.label} value={index}>{item.label}</option>)}
            </select>
            <button type="button" disabled={!debug || busy} aria-busy={busy} onClick={() => void send({ on: true, hours: DURATIONS[duration].hours })}>Switch on</button>
          </>
        )}
      </div>
    </section>
  );
}
