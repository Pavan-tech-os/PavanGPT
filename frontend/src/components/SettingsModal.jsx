import Modal from "./Modal";

function Slider({ label, hint, value, min, max, step, onChange, format = (v) => v }) {
  return (
    <label className="setting">
      <span className="setting-row">
        <span>{label}</span>
        <output>{format(value)}</output>
      </span>
      <input type="range" min={min} max={max} step={step} value={value}
             onChange={(e) => onChange(Number(e.target.value))} />
      <span className="hint">{hint}</span>
    </label>
  );
}

function ModelInfo({ info, status }) {
  if (status === "offline" || status === "connecting") {
    return <p className="muted">The server is not reachable yet, so model details are unavailable.</p>;
  }
  if (!info || !info.loaded) {
    return <p className="muted">{(info && info.message) || "No trained weights are loaded."}</p>;
  }
  if (info.provider === "gemini") {
    return <p className="muted">Provider: Google Gemini ({info.model}). Temperature, top-K and output length are sent with each request.</p>;
  }
  const a = info.architecture;
  const rows = [
    ["Parameters", info.parameters.toLocaleString()],
    ["Layers", a.layers],
    ["Attention heads", a.attention_heads],
    ["Embedding size", a.embedding_dim],
    ["Context length", `${a.context_length} tokens`],
    ["Vocabulary", a.vocab_size.toLocaleString()],
    ["Training steps", info.trained_iterations.toLocaleString()],
    ["Validation loss", info.validation_loss == null ? "n/a" : info.validation_loss.toFixed(3)],
    ["Running on", info.device],
  ];
  return (
    <dl className="model-grid">
      {rows.map(([k, v]) => (<div key={k}><dt>{k}</dt><dd>{v}</dd></div>))}
    </dl>
  );
}

export default function SettingsModal({ settings, limits, info, status, onChange, onReset, onClose }) {
  return (
    <Modal title="Settings" onClose={onClose}>
      <section>
        <h3>Generation</h3>
        <Slider label="Temperature" value={settings.temperature} min={0} max={limits.temperature[1]} step={0.05}
                hint="Lower is more predictable, higher is more varied. 0 always picks the likeliest token."
                onChange={(v) => onChange({ temperature: v })} format={(v) => v.toFixed(2)} />
        <Slider label="Maximum output tokens" value={settings.max_new_tokens} min={16} max={limits.max_new_tokens} step={8}
                hint="Upper bound on the length of each reply."
                onChange={(v) => onChange({ max_new_tokens: v })} />
        <Slider label="Top-K" value={settings.top_k} min={0} max={200} step={1}
                hint="Sample only from the K likeliest tokens. 0 turns the filter off."
                onChange={(v) => onChange({ top_k: v })} format={(v) => (v === 0 ? "off" : v)} />
        <button className="btn ghost" onClick={onReset}>Reset to defaults</button>
      </section>
      <section>
        <h3>Model</h3>
        <ModelInfo info={info} status={status} />
      </section>
    </Modal>
  );
}
