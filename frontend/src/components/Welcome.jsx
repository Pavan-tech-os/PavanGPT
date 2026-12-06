import { LogoMark } from "./Logo";

const SUGGESTIONS = ["What is a Transformer?", "Explain self-attention simply", "What is a tokenizer?", "Who built you?"];

function Status({ status, info, onRetry }) {
  if (status === "online" && info && info.provider === "gemini") {
    return (
      <div className="model-card">
        <span className="dot ok" />
        <span>Powered by Gemini ({info.model})</span>
      </div>
    );
  }
  if (status === "online" && info && info.architecture) {
    const a = info.architecture;
    return (
      <div className="model-card">
        <span className="dot ok" />
        <span>
          {info.parameters.toLocaleString()} parameters · {a.layers} layers · {a.attention_heads} heads · {a.context_length}-token context
        </span>
      </div>
    );
  }
  if (status === "no-model") {
    return (
      <div className="model-card warn">
        <span className="dot warn" />
        <span>{(info && info.message) || "No trained weights are loaded. Train the model first (see the README)."}</span>
      </div>
    );
  }
  if (status === "offline") {
    return (
      <div className="model-card warn">
        <span className="dot warn" />
        <span>Cannot reach the server. If it was idle it may be waking up, which can take a minute.</span>
        <button className="link-btn" onClick={onRetry}>Retry now</button>
      </div>
    );
  }
  return (
    <div className="model-card">
      <span className="dot pulse" />
      <span>Connecting to the model…</span>
    </div>
  );
}

export default function Welcome({ status, info, onPick, onRetry }) {
  return (
    <div className="welcome">
      <LogoMark size={56} />
      <h2>PavanGPT</h2>
      <p>An AI chat assistant. Ask it about Transformers, tokenizers, or anything else.</p>
      <Status status={status} info={info} onRetry={onRetry} />
      <div className="suggestions">
        {SUGGESTIONS.map((s) => (
          <button key={s} className="chip" onClick={() => onPick(s)} disabled={status !== "online"}>{s}</button>
        ))}
      </div>
    </div>
  );
}
