import { useState } from "react";
import { LogoMark } from "./Logo";
import TypingIndicator from "./TypingIndicator";
import { CheckIcon, CopyIcon, RefreshIcon } from "./icons";

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = document.createElement("textarea");  // fallback for non-secure contexts
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(area);
    return ok;
  }
}

export default function MessageBubble({ message, canRegenerate, onRegenerate }) {
  const [copied, setCopied] = useState(false);
  const isUser = message.role === "user";

  const handleCopy = async () => {
    if (await copyText(message.content)) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    }
  };

  return (
    <div className={`msg ${isUser ? "user" : "bot"}`}>
      <div className="avatar" aria-hidden="true">{isUser ? <span className="avatar-user">You</span> : <LogoMark size={30} />}</div>
      <div className="msg-col">
        <div className="bubble">
          {message.streaming && !message.content && <TypingIndicator />}
          {message.content && (
            <p className="text">{message.content}{message.streaming && <span className="caret" />}</p>
          )}
          {message.empty && !message.error && (
            <p className="note">PavanGPT produced no text for that. Rephrase, or raise the temperature in Settings.</p>
          )}
          {message.stopped && <p className="note">Stopped.</p>}
          {message.error && <p className="note error">{message.error}</p>}
        </div>
        {!isUser && !message.streaming && (
          <div className="msg-actions">
            {message.content && (
              <button className="icon-btn small" onClick={handleCopy} aria-label="Copy response">
                {copied ? <CheckIcon width={15} height={15} /> : <CopyIcon width={15} height={15} />}
                <span>{copied ? "Copied" : "Copy"}</span>
              </button>
            )}
            {canRegenerate && (
              <button className="icon-btn small" onClick={onRegenerate} aria-label="Regenerate response">
                <RefreshIcon width={15} height={15} /><span>Regenerate</span>
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
