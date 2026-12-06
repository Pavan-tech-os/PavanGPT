import { useEffect, useRef, useState } from "react";
import { SendIcon, StopIcon } from "./icons";

export default function MessageInput({ onSend, onStop, isStreaming, maxChars, disabledReason }) {
  const [text, setText] = useState("");
  const ref = useRef(null);

  // Grow the textarea with its content, up to a limit.
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [text]);

  const tooLong = text.length > maxChars;
  const canSend = text.trim().length > 0 && !tooLong && !isStreaming;

  const submit = () => {
    if (!canSend) return;
    onSend(text);
    setText("");
  };

  return (
    <div className="composer">
      <div className={`composer-box ${tooLong ? "invalid" : ""}`}>
        <textarea
          ref={ref}
          rows={1}
          value={text}
          placeholder="Message PavanGPT"
          aria-label="Message"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            // Enter sends; Shift+Enter inserts a new line (ignored while an IME is composing).
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              submit();
            }
          }}
        />
        {isStreaming ? (
          <button className="send stop" onClick={onStop} aria-label="Stop generating"><StopIcon /></button>
        ) : (
          <button className="send" onClick={submit} disabled={!canSend} aria-label="Send message"><SendIcon /></button>
        )}
      </div>
      <div className="composer-foot">
        <span>{disabledReason || "Enter to send, Shift+Enter for a new line"}</span>
        <span className={tooLong ? "over" : ""}>{text.length} / {maxChars}</span>
      </div>
    </div>
  );
}
