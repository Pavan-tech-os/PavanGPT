import { useEffect, useRef } from "react";
import MessageBubble from "./MessageBubble";
import MessageInput from "./MessageInput";
import Welcome from "./Welcome";

export default function ChatWindow({ conversation, backend, isStreaming, maxChars, onSend, onStop, onRegenerate }) {
  const scroller = useRef(null);
  const stickToBottom = useRef(true);
  const messages = conversation.messages;

  // Follow new text unless the reader has scrolled up.
  useEffect(() => {
    const el = scroller.current;
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight;
  }, [messages]);
  useEffect(() => { stickToBottom.current = true; }, [conversation.id]);

  const onScroll = () => {
    const el = scroller.current;
    stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  };

  const lastIndex = messages.length - 1;
  const canSend = backend.status === "online";

  return (
    <section className="chat">
      <div className="messages" ref={scroller} onScroll={onScroll}>
        {messages.length === 0 ? (
          <Welcome status={backend.status} info={backend.info} onPick={onSend} onRetry={backend.retry} />
        ) : (
          <div className="thread">
            {messages.map((m, i) => (
              <MessageBubble key={m.id} message={m}
                             canRegenerate={i === lastIndex && m.role === "assistant" && !isStreaming}
                             onRegenerate={onRegenerate} />
            ))}
          </div>
        )}
      </div>
      <MessageInput onSend={onSend} onStop={onStop} isStreaming={isStreaming} maxChars={maxChars}
                    disabledReason={!canSend && messages.length > 0 && backend.status !== "online"
                      ? "The server is not ready; you can still try sending." : null} />
    </section>
  );
}
