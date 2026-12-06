import { useCallback, useRef, useState } from "react";
import { streamChat } from "../services/api";
import { newId } from "../services/ids";

// What we send as `history`: finished turns only. The server uses it solely to restore a
// session it has forgotten (restart / cold start); otherwise its own per-session copy wins.
function toHistory(messages) {
  return messages
    .filter((m) => m.content && !m.error)
    .slice(-40)
    .map(({ role, content }) => ({ role, content }));
}

/** Sending, streaming, stopping and regenerating replies for the active conversation. */
export function useChat({ conversation, updateMessages, options }) {
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef(null);
  const conversationRef = useRef(conversation);
  conversationRef.current = conversation;

  const run = useCallback(
    async ({ conversationId, botId, message, regenerate, history }) => {
      const controller = new AbortController();
      abortRef.current = controller;
      setIsStreaming(true);
      const patch = (fields) =>
        updateMessages(conversationId, (msgs) => msgs.map((m) => (m.id === botId ? { ...m, ...fields } : m)));
      try {
        const { reply, finishReason } = await streamChat({
          sessionId: conversationId,
          message,
          regenerate,
          history,
          options,
          signal: controller.signal,
          onToken: (_token, fullReply) => patch({ content: fullReply }),
        });
        patch({ streaming: false, finishReason, empty: reply.trim() === "" });
      } catch (err) {
        if (err && err.name === "AbortError") patch({ streaming: false, stopped: true });
        else patch({ streaming: false, error: (err && err.message) || "Something went wrong." });
      } finally {
        abortRef.current = null;
        setIsStreaming(false);
      }
    },
    [updateMessages, options]
  );

  const send = useCallback(
    async (text) => {
      const message = text.trim();
      const conv = conversationRef.current;
      if (!message || isStreaming) return;
      const history = toHistory(conv.messages);
      const botId = newId();
      updateMessages(conv.id, (msgs) => [
        ...msgs,
        { id: newId(), role: "user", content: message },
        { id: botId, role: "assistant", content: "", streaming: true },
      ]);
      await run({ conversationId: conv.id, botId, message, regenerate: false, history });
    },
    [isStreaming, run, updateMessages]
  );

  const regenerate = useCallback(async () => {
    const conv = conversationRef.current;
    if (isStreaming) return;
    const msgs = conv.messages;
    const last = msgs[msgs.length - 1];
    const before = msgs.slice(0, -1);
    if (!last || last.role !== "assistant" || !before.length || before[before.length - 1].role !== "user") return;
    const botId = newId();
    updateMessages(conv.id, (m) => [...m.slice(0, -1), { id: botId, role: "assistant", content: "", streaming: true }]);
    await run({ conversationId: conv.id, botId, message: "", regenerate: true, history: toHistory(before) });
  }, [isStreaming, run, updateMessages]);

  const stop = useCallback(() => {
    if (abortRef.current) abortRef.current.abort();
  }, []);

  return { isStreaming, send, regenerate, stop };
}
