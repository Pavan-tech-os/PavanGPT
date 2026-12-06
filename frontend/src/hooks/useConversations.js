import { useCallback, useEffect, useRef, useState } from "react";
import { deleteSession } from "../services/api";
import { newId } from "../services/ids";
import { KEYS, loadJSON, saveJSON } from "../services/storage";

export const DEFAULT_TITLE = "New chat";

function makeConversation() {
  const now = Date.now();
  return { id: newId(), title: DEFAULT_TITLE, createdAt: now, updatedAt: now, messages: [] };
}

// Drop anything malformed and strip transient flags from data read from localStorage.
function sanitize(raw) {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter((c) => c && typeof c.id === "string" && Array.isArray(c.messages))
    .map((c) => ({
      id: c.id,
      title: typeof c.title === "string" && c.title ? c.title : DEFAULT_TITLE,
      createdAt: c.createdAt || Date.now(),
      updatedAt: c.updatedAt || Date.now(),
      messages: c.messages
        .filter((m) => m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
        .map(({ streaming, ...m }) => m),
    }));
}

function init() {
  let list = sanitize(loadJSON(KEYS.conversations, []));
  if (list.length === 0) list = [makeConversation()];
  const saved = loadJSON(KEYS.active, null);
  return { list, activeId: list.some((c) => c.id === saved) ? saved : list[0].id };
}

const persistable = (list) =>
  list.map((c) => ({ ...c, messages: c.messages.map(({ streaming, ...m }) => m) }));

/** Conversation list + active conversation, persisted to localStorage (per browser). */
export function useConversations() {
  const [state, setState] = useState(init);
  const latest = useRef(state.list);
  latest.current = state.list;

  // Debounced save while streaming; flush immediately when the tab is hidden or closed.
  useEffect(() => {
    const t = setTimeout(() => saveJSON(KEYS.conversations, persistable(state.list)), 300);
    return () => clearTimeout(t);
  }, [state.list]);
  useEffect(() => {
    const flush = () => saveJSON(KEYS.conversations, persistable(latest.current));
    window.addEventListener("pagehide", flush);
    return () => window.removeEventListener("pagehide", flush);
  }, []);
  useEffect(() => saveJSON(KEYS.active, state.activeId), [state.activeId]);

  const createConversation = useCallback(() => {
    setState((s) => {
      const empty = s.list.find((c) => c.messages.length === 0);  // reuse an unused empty chat
      if (empty) return { ...s, activeId: empty.id };
      const fresh = makeConversation();
      return { list: [fresh, ...s.list], activeId: fresh.id };
    });
  }, []);

  const selectConversation = useCallback((id) => setState((s) => ({ ...s, activeId: id })), []);

  const renameConversation = useCallback((id, title) => {
    setState((s) => ({
      ...s,
      list: s.list.map((c) => (c.id === id ? { ...c, title: title.trim().slice(0, 60) || DEFAULT_TITLE } : c)),
    }));
  }, []);

  const deleteConversation = useCallback((id) => {
    deleteSession(id);
    setState((s) => {
      let list = s.list.filter((c) => c.id !== id);
      if (list.length === 0) list = [makeConversation()];
      return { list, activeId: s.activeId === id ? list[0].id : s.activeId };
    });
  }, []);

  const clearConversation = useCallback((id) => {
    deleteSession(id);
    setState((s) => ({
      ...s,
      list: s.list.map((c) => (c.id === id ? { ...c, messages: [], updatedAt: Date.now() } : c)),
    }));
  }, []);

  // updater(messages) => new messages. Names an untitled chat after its first user message.
  const updateMessages = useCallback((id, updater) => {
    setState((s) => ({
      ...s,
      list: s.list.map((c) => {
        if (c.id !== id) return c;
        const messages = updater(c.messages);
        let title = c.title;
        if (title === DEFAULT_TITLE) {
          const first = messages.find((m) => m.role === "user");
          if (first) title = first.content.trim().replace(/\s+/g, " ").slice(0, 40) || DEFAULT_TITLE;
        }
        return { ...c, messages, title, updatedAt: Date.now() };
      }),
    }));
  }, []);

  const activeConversation = state.list.find((c) => c.id === state.activeId) || state.list[0];

  return {
    conversations: state.list,
    activeConversation,
    createConversation,
    selectConversation,
    renameConversation,
    deleteConversation,
    clearConversation,
    updateMessages,
  };
}
