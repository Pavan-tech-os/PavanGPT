import { useCallback, useMemo, useState } from "react";
import AboutModal from "../components/AboutModal";
import ChatWindow from "../components/ChatWindow";
import SettingsModal from "../components/SettingsModal";
import Sidebar from "../components/Sidebar";
import { EraserIcon, MenuIcon } from "../components/icons";
import { useBackend } from "../hooks/useBackend";
import { useChat } from "../hooks/useChat";
import { useConversations } from "../hooks/useConversations";
import { KEYS, loadJSON, saveJSON } from "../services/storage";

const FALLBACK_DEFAULTS = { temperature: 0.8, top_k: 40, max_new_tokens: 128 };
const FALLBACK_LIMITS = { max_input_chars: 2000, max_new_tokens: 512, temperature: [0, 2], top_k: [0, 500] };
const STATUS_LABEL = { connecting: "Connecting", online: "Online", "no-model": "No weights", offline: "Offline" };

export default function ChatPage() {
  const backend = useBackend();
  const convos = useConversations();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [modal, setModal] = useState(null); // "settings" | "about" | null
  const [stored, setStored] = useState(() => loadJSON(KEYS.settings, null));

  const limits = backend.settings ? backend.settings.limits : FALLBACK_LIMITS;
  const defaults = backend.settings ? backend.settings.defaults : FALLBACK_DEFAULTS;
  const effective = useMemo(() => {
    const merged = { temperature: defaults.temperature, top_k: defaults.top_k,
                     max_new_tokens: defaults.max_new_tokens, ...(stored || {}) };
    return { ...merged, max_new_tokens: Math.min(merged.max_new_tokens, limits.max_new_tokens) };
  }, [stored, defaults, limits]);

  const options = useMemo(
    () => ({ temperature: effective.temperature, top_k: effective.top_k, max_new_tokens: effective.max_new_tokens }),
    [effective]
  );

  const changeSettings = useCallback((patch) => {
    setStored((prev) => {
      const next = { ...effective, ...(prev || {}), ...patch };
      saveJSON(KEYS.settings, next);
      return next;
    });
  }, [effective]);
  const resetSettings = useCallback(() => { setStored(null); saveJSON(KEYS.settings, null); }, []);

  const conversation = convos.activeConversation;
  const chat = useChat({ conversation, updateMessages: convos.updateMessages, options });

  const hasMessages = conversation.messages.length > 0;

  return (
    <div className="app">
      <Sidebar
        conversations={convos.conversations}
        activeId={conversation.id}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        onNew={convos.createConversation}
        onSelect={convos.selectConversation}
        onRename={convos.renameConversation}
        onDelete={convos.deleteConversation}
        onOpenSettings={() => { setModal("settings"); setSidebarOpen(false); }}
        onOpenAbout={() => { setModal("about"); setSidebarOpen(false); }}
      />
      <main className="main">
        <header className="topbar">
          <button className="icon-btn menu-btn" onClick={() => setSidebarOpen(true)} aria-label="Open sidebar"><MenuIcon /></button>
          <h1 className="topbar-title">{conversation.title}</h1>
          <span className={`status ${backend.status}`} title="Backend status">
            <span className="dot" />{STATUS_LABEL[backend.status]}
          </span>
          <button className="btn ghost clear-btn" disabled={!hasMessages || chat.isStreaming}
                  onClick={() => window.confirm("Clear all messages in this conversation?") && convos.clearConversation(conversation.id)}>
            <EraserIcon width={16} height={16} /> <span>Clear</span>
          </button>
        </header>
        <ChatWindow
          conversation={conversation}
          backend={backend}
          isStreaming={chat.isStreaming}
          maxChars={limits.max_input_chars}
          onSend={chat.send}
          onStop={chat.stop}
          onRegenerate={chat.regenerate}
        />
      </main>
      {modal === "settings" && (
        <SettingsModal settings={effective} limits={limits} info={backend.info} status={backend.status}
                       onChange={changeSettings} onReset={resetSettings} onClose={() => setModal(null)} />
      )}
      {modal === "about" && <AboutModal onClose={() => setModal(null)} />}
    </div>
  );
}
