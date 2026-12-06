import { useMemo, useRef, useState } from "react";
import Logo from "./Logo";
import { CloseIcon, EditIcon, InfoIcon, PlusIcon, SearchIcon, SettingsIcon, TrashIcon } from "./icons";

function ConversationItem({ conversation, active, onSelect, onRename, onDelete }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const inputRef = useRef(null);

  const startEdit = (e) => {
    e.stopPropagation();
    setDraft(conversation.title);
    setEditing(true);
    setTimeout(() => inputRef.current && inputRef.current.select(), 0);
  };
  const commit = () => {
    setEditing(false);
    onRename(conversation.id, draft);
  };

  return (
    <li className={`convo ${active ? "active" : ""}`}>
      {editing ? (
        <input ref={inputRef} className="convo-edit" value={draft} maxLength={60} autoFocus
               onChange={(e) => setDraft(e.target.value)} onBlur={commit}
               onKeyDown={(e) => {
                 if (e.key === "Enter") commit();
                 if (e.key === "Escape") setEditing(false);
               }} />
      ) : (
        <button className="convo-main" onClick={() => onSelect(conversation.id)}
                onDoubleClick={startEdit} title={conversation.title}>
          <span className="convo-title">{conversation.title}</span>
        </button>
      )}
      {!editing && (
        <span className="convo-actions">
          <button className="icon-btn small" onClick={startEdit} aria-label="Rename conversation"><EditIcon width={15} height={15} /></button>
          <button className="icon-btn small danger" aria-label="Delete conversation"
                  onClick={(e) => {
                    e.stopPropagation();
                    if (window.confirm(`Delete "${conversation.title}"?`)) onDelete(conversation.id);
                  }}><TrashIcon width={15} height={15} /></button>
        </span>
      )}
    </li>
  );
}

export default function Sidebar({ conversations, activeId, open, onClose, onNew, onSelect, onRename,
                                  onDelete, onOpenSettings, onOpenAbout }) {
  const [query, setQuery] = useState("");
  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return [...conversations]
      .sort((a, b) => b.updatedAt - a.updatedAt)
      .filter((c) => !q || c.title.toLowerCase().includes(q) ||
        c.messages.some((m) => m.content.toLowerCase().includes(q)));
  }, [conversations, query]);

  return (
    <>
      <div className={`scrim ${open ? "show" : ""}`} onClick={onClose} />
      <aside className={`sidebar ${open ? "open" : ""}`} aria-label="Conversations">
        <div className="sidebar-top">
          <Logo />
          <button className="icon-btn close-sidebar" onClick={onClose} aria-label="Close sidebar"><CloseIcon /></button>
        </div>
        <button className="btn primary new-chat" onClick={() => { onNew(); onClose(); }}>
          <PlusIcon /> New chat
        </button>
        <div className="search">
          <SearchIcon width={16} height={16} />
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search conversations"
                 aria-label="Search conversations" />
        </div>
        <ul className="convo-list">
          {visible.map((c) => (
            <ConversationItem key={c.id} conversation={c} active={c.id === activeId}
                              onSelect={(id) => { onSelect(id); onClose(); }} onRename={onRename} onDelete={onDelete} />
          ))}
          {visible.length === 0 && <li className="empty-note">No conversations match “{query}”.</li>}
        </ul>
        <div className="sidebar-bottom">
          <button className="nav-btn" onClick={onOpenSettings}><SettingsIcon /> Settings</button>
          <button className="nav-btn" onClick={onOpenAbout}><InfoIcon /> About PavanGPT</button>
        </div>
      </aside>
    </>
  );
}
