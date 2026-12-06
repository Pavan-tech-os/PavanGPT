// All communication with the PavanGPT Python backend lives here (Fetch API only).
const env = typeof import.meta !== "undefined" && import.meta.env ? import.meta.env : {};
export const API_BASE = (env.VITE_API_BASE_URL || "http://localhost:8000").replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function toApiError(res) {
  let message = `Request failed (${res.status}).`;
  try {
    const body = await res.json();
    if (typeof body.detail === "string") message = body.detail;
    else if (Array.isArray(body.detail)) message = body.detail.map((d) => d.msg).join("; ");
  } catch {
    /* body was not JSON */
  }
  return new ApiError(message, res.status);
}

async function request(path, init) {
  try {
    return await fetch(`${API_BASE}${path}`, init);
  } catch (err) {
    if (err && err.name === "AbortError") throw err;
    throw new ApiError("Cannot reach the PavanGPT server. It may be waking up; try again in a moment.");
  }
}

async function getJson(path) {
  const res = await request(path);
  if (!res.ok) throw await toApiError(res);
  return res.json();
}

export const getHealth = () => getJson("/api/health");
export const getModelInfo = () => getJson("/api/model-info");
export const getSettings = () => getJson("/api/settings");

// Forget a conversation's server-side history. Failures are harmless, so they are ignored.
export async function deleteSession(sessionId) {
  try {
    await fetch(`${API_BASE}/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  } catch {
    /* ignore */
  }
}

/**
 * Send a chat message and stream the reply (Server-Sent Events over fetch).
 * onToken(token, fullReplySoFar) is called for every piece of text.
 * Resolves with { reply, finishReason }. Aborting `signal` rejects with an AbortError.
 */
export async function streamChat({ sessionId, message = "", regenerate = false, history = [],
                                   options = {}, signal, onToken }) {
  const res = await request("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, message, regenerate, history, stream: true, ...options }),
    signal,
  });
  if (!res.ok) throw await toApiError(res);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let reply = "";
  let finishReason = null;

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let end;
    while ((end = buffer.indexOf("\n\n")) !== -1) {  // one SSE event per blank line
      const rawEvent = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const line = rawEvent.split("\n").find((l) => l.startsWith("data: "));
      if (!line) continue;
      const event = JSON.parse(line.slice(6));
      if (event.error) throw new ApiError(event.error, 500);
      if (event.token) {
        reply += event.token;
        if (onToken) onToken(event.token, reply);
      }
      if (event.done) finishReason = event.finish_reason;
    }
  }
  return { reply, finishReason };
}
