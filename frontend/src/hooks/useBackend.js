import { useCallback, useEffect, useState } from "react";
import { getHealth, getModelInfo, getSettings } from "../services/api";

/**
 * Tracks the backend: "connecting" -> "online" | "no-model" | "offline".
 * Free hosting may sleep, so while offline we keep retrying every few seconds.
 */
export function useBackend() {
  const [state, setState] = useState({ status: "connecting", info: null, settings: null });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    let timer;
    async function poll() {
      try {
        const health = await getHealth();
        const [info, settings] = await Promise.all([getModelInfo(), getSettings()]);
        if (cancelled) return;
        setState({ status: health.model_loaded ? "online" : "no-model", info, settings });
        if (!health.model_loaded) timer = setTimeout(poll, 15000);
      } catch {
        if (cancelled) return;
        setState((s) => ({ ...s, status: "offline" }));
        timer = setTimeout(poll, 5000);
      }
    }
    poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [attempt]);

  const retry = useCallback(() => {
    setState((s) => ({ ...s, status: "connecting" }));
    setAttempt((a) => a + 1);
  }, []);

  return { ...state, retry };
}
