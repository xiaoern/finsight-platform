"use client";

/**
 * 主题上下文：解析模式、监听系统 prefers-color-scheme、向 document.documentElement 挂 class。
 */
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";

export type ThemeMode = "light" | "dark" | "system";

const STORAGE_KEY = "finsight_theme";

function systemPrefersDark(): boolean {
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}

function applyDomClass(mode: ThemeMode) {
  const root = document.documentElement;
  let dark = false;
  if (mode === "dark") dark = true;
  else if (mode === "light") dark = false;
  else dark = systemPrefersDark();
  root.classList.toggle("dark", dark);
}

type ThemeContextValue = {
  mode: ThemeMode;
  /** 实际生效的亮/暗（解析 system 之后） */
  resolved: "light" | "dark";
  setMode: (m: ThemeMode) => void;
};

const ThemeContext = createContext<ThemeContextValue | null>(null);

export function ThemeProvider({ children }: { children: React.ReactNode }) {
  const [mode, setModeState] = useState<ThemeMode>("system");
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw === "light" || raw === "dark" || raw === "system") {
        setModeState(raw);
        applyDomClass(raw);
      } else {
        applyDomClass("system");
      }
    } catch {
      applyDomClass("system");
    }
  }, []);

  useEffect(() => {
    if (!mounted || mode !== "system") return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => applyDomClass("system");
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [mounted, mode]);

  const setMode = useCallback((m: ThemeMode) => {
    setModeState(m);
    try {
      localStorage.setItem(STORAGE_KEY, m);
    } catch {
      /* ignore */
    }
    applyDomClass(m);
  }, []);

  const resolved: "light" | "dark" = useMemo(() => {
    if (mode === "dark") return "dark";
    if (mode === "light") return "light";
    if (typeof window === "undefined") return "light";
    return systemPrefersDark() ? "dark" : "light";
  }, [mode, mounted]);

  const value = useMemo(
    () => ({ mode, setMode, resolved }),
    [mode, setMode, resolved]
  );

  return (
    <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>
  );
}

export function useTheme() {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error("useTheme 必须在 ThemeProvider 内使用");
  }
  return ctx;
}
