"use client";

/**
 * 主题切换：浅色/深色/跟随系统，读写 localStorage 并与 ThemeContext 同步。
 */
import { Monitor, Moon, Sun } from "lucide-react";
import { useTheme, type ThemeMode } from "../contexts/ThemeContext";

const MODES: { value: ThemeMode; label: string; icon: typeof Sun }[] = [
  { value: "light", label: "浅色", icon: Sun },
  { value: "dark", label: "深色", icon: Moon },
  { value: "system", label: "跟随系统", icon: Monitor },
];

export default function ThemeToggle({
  compact = false,
}: {
  /** 仅图标，用于窄顶栏 */
  compact?: boolean;
}) {
  const { mode, setMode, resolved } = useTheme();

  if (compact) {
    const cycle: ThemeMode[] = ["light", "dark", "system"];
    const next = () => {
      const i = cycle.indexOf(mode);
      setMode(cycle[(i + 1) % cycle.length]);
    };
    const Icon = resolved === "dark" ? Moon : Sun;
    return (
      <button
        type="button"
        onClick={next}
        title={`主题：${mode === "system" ? "跟随系统" : mode === "dark" ? "深色" : "浅色"}（点击切换）`}
        className="shrink-0 rounded-lg border border-gray-200 bg-white p-2 text-gray-700 shadow-sm hover:bg-gray-50 dark:border-gray-600 dark:bg-gray-800 dark:text-gray-200 dark:hover:bg-gray-700"
      >
        <Icon size={18} aria-hidden />
      </button>
    );
  }

  return (
    <div
      className="inline-flex shrink-0 overflow-hidden rounded-lg border border-gray-200 bg-white shadow-sm dark:border-gray-600 dark:bg-gray-800"
      role="group"
      aria-label="外观主题"
    >
      {MODES.map(({ value, label, icon: Icon }) => (
        <button
          key={value}
          type="button"
          onClick={() => setMode(value)}
          title={label}
          className={`flex items-center gap-1 px-2.5 py-2 text-xs font-medium transition-colors sm:px-3 ${
            mode === value
              ? "bg-gray-900 text-white dark:bg-gray-600 dark:text-white"
              : "text-gray-600 hover:bg-gray-50 dark:text-gray-300 dark:hover:bg-gray-700"
          }`}
        >
          <Icon size={14} className="shrink-0" aria-hidden />
          <span className="hidden sm:inline">{label}</span>
        </button>
      ))}
    </div>
  );
}
