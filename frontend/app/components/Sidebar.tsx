"use client";

/**
 * 侧栏：会话列表、新建/切换/删除对话，以及进入知识库页的入口。
 */
import { Plus, MessageSquare, Trash2, ChevronLeft, ChevronRight, Database } from "lucide-react";
import { useSession } from "../contexts/SessionContext";
import { useState } from "react";
import Link from "next/link";

interface SidebarProps {
  onSessionSelect: (sessionId: string) => void;
  onNewChat: () => void;
}

export default function Sidebar({ onSessionSelect, onNewChat }: SidebarProps) {
  const { currentSessionId, sessions, sessionsError, deleteSession, loadSessions } =
    useSession();
  const [isCollapsed, setIsCollapsed] = useState(false);

  const handleDelete = async (e: React.MouseEvent, sessionId: string) => {
    e.stopPropagation();
    if (confirm("确定要删除这个对话吗？")) {
      await deleteSession(sessionId);
    }
  };

  /** 解析后端 ISO 时间：带 +00:00 的按标准解析；无时区后缀的按 UTC 解析（兼容历史 naive UTC 序列化） */
  const parseBackendDate = (dateString: string) => {
    const s = (dateString || "").trim();
    if (!s) return new Date(NaN);
    if (/[zZ]|[+-]\d{2}:?\d{2}$/.test(s)) return new Date(s);
    if (/^\d{4}-\d{2}-\d{2}T/.test(s)) return new Date(s.endsWith("Z") ? s : `${s}Z`);
    return new Date(s);
  };

  const formatDate = (dateString: string) => {
    const date = parseBackendDate(dateString);
    const now = new Date();
    if (Number.isNaN(date.getTime())) return "—";
    const diffMs = now.getTime() - date.getTime();
    const diffMins = Math.floor(diffMs / 60000);
    const diffHours = Math.floor(diffMs / 3600000);
    const diffDays = Math.floor(diffMs / 86400000);

    if (diffMs < 0) return "刚刚";
    if (diffMins < 1) return "刚刚";
    if (diffMins < 60) return `${diffMins}分钟前`;
    if (diffHours < 24) return `${diffHours}小时前`;
    if (diffDays < 7) return `${diffDays}天前`;
    return date.toLocaleDateString("zh-CN", { month: "short", day: "numeric" });
  };

  if (isCollapsed) {
    return (
      <div className="flex w-16 flex-col items-center border-r border-zinc-200/80 bg-zinc-50 py-4 dark:border-zinc-800 dark:bg-zinc-900">
        <button
          onClick={() => setIsCollapsed(false)}
          className="mb-2 rounded-lg p-3 transition-colors hover:bg-zinc-200/80 dark:hover:bg-zinc-800"
          title="展开侧边栏"
        >
          <ChevronRight className="text-zinc-500 dark:text-zinc-400" size={20} />
        </button>
        {sessionsError ? (
          <p
            className="mb-2 max-w-[3.5rem] text-center text-[9px] leading-tight text-amber-600 dark:text-amber-400"
            title={sessionsError}
          >
            加载失败
          </p>
        ) : sessions.length > 0 ? (
          <p
            className="mb-2 max-w-[3.5rem] text-center text-[10px] leading-tight text-zinc-500 dark:text-zinc-400"
            title="收起时仅显示摘要，点 ◀ 展开可看完整标题"
          >
            {sessions.length} 个会话
          </p>
        ) : null}
        {sessions.length > 0 ? (
          <div className="mb-2 flex max-h-40 flex-col items-center gap-1.5 overflow-y-auto px-0.5">
            {sessions.map((session) => (
              <button
                key={session.session_id}
                type="button"
                title={session.title}
                onClick={() => {
                  setIsCollapsed(false);
                  onSessionSelect(session.session_id);
                }}
                className={`h-2 w-2 shrink-0 rounded-full transition-transform hover:scale-125 ${
                  currentSessionId === session.session_id
                    ? "bg-blue-600 ring-2 ring-blue-300 dark:ring-blue-800"
                    : "bg-zinc-400 dark:bg-zinc-600"
                }`}
              />
            ))}
          </div>
        ) : null}
        <button
          onClick={onNewChat}
          className="mb-2 rounded-lg bg-blue-600 p-3 transition-colors hover:bg-blue-700"
          title="新建对话"
        >
          <Plus className="text-white" size={20} />
        </button>
        <Link
          href="/knowledge"
          className="rounded-lg bg-purple-600 p-3 transition-colors hover:bg-purple-700"
          title="知识库"
        >
          <Database className="text-white" size={20} />
        </Link>
      </div>
    );
  }

  return (
    <div className="flex w-72 flex-col border-r border-zinc-200/80 bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-900">
      {/* 头部 */}
      <div className="flex items-center justify-between border-b border-zinc-200/80 p-4 dark:border-zinc-800">
        <h2 className="text-lg font-semibold text-zinc-900 dark:text-zinc-50">对话历史</h2>
        <button
          onClick={() => setIsCollapsed(true)}
          className="rounded-lg p-2 transition-colors hover:bg-zinc-200/80 dark:hover:bg-zinc-800"
          title="收起侧边栏"
        >
          <ChevronLeft className="text-zinc-500 dark:text-zinc-400" size={18} />
        </button>
      </div>

      {/* 新建对话按钮 */}
      <div className="space-y-2 p-4">
        <button
          onClick={onNewChat}
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-blue-600 px-4 py-3 font-medium text-white shadow-lg transition-colors hover:bg-blue-700"
        >
          <Plus size={20} />
          <span>新建对话</span>
        </button>
        
        <Link
          href="/knowledge"
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-purple-600 px-4 py-3 font-medium text-white shadow-lg transition-colors hover:bg-purple-700"
        >
          <Database size={20} />
          <span>知识库管理</span>
        </Link>
      </div>

      {/* 会话列表 */}
      <div className="flex-1 overflow-y-auto px-3 pb-4">
        {sessionsError ? (
          <div className="mt-6 space-y-3 rounded-lg border border-amber-200 bg-amber-50/90 p-3 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-100">
            <p className="leading-relaxed">{sessionsError}</p>
            <button
              type="button"
              onClick={() => void loadSessions()}
              className="w-full rounded-lg bg-amber-600 px-2 py-2 font-medium text-white hover:bg-amber-700 dark:bg-amber-700 dark:hover:bg-amber-600"
            >
              重试加载
            </button>
          </div>
        ) : sessions.length === 0 ? (
          <div className="mt-8 text-center text-sm text-zinc-500 dark:text-zinc-400">
            暂无历史对话
            <p className="mt-2 text-xs leading-relaxed text-zinc-400 dark:text-zinc-500">
              对话记录保存在后端数据库；若曾更换数据库或清空库，列表会为空。
            </p>
          </div>
        ) : (
          <div className="space-y-2">
            {sessions.map((session) => (
              <div
                key={session.session_id}
                onClick={() => onSessionSelect(session.session_id)}
                className={`group relative flex cursor-pointer items-start gap-3 rounded-lg p-3 transition-all ${
                  currentSessionId === session.session_id
                    ? "bg-blue-600 text-white"
                    : "bg-zinc-200/70 text-zinc-800 hover:bg-zinc-300/80 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700"
                }`}
              >
                <MessageSquare
                  size={18}
                  className={`mt-0.5 flex-shrink-0 ${
                    currentSessionId === session.session_id
                      ? "text-white"
                      : "text-zinc-500 dark:text-zinc-400"
                  }`}
                />
                <div className="flex-1 min-w-0">
                  <div className="text-sm font-medium truncate">
                    {session.title}
                  </div>
                  <div
                    className={`mt-1 text-xs ${
                      currentSessionId === session.session_id
                        ? "text-blue-200"
                        : "text-zinc-500 dark:text-zinc-400"
                    }`}
                  >
                    {formatDate(session.updated_at)}
                  </div>
                </div>
                <button
                  onClick={(e) => handleDelete(e, session.session_id)}
                  className={`rounded p-1.5 opacity-0 transition-all group-hover:opacity-100 ${
                    currentSessionId === session.session_id
                      ? "hover:bg-blue-700"
                      : "hover:bg-zinc-200/80 dark:hover:bg-zinc-600"
                  }`}
                  title="删除对话"
                >
                  <Trash2
                    size={14}
                    className={
                      currentSessionId === session.session_id
                        ? "text-white"
                        : "text-zinc-500 dark:text-zinc-400"
                    }
                  />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}


