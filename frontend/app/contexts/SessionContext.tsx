"use client";

/**
 * 会话上下文：拉取/创建/删除后端会话、维护 currentSessionId，供聊天页与侧栏共用。
 */
import {
  createContext,
  useContext,
  useState,
  useEffect,
  useCallback,
  ReactNode,
} from "react";

interface Session {
  session_id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

interface SessionContextType {
  currentSessionId: string | null;
  sessions: Session[];
  /** 最近一次拉取会话列表失败时的说明（空表示无错误） */
  sessionsError: string | null;
  setCurrentSessionId: (id: string | null) => void;
  createNewSession: () => Promise<string>;
  loadSessions: () => Promise<void>;
  deleteSession: (id: string) => Promise<void>;
}

const SessionContext = createContext<SessionContextType | undefined>(undefined);

export function SessionProvider({ children }: { children: ReactNode }) {
  const [currentSessionId, setCurrentSessionId] = useState<string | null>(null);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [sessionsError, setSessionsError] = useState<string | null>(null);

  const loadSessions = useCallback(async () => {
    try {
      const response = await fetch("http://localhost:8000/api/sessions");
      if (!response.ok) {
        const t = await response.text().catch(() => "");
        setSessionsError(
          `加载失败（HTTP ${response.status}）${t ? `：${t.slice(0, 120)}` : "，请确认后端已启动"}`
        );
        return;
      }
      const data = await response.json();
      if (!Array.isArray(data)) {
        console.error("加载会话列表：返回非数组", data);
        setSessions([]);
        setSessionsError("接口返回格式异常，无法展示历史对话");
        return;
      }
      setSessions(data as Session[]);
      setSessionsError(null);
    } catch (error) {
      console.error("加载会话列表失败:", error);
      setSessionsError(
        "无法连接 http://localhost:8000 ，请确认 backend 已启动且端口一致"
      );
    }
  }, []);

  // 创建新会话
  const createNewSession = async (): Promise<string> => {
    try {
      const response = await fetch("http://localhost:8000/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "新对话" })
      });
      
      if (response.ok) {
        const newSession = await response.json();
        setSessions((prev) => [newSession, ...prev]);
        setSessionsError(null);
        setCurrentSessionId(newSession.session_id);
        return newSession.session_id;
      }
    } catch (error) {
      console.error("创建会话失败:", error);
    }
    return "";
  };

  // 删除会话
  const deleteSession = async (id: string) => {
    try {
      const response = await fetch(`http://localhost:8000/api/sessions/${id}`, {
        method: "DELETE"
      });
      
      if (response.ok) {
        setSessions(prev => prev.filter(s => s.session_id !== id));
        if (currentSessionId === id) {
          setCurrentSessionId(null);
        }
      }
    } catch (error) {
      console.error("删除会话失败:", error);
    }
  };

  useEffect(() => {
    void loadSessions();
  }, [loadSessions]);

  useEffect(() => {
    const onVisible = () => {
      if (document.visibilityState === "visible") void loadSessions();
    };
    document.addEventListener("visibilitychange", onVisible);
    return () => document.removeEventListener("visibilitychange", onVisible);
  }, [loadSessions]);

  return (
    <SessionContext.Provider
      value={{
        currentSessionId,
        sessions,
        sessionsError,
        setCurrentSessionId,
        createNewSession,
        loadSessions,
        deleteSession
      }}
    >
      {children}
    </SessionContext.Provider>
  );
}

export function useSession() {
  const context = useContext(SessionContext);
  if (!context) {
    throw new Error("useSession must be used within SessionProvider");
  }
  return context;
}







