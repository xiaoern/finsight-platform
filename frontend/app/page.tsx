"use client";

/**
 * 首页：FinSight 主对话界面（流式 Agent、知识库检索开关、会话侧栏、图表与节点状态展示）。
 */
import { useState, useEffect, useRef } from "react";
import { BrainCircuit, Send, Play, TrendingUp, ChevronDown, ChevronUp, Loader2, Database, Copy, Check } from "lucide-react";
import ReactMarkdown from "react-markdown";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { useSession } from "./contexts/SessionContext";
import Sidebar from "./components/Sidebar";
import ThemeToggle from "./components/ThemeToggle";

const SELECTED_KB_STORAGE_KEY = "finsight_selected_knowledge_base";
const USE_KB_RETRIEVAL_KEY = "finsight_use_knowledge_retrieval";
const RISK_USE_REASONER_KEY = "finsight_risk_use_reasoner";

/** 与后端 langgraph 节点名一致，用于实时思考栏展示 */
const AGENT_NODE_LABELS: Record<string, string> = {
  intent_classifier: "🔍 意图分析",
  supervisor: "📋 任务规划",
  data_scout: "📊 数据获取",
  quant_analyst: "📈 量化分析",
  risk_manager: "⚠️ 风险评估（R1 推理）",
  editor: "✍️ 撰写研报",
  news_summarizer: "📰 新闻摘要",
  chat_agent: "💬 组织回复",
  knowledge_agent: "📚 知识库检索（RAG）",
};

/** 开启知识库检索时的安抚性说明（按阶段） */
const RAG_COMFORT_BY_NODE: Record<string, string> = {
  intent_classifier:
    "正在理解您的问题，并判断是否需要查阅文档库。这一步很快，请稍候片刻。",
  knowledge_agent:
    "正在从您选择的知识库中检索相关片段、必要时重排序并整合成回答。检索稍慢几秒是正常的，请放心等待。",
  supervisor:
    "正在规划后续步骤，让数据检索与分析衔接得更顺畅。",
  data_scout:
    "正在获取行情、新闻等外部数据；若网络略慢，我们会尽量缩短等待。",
  quant_analyst:
    "正在计算量化指标并准备图表，完成后会一并呈现。",
  risk_manager:
    "正在调用深度推理模型做风险审视，会比普通回复稍慢，但能给出更审慎的结论。",
  editor:
    "正在把分析整理成结构清晰的文字，马上就好。",
  news_summarizer:
    "正在提炼新闻要点，帮您快速抓住关键信息。",
  chat_agent:
    "正在基于当前上下文组织自然、准确的回复。",
};

const RAG_COMFORT_DEFAULT =
  "已开启知识库检索，流水线正在启动。稍作等待，回答通常会更有文档依据。";

function agentStageLabel(node: string) {
  if (!node) return "⏳ 准备中…";
  return AGENT_NODE_LABELS[node] ?? `⚙️ ${node}`;
}

function ragComfortForNode(node: string) {
  if (!node) return RAG_COMFORT_DEFAULT;
  return RAG_COMFORT_BY_NODE[node] ?? RAG_COMFORT_DEFAULT;
}

async function copyTextToClipboard(text: string): Promise<boolean> {
  const t = (text || "").trim();
  if (!t) return false;
  try {
    await navigator.clipboard.writeText(t);
    return true;
  } catch {
    try {
      const el = document.createElement("textarea");
      el.value = t;
      el.setAttribute("readonly", "");
      el.style.position = "fixed";
      el.style.left = "-9999px";
      document.body.appendChild(el);
      el.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(el);
      return ok;
    } catch {
      return false;
    }
  }
}

/** 拼成纯文本，便于粘贴到笔记或 IM */
function buildConversationTranscript(messages: any[]): string {
  const blocks: string[] = [];
  for (const m of messages) {
    if (m.role !== "user" && m.role !== "assistant") continue;
    const label = m.role === "user" ? "用户" : "助手";
    const body = (m.content || "").trim();
    const thought = (m.thought || "").trim();
    if (!body && !thought) continue;
    if (thought && m.role === "assistant") {
      blocks.push(
        `【${label}】`,
        "【推理】",
        thought,
        "",
        "【回复】",
        body || "（无正文）"
      );
    } else {
      blocks.push(`【${label}】`, body || "（无正文）");
    }
    blocks.push("");
  }
  return blocks.join("\n").trim();
}

function buildSingleMessageCopy(m: any): string {
  const body = (m.content || "").trim();
  const thought = (m.thought || "").trim();
  if (m.role === "user") return body;
  if (thought) {
    return `【推理】\n${thought}\n\n【回复】\n${body || "（无正文）"}`;
  }
  return body || "";
}

export default function FinSightPlatform() {
  const { currentSessionId, setCurrentSessionId, createNewSession, loadSessions } = useSession();
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<any[]>([]);
  const [isThinking, setIsThinking] = useState(false);
  const [currentNode, setCurrentNode] = useState("");
  const [expandedThoughts, setExpandedThoughts] = useState<Set<string>>(new Set());
  const [activeThinkingMsg, setActiveThinkingMsg] = useState<string | null>(null);
  /** 仅在本轮请求对应的用户消息下展示「实时思考框」，避免多轮对话时出现多个思考栏 */
  const [streamingUserMsgId, setStreamingUserMsgId] = useState<string | null>(null);
  const [currentThought, setCurrentThought] = useState("");
  const [isThoughtExpanded, setIsThoughtExpanded] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  
  // 知识库相关状态
  const [knowledgeBases, setKnowledgeBases] = useState<string[]>(['default']);
  const [selectedKB, setSelectedKB] = useState<string>('default');
  const [showKBSelector, setShowKBSelector] = useState(false);
  /** 后端 meta：本轮请求携带的库名 + 知识库 Agent 实际检索范围说明 */
  const [retrievalScopeHint, setRetrievalScopeHint] = useState<string>("");
  /** 是否启用知识库检索（关则只走新闻摘要 / 完整研报 / 闲聊） */
  const [useKbRetrieval, setUseKbRetrieval] = useState(true);
  /** 风控阶段是否使用 reasoner（慢但更审慎） */
  const [riskUseReasoner, setRiskUseReasoner] = useState(true);
  /** 复制成功反馈："all" = 整段对话，否则为消息 id */
  const [copyFeedback, setCopyFeedback] = useState<string | null>(null);

  // 欢迎消息
  const welcomeMessage = {
    role: "assistant",
    content: "你好！我是 **FinSight AI**，一个专业的金融投资分析助手 🤖\n\n我可以帮你：\n- 📊 **股票分析**：深度分析个股走势和投资价值\n- 📈 **量化回测**：计算技术指标并生成可视化图表\n- ⚠️ **风险评估**：使用 R1 推理模型进行风险审计\n- 📝 **研报生成**：自动撰写专业投资研究报告\n\n💡 **试试问我**：\n- \"分析比亚迪最近的行情趋势\"\n- \"茅台现在适合买入吗？\"\n- \"什么是移动平均线？\"\n\n有什么我可以帮助你的吗？",
    id: "welcome"
  };

  // 加载会话历史消息
  const loadSessionMessages = async (sessionId: string) => {
    try {
      const response = await fetch(`http://localhost:8000/api/sessions/${sessionId}/messages`);
      if (response.ok) {
        const data = await response.json();
        const formattedMessages = data.map((msg: any) => ({
          role: msg.role,
          content: msg.content,
          thought: msg.thought,
          quantData: msg.quant_data ? JSON.parse(msg.quant_data) : null,
          id: msg.id.toString()
        }));
        setMessages(formattedMessages);
      }
    } catch (error) {
      console.error("加载会话消息失败:", error);
      setMessages([welcomeMessage]);
    }
  };

  // 处理会话切换
  const handleSessionSelect = async (sessionId: string) => {
    setCurrentSessionId(sessionId);
    await loadSessionMessages(sessionId);
  };

  // 处理新建对话
  const handleNewChat = async () => {
    const newSessionId = await createNewSession();
    if (newSessionId) {
      setMessages([welcomeMessage]);
      await loadSessions();
    }
  };

  // 初始化：如果没有当前会话，显示欢迎消息
  useEffect(() => {
    if (!currentSessionId) {
      setMessages([welcomeMessage]);
    }
  }, [currentSessionId]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const v = localStorage.getItem(USE_KB_RETRIEVAL_KEY);
    if (v === "0" || v === "false") setUseKbRetrieval(false);
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const v = localStorage.getItem(RISK_USE_REASONER_KEY);
    if (v === "0" || v === "false") setRiskUseReasoner(false);
  }, []);

  // 加载知识库列表
  useEffect(() => {
    const loadKnowledgeBases = async () => {
      try {
        const response = await fetch('http://localhost:8000/api/knowledge/knowledge-bases');
        const data = await response.json();
        if (data.status === 'success') {
          const kbList = data.data.length > 0 ? data.data : ["default"];
          setKnowledgeBases(kbList);
          const saved =
            typeof window !== "undefined"
              ? localStorage.getItem(SELECTED_KB_STORAGE_KEY)
              : null;
          setSelectedKB((cur) => {
            // 与评估集一致：黄金集固定 knowledge_base_name=「宁德时代」等命名库。
            // 若 localStorage 仍为 default 但库列表里已有命名库，自动选用命名库，避免聊天检索落在空/错的 default。
            if (saved && kbList.includes(saved)) {
              if (
                saved === "default" &&
                kbList.some((k: string) => k !== "default")
              ) {
                const named = kbList.find((k: string) => k !== "default");
                if (named) {
                  if (typeof window !== "undefined") {
                    localStorage.setItem(SELECTED_KB_STORAGE_KEY, named);
                  }
                  return named;
                }
              }
              return saved;
            }
            if (kbList.includes(cur)) return cur;
            const firstNamed = kbList.find((k: string) => k !== "default");
            return firstNamed ?? kbList[0];
          });
        }
      } catch (error) {
        console.error('加载知识库列表失败:', error);
      }
    };
    loadKnowledgeBases();
  }, []);

  // 切换思考过程的展开/折叠状态
  const toggleThought = (messageId: string) => {
    setExpandedThoughts(prev => {
      const newSet = new Set(prev);
      if (newSet.has(messageId)) {
        newSet.delete(messageId);
      } else {
        newSet.add(messageId);
      }
      return newSet;
    });
  };

  // 自动滚动到底部
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages]);

  const flashCopyFeedback = (key: string) => {
    setCopyFeedback(key);
    window.setTimeout(() => {
      setCopyFeedback((cur) => (cur === key ? null : cur));
    }, 2000);
  };

  const handleCopyConversation = async () => {
    const text = buildConversationTranscript(messages);
    if (!text) {
      window.alert("暂无可复制的对话内容");
      return;
    }
    const ok = await copyTextToClipboard(text);
    if (ok) flashCopyFeedback("all");
    else window.alert("复制失败，请检查浏览器是否允许剪贴板权限");
  };

  const handleCopyOneMessage = async (m: any) => {
    const text = buildSingleMessageCopy(m);
    if (!text.trim()) {
      window.alert("本条暂无文字可复制");
      return;
    }
    const ok = await copyTextToClipboard(text);
    if (ok) flashCopyFeedback(String(m.id));
    else window.alert("复制失败，请检查浏览器是否允许剪贴板权限");
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isThinking) return;

    // 如果没有当前会话，先创建一个
    let sessionId = currentSessionId;
    if (!sessionId) {
      sessionId = await createNewSession();
      if (!sessionId) {
        alert("创建会话失败，请重试");
        return;
      }
    }

    const userMsg = { role: "user", content: input, id: Date.now().toString() };
    setMessages(prev => [...prev, userMsg]);
    setInput("");
    setIsThinking(true);
    setStreamingUserMsgId(userMsg.id);

    // 初始化 AI 消息对象，使用唯一 ID
    const tempId = "streaming_" + Date.now();
    setActiveThinkingMsg(tempId);  // 设置当前正在思考的消息ID
    setCurrentThought("");  // 清空之前的思考内容
    setCurrentNode("");  // 清空节点状态
    setRetrievalScopeHint("");  // 由本轮首包 meta 填充
    setIsThoughtExpanded(false);  // 默认折叠
    let aiMsg = {
      role: "assistant",
      content: "",
      thought: "",
      quantData: null as any,
      id: tempId
    };

    // 节流更新：避免过于频繁的 setState
    let updateTimer: NodeJS.Timeout | null = null;
    const scheduleUpdate = () => {
      if (updateTimer) return; // 如果已经有待处理的更新，跳过
      updateTimer = setTimeout(() => {
        setMessages(prev => {
          const otherMsgs = prev.filter(m => m.id !== tempId);
          return [...otherMsgs, { ...aiMsg }];
        });
        updateTimer = null;
      }, 50); // 每 50ms 最多更新一次
    };

    try {
      // 携带 session_id 和 knowledge_base_name 参数
      const response = await fetch(
        `http://localhost:8000/api/chat?message=${encodeURIComponent(input)}&session_id=${sessionId}&knowledge_base_name=${encodeURIComponent(selectedKB)}&use_knowledge_retrieval=${useKbRetrieval}&risk_use_reasoner=${riskUseReasoner}`
      );
      const reader = response.body?.getReader();
      const decoder = new TextDecoder();

      if (!reader) return;

      // 单行 SSE 可能远大于一次 TCP read（尤其 final_data 含长篇研报），必须按行缓冲再 JSON.parse
      let sseLineBuf = "";
      let streamAborted = false;

      const handleSsePayload = (data: any) => {
        if (data.type === "meta") {
          const kbOn = data.use_knowledge_retrieval !== false;
          const req = data.knowledge_base_requested ?? "";
          const hint = data.retrieval_scope_hint ?? "";
          if (kbOn) {
            setRetrievalScopeHint(
              hint
                ? `知识库：开 ｜ 请求库：${req} ｜ ${hint}`
                : `知识库：开 ｜ 请求库：${req}`
            );
          } else {
            setRetrievalScopeHint(
              hint ? `知识库：关 ｜ ${hint}` : "知识库：关 ｜ 仅新闻 / 完整研报 / 闲聊"
            );
          }
        } else if (data.type === "node") {
          setCurrentNode(data.content);
        } else if (data.type === "token") {
          aiMsg.content += data.content;
          scheduleUpdate();
        } else if (data.type === "thought") {
          aiMsg.thought += data.content;
          setCurrentThought((prev) => prev + data.content);
        } else if (data.type === "final_data") {
          const rawData = data.quant_results;
          const safeData = Array.isArray(rawData) ? rawData : [];
          aiMsg.quantData = safeData.map((item: any) => ({
            ...item,
            moving_average_10:
              item.moving_average || item.moving_average_10 || item["10_day_ma"] || item.ma10 || 0,
          }));
          if (data.full_report && String(data.full_report).trim().length > 0) {
            aiMsg.content = data.full_report;
          } else {
            console.warn("[Chat] final_data 中 full_report 为空");
          }
          setMessages((prev) => {
            const otherMsgs = prev.filter((m) => m.id !== tempId);
            return [...otherMsgs, { ...aiMsg }];
          });
        } else if (data.type === "error") {
          const errText = data.content || "系统执行出错，请稍后重试";
          setMessages((prev) => {
            const otherMsgs = prev.filter((m) => m.id !== tempId);
            return [
              ...otherMsgs,
              { role: "assistant", content: errText, id: "error_" + Date.now(), thought: "" },
            ];
          });
          streamAborted = true;
        }
      };

      const consumeSseBuffer = () => {
        let nl: number;
        while ((nl = sseLineBuf.indexOf("\n")) >= 0) {
          const raw = sseLineBuf.slice(0, nl);
          sseLineBuf = sseLineBuf.slice(nl + 1);
          const line = raw.replace(/\r$/, "");
          if (!line.startsWith("data: ")) continue;
          try {
            handleSsePayload(JSON.parse(line.slice(6)));
          } catch (e) {
            console.error("解析 SSE 数据行时出错:", e);
          }
          if (streamAborted) return;
        }
      };

      while (true) {
        const { value, done } = await reader.read();

        if (value) {
          sseLineBuf += decoder.decode(value, { stream: true });
          consumeSseBuffer();
          if (streamAborted) {
            if (updateTimer) {
              clearTimeout(updateTimer);
              updateTimer = null;
            }
            return;
          }
        }

        if (done) {
          if (sseLineBuf.trim()) {
            const line = sseLineBuf.trim().replace(/\r$/, "");
            sseLineBuf = "";
            if (line.startsWith("data: ")) {
              try {
                handleSsePayload(JSON.parse(line.slice(6)));
              } catch (e) {
                console.error("解析 SSE 末行时出错:", e);
              }
            }
          }
          if (updateTimer) {
            clearTimeout(updateTimer);
            updateTimer = null;
          }
          setMessages((prev) => {
            const otherMsgs = prev.filter((m) => m.id !== tempId);
            return [...otherMsgs, { ...aiMsg }];
          });
          break;
        }
      }
    } catch (err) {
      console.error("连接后端失败:", err);
      // 如果报错，给用户一个友好的提示
      setMessages(prev => [
        ...prev.filter(m => m.id !== tempId),
        { role: "assistant", content: "⚠️ 连接后端服务失败，请检查 backend 终端是否已启动 (python -m app.main)。", id: "error_" + Date.now() }
      ]);
    } finally {
      setIsThinking(false);
      setCurrentNode("");
      setActiveThinkingMsg(null);  // 清除思考状态，思考框会自动隐藏
      setStreamingUserMsgId(null);
      setCurrentThought("");  // 清空临时思考内容

      // 刷新会话列表（更新时间戳）
      await loadSessions();
    }
  };

  return (
    <div className="flex h-screen bg-zinc-100 font-sans text-zinc-900 dark:bg-zinc-950 dark:text-zinc-100">
      {/* 侧边栏 */}
      <Sidebar onSessionSelect={handleSessionSelect} onNewChat={handleNewChat} />

      {/* 主内容区 */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-10 flex h-16 shrink-0 items-center justify-between border-b border-zinc-200/80 bg-zinc-50/90 px-4 shadow-sm backdrop-blur-md dark:border-zinc-800 dark:bg-zinc-900/90 sm:px-6">
          <div className="flex items-center gap-2">
            <BrainCircuit className="h-8 w-8 text-blue-600 dark:text-blue-400" />
            <span className="text-xl font-bold tracking-tight">
              FinSight <span className="text-blue-600 dark:text-blue-400">AI</span>
            </span>
          </div>
          
          <div className="flex flex-wrap items-center justify-end gap-3">
            <ThemeToggle />
            <button
              type="button"
              onClick={handleCopyConversation}
              title="将当前对话复制为纯文本（含推理过程，若有）"
              className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-gray-200 bg-white px-3 py-2 text-xs font-medium text-gray-700 shadow-sm hover:bg-gray-50 dark:border-gray-600 dark:bg-gray-800 dark:text-gray-200 dark:hover:bg-gray-700"
            >
              {copyFeedback === "all" ? (
                <Check size={16} className="text-emerald-600" aria-hidden />
              ) : (
                <Copy size={16} className="text-gray-600 dark:text-gray-300" aria-hidden />
              )}
              {copyFeedback === "all" ? "已复制" : "复制对话"}
            </button>
            <button
              type="button"
              title={
                useKbRetrieval
                  ? "关闭后：不再检索上传文档，仅按意图进入新闻摘要或完整研报流程"
                  : "开启后：财报/文档类问题可走知识库检索"
              }
              onClick={() => {
                setUseKbRetrieval((v) => {
                  const n = !v;
                  if (typeof window !== "undefined") {
                    localStorage.setItem(USE_KB_RETRIEVAL_KEY, n ? "1" : "0");
                  }
                  return n;
                });
              }}
              className={`shrink-0 rounded-lg border px-3 py-2 text-xs font-medium transition-colors ${
                useKbRetrieval
                  ? "border-emerald-200 bg-emerald-50 text-emerald-800 hover:bg-emerald-100 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-200 dark:hover:bg-emerald-900/40"
                  : "border-gray-200 bg-gray-100 text-gray-600 hover:bg-gray-200 dark:border-gray-600 dark:bg-gray-800 dark:text-gray-300 dark:hover:bg-gray-700"
              }`}
            >
              {useKbRetrieval ? "知识库检索 · 开" : "知识库检索 · 关"}
            </button>
            <button
              type="button"
              title={
                riskUseReasoner
                  ? "风控阶段将使用 reasoner（更审慎但更慢）"
                  : "风控阶段将使用 chat（更快，但推理更轻）"
              }
              onClick={() => {
                setRiskUseReasoner((v) => {
                  const n = !v;
                  if (typeof window !== "undefined") {
                    localStorage.setItem(RISK_USE_REASONER_KEY, n ? "1" : "0");
                  }
                  return n;
                });
              }}
              className={`shrink-0 rounded-lg border px-3 py-2 text-xs font-medium transition-colors ${
                riskUseReasoner
                  ? "border-purple-200 bg-purple-50 text-purple-800 hover:bg-purple-100 dark:border-purple-800 dark:bg-purple-950/40 dark:text-purple-200 dark:hover:bg-purple-900/40"
                  : "border-gray-200 bg-gray-100 text-gray-600 hover:bg-gray-200 dark:border-gray-600 dark:bg-gray-800 dark:text-gray-300 dark:hover:bg-gray-700"
              }`}
            >
              {riskUseReasoner ? "风控 Reasoner · 开" : "风控 Reasoner · 关"}
            </button>
            {/* 知识库选择器 */}
            <div
              className={`relative flex flex-col items-end gap-0.5 ${useKbRetrieval ? "" : "opacity-60"}`}
              title={
                useKbRetrieval
                  ? undefined
                  : "已关闭知识库检索时，此处库名仍会随请求发送，但不会参与检索"
              }
            >
              <button
                onClick={() => setShowKBSelector(!showKBSelector)}
                className="flex items-center gap-2 rounded-lg border border-purple-200 bg-purple-50 px-4 py-2 text-purple-700 transition-colors hover:bg-purple-100 dark:border-purple-800 dark:bg-purple-950/40 dark:text-purple-200 dark:hover:bg-purple-900/50"
              >
                <Database size={16} />
                <span className="text-sm font-medium">{selectedKB}</span>
                <ChevronDown size={14} />
              </button>
              {retrievalScopeHint ? (
                <span
                  className="max-w-[min(100vw-8rem,20rem)] text-right text-[11px] leading-snug text-gray-500 dark:text-gray-400"
                  title={retrievalScopeHint}
                >
                  {retrievalScopeHint}
                </span>
              ) : null}
              
              {showKBSelector && (
                <div className="absolute right-0 z-50 mt-2 w-64 rounded-lg border border-gray-200 bg-white py-2 shadow-lg dark:border-gray-600 dark:bg-gray-800">
                  <div className="px-3 py-2 text-xs font-semibold uppercase text-gray-500 dark:text-gray-400">
                    选择知识库
                  </div>
                  {knowledgeBases.map((kb) => (
                    <button
                      key={kb}
                      onClick={() => {
                        setSelectedKB(kb);
                        if (typeof window !== "undefined") {
                          localStorage.setItem(SELECTED_KB_STORAGE_KEY, kb);
                        }
                        setShowKBSelector(false);
                      }}
                      className={`w-full px-4 py-2 text-left transition-colors hover:bg-purple-50 dark:hover:bg-purple-900/30 ${
                        selectedKB === kb
                          ? "bg-purple-100 font-medium text-purple-700 dark:bg-purple-900/50 dark:text-purple-200"
                          : "text-gray-700 dark:text-gray-200"
                      }`}
                    >
                      <div className="flex items-center gap-2">
                        <Database size={14} />
                        <span>{kb}</span>
                        {selectedKB === kb && (
                          <span className="ml-auto text-purple-600">✓</span>
                        )}
                      </div>
                    </button>
                  ))}
                  <div className="mt-2 border-t border-gray-200 px-4 py-2 dark:border-gray-600">
                    <a 
                      href="/knowledge" 
                      className="text-xs text-blue-600 hover:text-blue-800 hover:underline dark:text-blue-400 dark:hover:text-blue-300"
                    >
                      📚 管理知识库
                    </a>
                    <p className="mt-1 text-xs text-gray-500 dark:text-gray-400">
                      💡 左侧「知识库检索」关闭时不会查文档，仅按意图走新闻摘要或完整研报。开启时，此处库名作为{" "}
                      <span className="font-semibold text-purple-600">knowledge_base_name</span> 参与检索。
                    </p>
                  </div>
                </div>
              )}
            </div>
            
            {isThinking && (
              <div className="flex items-center gap-3">
                <span className="animate-pulse rounded-full bg-blue-50 px-3 py-1 text-sm font-medium text-blue-700 dark:bg-blue-950/50 dark:text-blue-300">
                  Agent: <span className="uppercase">{currentNode || "Reasoning"}</span>
                </span>
              </div>
            )}
          </div>
        </header>

        <main
          ref={scrollRef}
          className="min-h-0 flex-1 w-full overflow-x-hidden overflow-y-auto [scrollbar-gutter:stable]"
        >
          {/* 全宽滚动：滚动条贴在主栏右缘（参考 Gemini），避免「滚动条右侧一条空白」 */}
          <div className="mx-auto w-full max-w-6xl space-y-8 px-4 py-6 sm:px-6">
        {messages.map((m) => (
          <div key={m.id}>
            {/* 用户消息 / AI 消息（助手侧左侧小 logo） */}
            <div
              className={`flex w-full items-start ${
                m.role === "user" ? "justify-end" : "justify-start gap-3"
              }`}
            >
              {m.role === "assistant" && (
                <div
                  className="mt-1.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-blue-500 to-indigo-600 shadow-md ring-2 ring-white dark:ring-gray-900"
                  title="FinSight AI"
                  aria-hidden
                >
                  <BrainCircuit className="h-[18px] w-[18px] text-white" strokeWidth={2} />
                </div>
              )}
              <div
                className={`relative rounded-2xl p-6 ${
                  m.role === "user"
                    ? "max-w-[min(92%,28rem)] bg-blue-600 text-white shadow-lg sm:max-w-[min(85%,32rem)]"
                    : "min-w-0 max-w-[min(100%,48rem)] border border-zinc-200/90 bg-zinc-50/95 pr-14 shadow-sm dark:border-zinc-700 dark:bg-zinc-900/80"
                }`}
              >
                <button
                  type="button"
                  onClick={() => handleCopyOneMessage(m)}
                  title="复制本条消息"
                  aria-label="复制本条消息"
                  className={
                    m.role === "user"
                      ? "absolute right-2 top-2 rounded-lg p-1.5 text-white/90 hover:bg-white/15"
                      : "absolute right-2 top-2 rounded-lg p-1.5 text-gray-500 hover:bg-gray-100 dark:text-gray-400 dark:hover:bg-gray-800"
                  }
                >
                  {copyFeedback === String(m.id) ? (
                    <Check size={16} className={m.role === "user" ? "text-emerald-200" : "text-emerald-600"} />
                  ) : (
                    <Copy size={16} />
                  )}
                </button>
                {/* 用户消息内容 */}
                {m.role === "user" && (
                  <div className="pr-10 text-base leading-relaxed whitespace-pre-wrap">{m.content}</div>
                )}

                {/* AI 消息内容 */}
                {m.role === "assistant" && (
                  <>
                    {/* 推理过程 - 如果有 thought 内容 */}
                    {m.thought && (
                      <div className="mb-4 rounded-lg border border-purple-200 bg-purple-50 p-4 dark:border-purple-800 dark:bg-purple-950/30">
                        <button
                          onClick={() => toggleThought(m.id)}
                          className="flex w-full items-center justify-between rounded px-2 py-1 transition-colors hover:bg-purple-100 dark:hover:bg-purple-900/40"
                        >
                          <div className="flex items-center gap-2">
                            <Play size={14} className="text-purple-600 dark:text-purple-400" />
                            <span className="text-xs font-semibold uppercase tracking-wide text-purple-700 dark:text-purple-300">
                              R1 推理过程
                            </span>
                            <span className="text-xs text-purple-500 dark:text-purple-400">
                              ({m.thought.length} 字)
                            </span>
                          </div>
                          {expandedThoughts.has(m.id) ? (
                            <ChevronUp size={16} className="text-purple-600 dark:text-purple-400" />
                          ) : (
                            <ChevronDown size={16} className="text-purple-600 dark:text-purple-400" />
                          )}
                        </button>
                        {expandedThoughts.has(m.id) && (
                          <div className="mt-3 max-h-96 overflow-y-auto text-sm leading-relaxed whitespace-pre-wrap text-gray-700 dark:text-gray-300">
                            {m.thought}
                          </div>
                        )}
                      </div>
                    )}

                    {/* AI 回复内容 */}
                    <div className="prose prose-sm max-w-none break-words text-gray-900 dark:prose-invert dark:text-gray-100">
                      <ReactMarkdown
                        components={{
                          a: ({ node, ...props }) => (
                            <a
                              {...props}
                              className="break-all text-blue-600 underline hover:text-blue-800 dark:text-blue-400 dark:hover:text-blue-300"
                              target="_blank"
                              rel="noopener noreferrer"
                            />
                          ),
                          p: ({ node, ...props }) => (
                            <p {...props} className="break-words" />
                          ),
                        }}
                      >
                        {m.content}
                      </ReactMarkdown>
                    </div>

                    {/* 量化图表 */}
                    {m.quantData && m.quantData.length > 0 && (
                      <div className="mt-6 rounded-xl border border-blue-200 bg-gradient-to-br from-blue-50 to-indigo-50 p-6 dark:border-blue-800 dark:from-blue-950/40 dark:to-indigo-950/40">
                        <div className="mb-4 flex items-center gap-2">
                          <TrendingUp className="text-blue-600 dark:text-blue-400" size={20} />
                          <h3 className="text-lg font-semibold text-gray-800 dark:text-gray-100">10日移动平均线</h3>
                        </div>
                        <ResponsiveContainer width="100%" height={300}>
                          <LineChart data={m.quantData}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.5} />
                            <XAxis
                              dataKey="date"
                              tick={{ fontSize: 12, fill: "#64748b" }}
                              stroke="#64748b"
                            />
                            <YAxis
                              tick={{ fontSize: 12, fill: "#64748b" }}
                              stroke="#64748b"
                            />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "rgba(255, 255, 255, 0.96)",
                                border: "1px solid #cbd5e1",
                                borderRadius: "8px",
                                color: "#0f172a",
                              }}
                            />
                            <Line 
                              type="monotone" 
                              dataKey="close" 
                              stroke="#3b82f6" 
                              strokeWidth={2}
                              name="收盘价"
                              dot={{ r: 3 }}
                            />
                            <Line 
                              type="monotone" 
                              dataKey="moving_average_10" 
                              stroke="#f59e0b" 
                              strokeWidth={2}
                              name="10日均线"
                              dot={{ r: 3 }}
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>

            {/* 实时思考框：仅挂在「当前这一轮」的用户消息下，避免历史每条 user 各出现一个 */}
            {m.role === "user" &&
              activeThinkingMsg &&
              streamingUserMsgId !== null &&
              m.id === streamingUserMsgId && (
              <div className="mt-4 flex w-full animate-in fade-in slide-in-from-bottom-4 duration-300 items-start justify-start gap-3">
                <div
                  className="mt-1.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-blue-500 to-indigo-600 opacity-90 shadow-md ring-2 ring-white dark:ring-gray-900"
                  title="FinSight AI"
                  aria-hidden
                >
                  <BrainCircuit className="h-[18px] w-[18px] text-white" strokeWidth={2} />
                </div>
                <div className="min-w-0 max-w-[min(100%,48rem)] rounded-2xl border border-purple-200/90 bg-zinc-50/95 p-4 shadow-lg dark:border-purple-800/80 dark:bg-zinc-900/80">
                  {/* 当前节点状态 */}
                  {useKbRetrieval ? (
                    <div className="mb-3 space-y-2">
                      <div className="flex flex-wrap items-center gap-2 text-sm">
                        <span className="shrink-0 text-gray-600 dark:text-gray-400">当前阶段</span>
                        <span className="rounded-full border border-blue-100 bg-blue-50 px-3 py-1 font-semibold text-blue-700 dark:border-blue-800 dark:bg-blue-950/50 dark:text-blue-300">
                          {agentStageLabel(currentNode)}
                        </span>
                        <span className="rounded-md border border-emerald-100 bg-emerald-50 px-2 py-0.5 text-xs text-emerald-700 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-300">
                          知识库检索 · 已开启
                        </span>
                      </div>
                      <p className="rounded-r-md border-l-2 border-emerald-300 bg-emerald-50/40 py-2 pl-3 pr-2 text-sm leading-relaxed text-gray-600 dark:border-emerald-700 dark:bg-emerald-950/20 dark:text-gray-300">
                        {ragComfortForNode(currentNode)}
                      </p>
                    </div>
                  ) : (
                    <div className="mb-3 flex flex-wrap items-center gap-2 text-sm">
                      <span className="text-gray-600 dark:text-gray-400">当前阶段：</span>
                      <span className="rounded-full bg-blue-50 px-3 py-1 font-semibold text-blue-600 dark:bg-blue-950/50 dark:text-blue-300">
                        {agentStageLabel(currentNode)}
                      </span>
                    </div>
                  )}

                  {/* 思考过程展开按钮 */}
                  <button
                    onClick={() => setIsThoughtExpanded(!isThoughtExpanded)}
                    className="group flex w-full items-center justify-between rounded-lg bg-gradient-to-r from-purple-50 to-indigo-50 px-4 py-3 transition-all duration-200 hover:from-purple-100 hover:to-indigo-100 dark:from-purple-950/30 dark:to-indigo-950/30 dark:hover:from-purple-900/40 dark:hover:to-indigo-900/40"
                  >
                    <div className="flex min-w-0 flex-1 flex-col items-start gap-1 text-left">
                      <div className="flex flex-wrap items-center gap-2 sm:gap-3">
                        <Loader2 size={16} className="shrink-0 animate-spin text-purple-600 dark:text-purple-400" />
                        <span className="text-sm font-medium text-purple-700 dark:text-purple-300">
                          {currentThought
                            ? "FinSight 正在深度思考…"
                            : useKbRetrieval
                              ? `${agentStageLabel(currentNode)} · 进行中`
                              : "FinSight 正在处理…"}
                        </span>
                        {currentThought ? (
                          <span className="rounded-full border border-purple-100 bg-white px-2 py-0.5 text-xs text-purple-500 dark:border-purple-800 dark:bg-gray-800 dark:text-purple-300">
                            {currentThought.length} 字
                          </span>
                        ) : null}
                      </div>
                      {useKbRetrieval && !currentThought ? (
                        <span className="pl-7 text-xs text-purple-600/90 sm:pl-[1.75rem] dark:text-purple-400/90">
                          请稍候，系统正在为您查找与整合信息
                        </span>
                      ) : null}
                    </div>
                    {isThoughtExpanded ? (
                      <ChevronUp size={16} className="text-purple-600 group-hover:text-purple-700 dark:text-purple-400 dark:group-hover:text-purple-300" />
                    ) : (
                      <ChevronDown size={16} className="text-purple-600 group-hover:text-purple-700 dark:text-purple-400 dark:group-hover:text-purple-300" />
                    )}
                  </button>
                  
                  {/* 展开的思考内容 */}
                  {isThoughtExpanded && (
                    <div className="mt-3 animate-in rounded-lg border border-purple-200 bg-purple-50 p-4 duration-300 slide-in-from-top dark:border-purple-800 dark:bg-purple-950/30">
                      <div className="mb-2 flex items-center gap-2 border-b border-purple-200 pb-2 dark:border-purple-800">
                        <Play size={12} className="text-purple-600 dark:text-purple-400" />
                        <span className="text-xs font-semibold uppercase tracking-wide text-purple-700 dark:text-purple-300">
                          R1 推理过程
                        </span>
                      </div>
                      {currentThought ? (
                        <div className="max-h-96 overflow-y-auto text-sm leading-relaxed whitespace-pre-wrap text-gray-700 dark:text-gray-300">
                          {currentThought}
                        </div>
                      ) : (
                        <div className="text-sm italic text-gray-500 dark:text-gray-400">
                          {currentNode === "risk_manager" 
                            ? "正在等待 R1 推理结果..." 
                            : "当前阶段不涉及深度推理，只有风险评估阶段才会显示思考过程"}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        ))}
          </div>
        </main>

        <footer className="shrink-0 border-t border-zinc-200/80 bg-zinc-50/90 px-4 py-5 backdrop-blur-md dark:border-zinc-800 dark:bg-zinc-900/90 sm:px-6">
          <form onSubmit={handleSubmit} className="relative mx-auto max-w-4xl">
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="分析比亚迪最近10天的行情趋势..."
              className="w-full rounded-2xl border-none bg-gray-100 py-4 pl-6 pr-16 text-lg text-gray-900 placeholder:text-gray-500 focus:ring-2 focus:ring-blue-500 dark:bg-gray-800 dark:text-gray-100 dark:placeholder:text-gray-500"
            />
            <button
              type="submit"
              disabled={isThinking || !input.trim()}
              className="absolute right-2 top-2 bottom-2 px-5 bg-blue-600 text-white rounded-xl hover:bg-blue-700 disabled:bg-gray-300 transition-colors"
            >
              <Send size={20} />
            </button>
          </form>
        </footer>
      </div>
    </div>
  );
}