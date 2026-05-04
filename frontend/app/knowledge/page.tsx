'use client';

/**
 * 知识库页：文档上传/列表/删除，与后端 /knowledge API 对接；与首页共用本地存储的选中库名。
 */
import { useState, useEffect, useRef } from 'react';
import { Upload, FileText, Trash2, CheckCircle, AlertCircle, Loader2, ArrowLeft } from 'lucide-react';
import Link from 'next/link';
import ThemeToggle from '../components/ThemeToggle';

interface Document {
  id: number;
  filename: string;
  file_type: string;
  file_size: number;
  upload_time: string;
  total_chunks: number;
}

/** 与首页聊天共用，刷新/重启前端后仍选中同一知识库 */
const SELECTED_KB_STORAGE_KEY = 'finsight_selected_knowledge_base';

export default function KnowledgeBase() {
  const [documents, setDocuments] = useState<Document[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [message, setMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [knowledgeBases, setKnowledgeBases] = useState<string[]>([]);
  const [selectedKB, setSelectedKB] = useState<string>('default');
  const [newKBName, setNewKBName] = useState<string>('');
  const [showNewKBInput, setShowNewKBInput] = useState(false);
  /** 知识库名称列表已从后端拉取完成后再响应 selectedKB 的文档拉取，避免首屏竞态 */
  const [kbListReady, setKbListReady] = useState(false);
  /** 忽略过期的 documents 请求（例如先请求了 default 后改选宁德时代，慢的那次不能覆盖结果） */
  const documentsFetchSeq = useRef(0);
  /** 避免挂载流程已拉过文档后，kbListReady 触发的 effect 再拉一次 */
  const skipSelectedKbEffectOnce = useRef(true);
  /** 与 selectedKB 同步，供 loadKnowledgeBases 异步回调里读取「当前下拉框」避免闭包永远是 initial default */
  const selectedKbRef = useRef(selectedKB);
  selectedKbRef.current = selectedKB;

  /** 返回解析后的当前应选知识库名（必须同步算出，不能依赖 setState 回调里改外层变量，否则 return 常为 default） */
  const loadKnowledgeBases = async (): Promise<string> => {
    const saved =
      typeof window !== 'undefined'
        ? localStorage.getItem(SELECTED_KB_STORAGE_KEY)
        : null;
    try {
      console.log('[LoadKB] 开始加载知识库列表');
      const response = await fetch('http://localhost:8000/api/knowledge/knowledge-bases');
      const data = await response.json();
      console.log('[LoadKB] 后端返回的知识库列表:', data);

      if (data.status !== 'success') {
        setKnowledgeBases(['default']);
        setSelectedKB('default');
        return 'default';
      }

      let kbList: string[] =
        Array.isArray(data.data) && data.data.length > 0 ? [...data.data] : [];
      if (saved && !kbList.includes(saved)) {
        kbList = [saved, ...kbList];
      }
      if (kbList.length === 0) {
        kbList = ['default'];
      }

      const current = selectedKbRef.current;
      let resolved: string;
      if (saved && kbList.includes(saved)) {
        resolved = saved;
      } else if (kbList.includes(current)) {
        resolved = current;
      } else {
        resolved = kbList[0];
      }
      console.log('[LoadKB] 解析选中知识库:', resolved, '列表:', kbList, 'saved=', saved, 'current=', current);

      setSelectedKB(resolved);
      setKnowledgeBases(kbList);
      return resolved;
    } catch (error) {
      console.error('[LoadKB] 加载知识库列表失败:', error);
      const fallback = saved && saved.length > 0 ? saved : 'default';
      setKnowledgeBases([fallback, 'default'].filter((v, i, a) => a.indexOf(v) === i));
      setSelectedKB(fallback);
      return fallback;
    }
  };

  const loadDocumentsForKb = async (kbName: string) => {
    const seq = ++documentsFetchSeq.current;
    try {
      const url = `http://localhost:8000/api/knowledge/documents?knowledge_base_name=${encodeURIComponent(kbName)}`;
      const response = await fetch(url);
      if (seq !== documentsFetchSeq.current) return;
      const data = await response.json();
      if (seq !== documentsFetchSeq.current) return;
      if (data.status === 'success') {
        setDocuments(data.data);
      }
    } catch (error) {
      console.error('加载文档列表失败:', error);
    }
  };

  const loadDocuments = () => loadDocumentsForKb(selectedKB);

  // 上传文件
  const handleUpload = async (file: File) => {
    if (!file) return;

    // 验证文件类型
    const fileExt = file.name.split('.').pop()?.toLowerCase();
    if (!['pdf', 'txt'].includes(fileExt || '')) {
      setMessage({ type: 'error', text: '仅支持 PDF 和 TXT 文件' });
      return;
    }

    // 使用当前选中的知识库
    const kbName = selectedKB;
    
    console.log('[Upload] 准备上传文件到知识库:', kbName);

    setUploading(true);
    setUploadProgress(0);
    setMessage(null);

    const formData = new FormData();
    formData.append('file', file);
    formData.append('knowledge_base_name', kbName);
    
    console.log('[Upload] FormData 内容:');
    console.log('  - file:', file.name);
    console.log('  - knowledge_base_name:', kbName);

    try {
      // 模拟上传进度
      const progressInterval = setInterval(() => {
        setUploadProgress((prev) => Math.min(prev + 10, 90));
      }, 200);

      const response = await fetch('http://localhost:8000/api/knowledge/upload', {
        method: 'POST',
        body: formData,
      });

      clearInterval(progressInterval);
      setUploadProgress(100);

      const data = await response.json();

      if (data.status === 'success') {
        console.log('[Upload] 上传成功，当前知识库:', kbName);
        setMessage({ type: 'success', text: `上传成功！已分块 ${data.data.total_chunks} 个片段到知识库：${kbName}` });
        if (typeof window !== 'undefined') {
          localStorage.setItem(SELECTED_KB_STORAGE_KEY, kbName);
        }
        selectedKbRef.current = kbName;

        // 先重新加载文档列表
        await loadKnowledgeBases();
        await loadDocumentsForKb(kbName);
        
        console.log('[Upload] 上传流程完成');
      } else {
        setMessage({ type: 'error', text: data.detail || '上传失败' });
      }
    } catch (error) {
      setMessage({ type: 'error', text: '上传失败，请检查网络连接' });
    } finally {
      setUploading(false);
      setTimeout(() => setUploadProgress(0), 1000);
    }
  };

  // 删除文档
  const handleDelete = async (docId: number) => {
    if (!confirm('确定要删除这个文档吗？')) return;

    try {
      const response = await fetch(`http://localhost:8000/api/knowledge/documents/${docId}`, {
        method: 'DELETE',
      });

      const data = await response.json();
      if (data.status === 'success') {
        setMessage({ type: 'success', text: '删除成功' });
        
        // 重新加载文档列表
        await loadDocuments();
        
        // 重新加载知识库列表（如果该知识库没有文档了，会从列表中移除）
        await loadKnowledgeBases();
        
        // 如果当前知识库已经没有文档了，切换到 default
        const updatedDocs = await fetch(`http://localhost:8000/api/knowledge/documents?knowledge_base_name=${selectedKB}`);
        const docsData = await updatedDocs.json();
        if (docsData.data.length === 0 && selectedKB !== 'default') {
          setSelectedKB('default');
        }
      }
    } catch (error) {
      setMessage({ type: 'error', text: '删除失败' });
    }
  };

  // 拖拽处理
  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleUpload(e.dataTransfer.files[0]);
    }
  };

  // 格式化文件大小
  const formatFileSize = (bytes: number) => {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  };

  // 挂载：先拉知识库列表，再拉文档（顺序执行，避免 default/宁德时代 请求乱序覆盖）
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const kb = await loadKnowledgeBases();
      if (cancelled) return;
      setKbListReady(true);
      await loadDocumentsForKb(kb);
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // 用户切换知识库（列表已就绪后；跳过挂载时已执行过的那一次）
  useEffect(() => {
    if (!kbListReady || !selectedKB) return;
    if (skipSelectedKbEffectOnce.current) {
      skipSelectedKbEffectOnce.current = false;
      return;
    }
    console.log('[Effect] 知识库切换到:', selectedKB, '重新加载文档');
    loadDocumentsForKb(selectedKB);
  }, [selectedKB, kbListReady]);

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-100 via-purple-50 to-slate-100 p-8 dark:from-slate-900 dark:via-purple-900 dark:to-slate-900">
      <div className="mx-auto max-w-6xl">
        {/* 返回按钮和标题 */}
        <div className="mb-8 flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <Link
              href="/"
              className="mb-4 inline-flex items-center gap-2 text-purple-700 transition-colors hover:text-purple-900 dark:text-purple-300 dark:hover:text-white"
            >
              <ArrowLeft size={20} />
              <span>返回聊天</span>
            </Link>
            <h1 className="mb-2 text-4xl font-bold text-gray-900 dark:text-white">知识库管理</h1>
            <p className="text-purple-800 dark:text-purple-300">
              上传金融研报、财报或量化策略文档，让 AI 智能体参考私有数据
            </p>
          </div>
          <div className="shrink-0 self-start sm:mt-8">
            <ThemeToggle />
          </div>
        </div>

        {/* 消息提示 */}
        {message && (
          <div
            className={`mb-6 flex items-center gap-3 rounded-lg border p-4 ${
              message.type === 'success'
                ? 'border-green-200 bg-green-50 text-green-800 dark:border-green-500/50 dark:bg-green-500/20 dark:text-green-300'
                : 'border-red-200 bg-red-50 text-red-800 dark:border-red-500/50 dark:bg-red-500/20 dark:text-red-300'
            }`}
          >
            {message.type === 'success' ? <CheckCircle size={20} /> : <AlertCircle size={20} />}
            <span>{message.text}</span>
          </div>
        )}

        {/* 知识库选择器 */}
        <div className="mb-6 rounded-xl border border-gray-200 bg-white/90 p-6 shadow-sm backdrop-blur-sm dark:border-transparent dark:bg-slate-800/50">
          <h2 className="mb-4 text-xl font-bold text-gray-900 dark:text-white">选择知识库</h2>
          <div className="flex gap-3">
            <select
              value={selectedKB}
              onChange={(e) => {
                const newKB = e.target.value;
                console.log('[Select] 切换知识库:', selectedKB, '->', newKB);
                setSelectedKB(newKB);
                if (typeof window !== 'undefined') {
                  localStorage.setItem(SELECTED_KB_STORAGE_KEY, newKB);
                }
                setShowNewKBInput(false);
                // 不需要手动调用 loadDocuments，useEffect 会自动触发
              }}
              className="flex-1 rounded-lg border border-gray-300 bg-white px-4 py-3 text-gray-900 outline-none focus:border-purple-500 focus:ring-2 focus:ring-purple-500/50 dark:border-slate-600 dark:bg-slate-700 dark:text-white"
            >
              {knowledgeBases.map((kb) => (
                <option key={kb} value={kb}>
                  {kb}
                </option>
              ))}
            </select>
            <button
              onClick={() => setShowNewKBInput(!showNewKBInput)}
              className="px-6 py-3 bg-purple-600 hover:bg-purple-700 text-white rounded-lg transition-colors"
            >
              {showNewKBInput ? '取消' : '新建知识库'}
            </button>
          </div>
          
          {showNewKBInput && (
            <div className="mt-4">
              <div className="flex gap-3">
                <input
                  type="text"
                  value={newKBName}
                  onChange={(e) => setNewKBName(e.target.value)}
                  onKeyPress={(e) => {
                    if (e.key === 'Enter' && newKBName.trim()) {
                      const newKB = newKBName.trim();
                      
                      // 先添加到知识库列表中
                      if (!knowledgeBases.includes(newKB)) {
                        setKnowledgeBases([...knowledgeBases, newKB]);
                      }
                      
                      // 切换到新知识库
                      setSelectedKB(newKB);
                      if (typeof window !== 'undefined') {
                        localStorage.setItem(SELECTED_KB_STORAGE_KEY, newKB);
                      }
                      setShowNewKBInput(false);
                      setNewKBName('');
                      setMessage({ type: 'success', text: `已切换到知识库：${newKB}，现在可以上传文档` });
                      
                      // 清空文档列表
                      setDocuments([]);
                    }
                  }}
                  placeholder="输入新知识库名称（如：比亚迪研报、茅台财报）"
                  className="flex-1 rounded-lg border border-gray-300 bg-white px-4 py-3 text-gray-900 outline-none focus:border-purple-500 focus:ring-2 focus:ring-purple-500/50 dark:border-slate-600 dark:bg-slate-700 dark:text-white"
                />
                <button
                  onClick={async () => {
                    if (newKBName.trim()) {
                      const newKB = newKBName.trim();
                      
                      // 先添加到知识库列表中
                      if (!knowledgeBases.includes(newKB)) {
                        setKnowledgeBases([...knowledgeBases, newKB]);
                      }
                      
                      // 切换到新知识库
                      setSelectedKB(newKB);
                      if (typeof window !== 'undefined') {
                        localStorage.setItem(SELECTED_KB_STORAGE_KEY, newKB);
                      }
                      setShowNewKBInput(false);
                      setNewKBName('');
                      setMessage({ type: 'success', text: `已切换到知识库：${newKB}，现在可以上传文档` });
                      
                      // 清空文档列表（因为新知识库还没有文档）
                      setDocuments([]);
                    } else {
                      setMessage({ type: 'error', text: '请输入知识库名称' });
                    }
                  }}
                  className="px-6 py-3 bg-green-600 hover:bg-green-700 text-white rounded-lg transition-colors font-medium"
                >
                  确认创建
                </button>
              </div>
              <p className="mt-2 text-sm text-purple-800 dark:text-purple-300">
                💡 提示：输入名称后点击"确认创建"或按回车键，然后上传文件即可自动创建知识库
              </p>
            </div>
          )}
        </div>

        {/* 上传区域 */}
        <div
          className={`mb-8 rounded-xl border-2 border-dashed p-12 text-center transition-all ${
            dragActive
              ? 'border-purple-400 bg-purple-100/80 dark:bg-purple-500/10'
              : 'border-purple-300 bg-white/80 hover:border-purple-400 hover:bg-purple-50/50 dark:border-purple-500/30 dark:bg-slate-800/50 dark:hover:border-purple-400 dark:hover:bg-slate-800/70'
          }`}
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
        >
          <Upload className="mx-auto mb-4 text-purple-600 dark:text-purple-400" size={48} />
          <h3 className="mb-2 text-xl font-semibold text-gray-900 dark:text-white">拖拽文件到此处上传</h3>
          <p className="mb-4 text-purple-800 dark:text-purple-300">支持 PDF 和 TXT 格式</p>
          <label className="inline-block">
            <input
              type="file"
              accept=".pdf,.txt"
              className="hidden"
              onChange={(e) => e.target.files && handleUpload(e.target.files[0])}
              disabled={uploading}
            />
            <span className="px-6 py-3 bg-purple-600 hover:bg-purple-700 text-white rounded-lg cursor-pointer inline-flex items-center gap-2 transition-colors">
              {uploading ? (
                <>
                  <Loader2 className="animate-spin" size={20} />
                  上传中...
                </>
              ) : (
                <>
                  <Upload size={20} />
                  选择文件
                </>
              )}
            </span>
          </label>

          {/* 上传进度条 */}
          {uploading && (
            <div className="mt-6 max-w-md mx-auto">
              <div className="h-2 overflow-hidden rounded-full bg-gray-200 dark:bg-slate-700">
                <div
                  className="h-full bg-gradient-to-r from-purple-500 to-pink-500 transition-all duration-300"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
              <p className="mt-2 text-sm text-purple-800 dark:text-purple-300">{uploadProgress}%</p>
            </div>
          )}
        </div>

        {/* 文档列表 */}
        <div className="rounded-xl border border-gray-200 bg-white/90 p-6 shadow-sm backdrop-blur-sm dark:border-transparent dark:bg-slate-800/50">
          <h2 className="mb-4 text-2xl font-bold text-gray-900 dark:text-white">
            已上传文档 
            <span className="ml-2 text-lg text-purple-600 dark:text-purple-400">({selectedKB})</span>
          </h2>

          {documents.length === 0 ? (
            <div className="py-12 text-center text-purple-800 dark:text-purple-300">
              <FileText className="mx-auto mb-4 opacity-50" size={48} />
              <p>暂无文档，请上传您的第一份研报</p>
            </div>
          ) : (
            <div className="space-y-3">
              {documents.map((doc) => (
                <div
                  key={doc.id}
                  className="flex items-center justify-between rounded-lg border border-gray-100 bg-gray-50 p-4 transition-colors hover:bg-gray-100 dark:border-transparent dark:bg-slate-700/50 dark:hover:bg-slate-700/70"
                >
                  <div className="flex items-center gap-4">
                    <FileText className="text-purple-600 dark:text-purple-400" size={24} />
                    <div>
                      <h3 className="font-medium text-gray-900 dark:text-white">{doc.filename}</h3>
                      <p className="text-sm text-purple-800 dark:text-purple-300">
                        {formatFileSize(doc.file_size)} · {doc.total_chunks} 个分块 ·{' '}
                        {new Date(doc.upload_time).toLocaleString('zh-CN')}
                      </p>
                    </div>
                  </div>
                  <button
                    onClick={() => handleDelete(doc.id)}
                    className="p-2 text-red-400 hover:bg-red-500/20 rounded-lg transition-colors"
                  >
                    <Trash2 size={20} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

