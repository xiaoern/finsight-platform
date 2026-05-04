"""
命令行脚本：使用 RAGAS 对检索+生成流水线做端到端指标（忠实度、上下文相关性等）。

依赖：请使用「单独虚拟环境」，勿与主应用共用 venv。
  不要在此环境 pip install -r requirements.txt（会与 RAGAS 的 checkpoint 版本冲突）。

  pip install -r requirements-eval-env.txt

在 backend 目录执行:
  python -m eval.run_ragas_eval
  python -m eval.run_ragas_eval --golden eval/golden_retrieval.json --top-k 8
  python -m eval.run_ragas_eval --metrics context_relevance,faithfulness
  python -m eval.run_ragas_eval --skip-answer-relevancy

黄金集 eval/golden_retrieval.json（宁德时代 2025 年报检索基准，6 题）:
  - 维度一：致股东的信「全域增量」；三大战略+四大创新体系
  - 维度二：营收/归母净利与同比；动力电池 vs 储能毛利率对比
  - 维度三：前沿电池产品与痛点
  - 维度四：竞争与新技术风险的应对措施
  每题含 reference（与 golden 中标准答案 Ground Truth 对齐，含页码依据），默认指标含 context_precision_ref。
  另可选 answer_expected_keywords：跑完 RAGAS 后对「评估用生成答案」做关键词覆盖检查。

说明:
  - 黄金集每题带 knowledge_base_name（默认「宁德时代」）；网页对话须选中同名库，或依赖后端在 default 时全库检索，否则会出现「评估好、聊天差」。
  - LLM / Embedding 走 .env 的 DEEPSEEK_API_KEY、DEEPSEEK_BASE_URL（与项目一致）。
  - 模型：RAGAS_EMBED_MODEL（默认 text-embedding-3-small）。
  - 答案生成（各题根据检索片段写 response）：RAGAS_ANSWER_MODEL，未设则用 RAGAS_LLM_MODEL，再未设则 deepseek-chat（与线上一致）。
  - RAGAS 裁判（faithfulness、context_precision_ref 等）：RAGAS_JUDGE_MODEL，未设则默认 deepseek-reasoner（与答案模型分离；若要与答案同模请显式设 RAGAS_JUDGE_MODEL）。
  - RAGAS_LLM_MODEL 仅作用于「评估用答案生成」，不再自动绑定裁判。
  - RAGAS_JUDGE_TIMEOUT（秒，默认 300）：单次裁判 HTTP 超时；亦用于估算整道「指标任务」上限（见下）。
  - RAGAS_METRIC_JOB_TIMEOUT（秒，可选）：直接覆盖 RAGAS RunConfig.timeout。不设时，若启用 context_precision_ref，会按
    「样本中检索条数上限 × judge_timeout」自动放大——因该指标对每个片段顺序调用一次裁判，总时长常远大于单次超时。
  - RAGAS_EVAL_MAX_WORKERS（默认 6）：RAGAS 并行任务数；deepseek-reasoner 较慢时可降到 2–4 减轻超时与限流。
  - RAGAS_LLM_MAX_TOKENS（默认 8192）：裁判长输出防截断。
  - RAGAS 旧版指标需要 LangChain 接口：ChatOpenAI + OpenAIEmbeddings。
  - must_contain_*：由 run_retrieval_eval 用于「检索片段」命中；**不等价**于答案正确。
  - answer_expected_keywords（可选）：本脚本在 RAGAS 跑完后，检查「评估用 LLM 生成的答案」是否含这些词，
    用于暴露「RAGAS 分数尚可但事实答错」——faithfulness 只要求答案不超出上下文，
    若上下文本身含误导性泛段，分数仍可能偏高。
  - 答案生成采用「先 <thinking> 搜寻引述，再 <answer> 结论」；写入样本的 response 仅保留 <answer> 内正文，供 RAGAS 与关键词检查。

RAGAS 指标在说什么（易误解点）:
  - faithfulness：生成内容是否**主要由检索片段支持**，不衡量「片段是否答对了题」。
  - context_relevance：片段与问题的相关性（NV）。
  - context_precision_ref：结合 reference 看检索是否「对答题有用」，仍依赖 reference 写法与 LLM 裁判稳定性。
  若要严格「与标准答案一致」，需额外：本题答案关键词、或 LLM 裁判对标准答案打分、或人工判卷。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))


def _require_ragas():
    try:
        from ragas import aevaluate
        from ragas.dataset_schema import EvaluationDataset
        from ragas.run_config import RunConfig
    except ImportError as e:
        raise SystemExit(
            "未安装 RAGAS 依赖。请在 backend 目录执行:\n"
            "  pip install -r requirements-eval-env.txt\n"
            f"原始错误: {e}"
        ) from e
    return (aevaluate, EvaluationDataset, RunConfig)


from app.core.config import settings
from app.core.database import AsyncSessionLocal


def _load_golden(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


async def _retrieve_contexts(
    question: str, kb: Optional[str], top_k: int, max_chars_per_chunk: int
) -> List[str]:
    from app.services.knowledge import kb_context_year_preamble, knowledge_service

    async with AsyncSessionLocal() as db:
        rows = await knowledge_service.search_similar_chunks(
            question, db, top_k=top_k, knowledge_base_name=kb
        )
    out: List[str] = []
    pre = kb_context_year_preamble(rows)
    if pre.strip():
        out.append(pre.strip())
    for r in rows:
        c = (r.get("content") or "").strip()
        if not c:
            continue
        sec = r.get("section") or ""
        fn = r.get("filename") or ""
        fy = r.get("fiscal_year")
        meta_bits = []
        if fn:
            meta_bits.append(fn)
        if sec:
            meta_bits.append(sec)
        if fy is not None:
            meta_bits.append(f"报告期:{fy}")
        head = "[" + "][".join(meta_bits) + "]" if meta_bits else ""
        block = f"{head}\n{c}" if head else c
        if len(block) > max_chars_per_chunk:
            block = block[:max_chars_per_chunk] + "…"
        out.append(block)
    return out


async def _generate_answer(
    client: Any, model: str, question: str, contexts: List[str]
) -> str:
    from openai import AsyncOpenAI

    from app.core.cot_answer import extract_answer_from_cot

    assert isinstance(client, AsyncOpenAI)
    body = "\n\n---\n\n".join(contexts)[:14000]
    r = await client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是金融财报助手。请仅根据给定片段作答；若片段不足以回答，请明确说明，不要编造数字。\n"
                    "注意：① 若问题或片段涉及多个报告期，只回答问题所问年度；未写明年份时以片段标题/表中「××年」列为准，"
                    "且勿把「营业收入同比增减」等行与「分产品毛利率」混用。② 毛利率、净利率、营收增速为不同指标，"
                    "须取自对应表格行，不可张冠李戴。\n"
                    "③ 若问「动力电池系统」「储能电池系统」等分项毛利率对比：必须先在同一张「分产品/营业收入及营业成本」"
                    "类表中定位两行，逐字抄出两行各自的毛利率百分比，再写「谁更高」；禁止用主要会计数据里的营收同比"
                    "百分比充当分项毛利率。\n"
                    "④ 若参考片段最前有【检索元数据】列出报告期，答案中的年份必须属于该集合；多列表格须取与报告期一致的"
                    "「本期」列毛利率，禁止写集合外的年份、禁止凭记忆填数。\n\n"
                    "【输出格式】须分两步输出：先用 <thinking>...</thinking> 完成「搜寻 + 引述」（通读所有片段，"
                    "写出与问题相关的原文数据或「未找到」）；再用 <answer>...</answer> 给出最终中文回答（简洁，"
                    "勿在 <answer> 内重复长推理）。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"参考片段：\n{body}\n\n用户问题：{question}\n\n"
                    "请严格按：1）搜寻——逐一检视上述所有片段（不限顺序）；"
                    "2）引述——在 <thinking> 中列出你依据的原文要点或具体数值，找不到则明确写「未找到」；"
                    "3）结论——在 <answer> 中仅基于引述作答。"
                ),
            },
        ],
        temperature=0,
        max_tokens=2048,
    )
    msg = r.choices[0].message
    raw = (msg.content or "").strip()
    return extract_answer_from_cot(raw)


async def _build_samples(
    cases: List[Dict[str, Any]],
    default_top_k: int,
    override_top_k: int,
    max_chars_per_chunk: int,
    oa_client: Any,
    llm_model: str,
) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for raw in cases:
        q = raw["question"]
        kb = raw.get("knowledge_base_name")
        top_k = int(override_top_k or raw.get("top_k") or default_top_k)
        ctxs = await _retrieve_contexts(q, kb, top_k, max_chars_per_chunk)
        if not ctxs:
            print(f"[WARN] 用例 {raw.get('id')} 检索为空，跳过 RAGAS（避免空 context 报错）")
            continue
        ans = await _generate_answer(oa_client, llm_model, q, ctxs)
        row: Dict[str, Any] = {
            "user_input": q,
            "retrieved_contexts": ctxs,
            "response": ans,
        }
        ref = raw.get("reference")
        if ref:
            row["reference"] = ref
        row["_case_id"] = raw.get("id")
        row["_answer_expected_keywords"] = list(raw.get("answer_expected_keywords") or [])
        samples.append(row)
    return samples


def _ragas_dataset_rows(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """RAGAS 只认标准字段，去掉内部元数据。"""
    out: List[Dict[str, Any]] = []
    for s in samples:
        r: Dict[str, Any] = {
            "user_input": s["user_input"],
            "retrieved_contexts": s["retrieved_contexts"],
            "response": s["response"],
        }
        if s.get("reference"):
            r["reference"] = s["reference"]
        out.append(r)
    return out


def _print_answer_keyword_report(samples: List[Dict[str, Any]]) -> None:
    """用黄金集里的「期望出现在答案中的词」做粗粒度事实检查（非 RAGAS 内置）。"""
    print("\n" + "=" * 60)
    print("答案要点关键词（answer_expected_keywords，与 RAGAS 分数独立）")
    print("=" * 60)
    for s in samples:
        cid = s.get("_case_id") or "?"
        kws = s.get("_answer_expected_keywords") or []
        ans = (s.get("response") or "").strip()
        if not kws:
            print(f"\n[{cid}] 未配置 answer_expected_keywords，跳过。")
            continue
        missing = [k for k in kws if k and k not in ans]
        hit = len(kws) - len(missing)
        status = "✓" if not missing else "✗"
        print(f"\n[{cid}] {status} 命中 {hit}/{len(kws)}")
        if missing:
            print(f"    未在生成答案中出现: {missing}")
    print()


def _make_metrics(names: List[str]) -> List[Any]:
    # aevaluate 只接受 ragas.metrics.base.Metric（旧栈）实例；
    # ragas.metrics.collections 里是 BaseMetric，传入会触发 TypeError。
    from ragas.metrics._answer_relevance import answer_relevancy
    from ragas.metrics._context_precision import LLMContextPrecisionWithReference
    from ragas.metrics._faithfulness import faithfulness
    from ragas.metrics._nv_metrics import ContextRelevance

    metrics: List[Any] = []
    for n in names:
        n = n.strip().lower().replace("-", "_")
        if n == "context_relevance":
            metrics.append(ContextRelevance())
        elif n == "faithfulness":
            metrics.append(faithfulness)
        elif n == "answer_relevancy":
            metrics.append(answer_relevancy)
        elif n in ("context_precision_ref", "context_precision_with_reference"):
            metrics.append(LLMContextPrecisionWithReference())
        else:
            raise SystemExit(f"未知指标: {n}")
    return metrics


async def _async_main(args: argparse.Namespace) -> None:
    (aevaluate, EvaluationDataset, RunConfig) = _require_ragas()

    from openai import AsyncOpenAI
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    golden_path = Path(args.golden)
    if not golden_path.is_file():
        raise SystemExit(f"找不到黄金集: {golden_path}")

    data = _load_golden(golden_path)
    defaults = data.get("defaults") or {}
    default_top = int(defaults.get("top_k") or 5)
    cases = list(data.get("cases") or [])
    dkb = defaults.get("knowledge_base_name")
    if dkb is not None:
        for c in cases:
            if c.get("knowledge_base_name") is None:
                c["knowledge_base_name"] = dkb

    base_url = (settings.DEEPSEEK_BASE_URL or "").strip().rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"

    answer_model = (
        os.environ.get("RAGAS_ANSWER_MODEL")
        or os.environ.get("RAGAS_LLM_MODEL")
        or "deepseek-chat"
    )
    judge_model = os.environ.get("RAGAS_JUDGE_MODEL") or "deepseek-reasoner"
    embed_model = os.environ.get("RAGAS_EMBED_MODEL", "text-embedding-3-small")
    max_tokens = int(os.environ.get("RAGAS_LLM_MAX_TOKENS", "8192"))
    judge_timeout = float(os.environ.get("RAGAS_JUDGE_TIMEOUT", "300") or "300")
    eval_max_workers = int(os.environ.get("RAGAS_EVAL_MAX_WORKERS", "6") or "6")
    eval_max_workers = max(1, min(eval_max_workers, 32))
    ragas_timeout_base = max(60, int(judge_timeout))

    oa_client = AsyncOpenAI(
        api_key=settings.DEEPSEEK_API_KEY,
        base_url=base_url,
    )

    # 旧版 RAGAS 指标：ContextRelevance 要 agenerate_text；AnswerRelevancy 要 embed_query。
    # llm_factory→InstructorLLM、带 client 的 embedding_factory→新版嵌入类，均不兼容，故用 LangChain 直连。
    print(
        f"[RAGAS] 答案生成模型={answer_model} | 裁判模型={judge_model} | "
        f"embed={embed_model} | judge_timeout={judge_timeout}s | "
        f"max_workers={eval_max_workers}（RunConfig.timeout 在检索完成后按片段数计算）"
    )
    llm = ChatOpenAI(
        model=judge_model,
        api_key=settings.DEEPSEEK_API_KEY,
        base_url=base_url,
        temperature=0.01,
        max_tokens=max_tokens,
        timeout=judge_timeout,
    )
    embeddings = OpenAIEmbeddings(
        model=embed_model,
        api_key=settings.DEEPSEEK_API_KEY,
        base_url=base_url,
    )

    samples = await _build_samples(
        cases,
        default_top,
        int(args.top_k or 0),
        args.max_chunk_chars,
        oa_client,
        answer_model,
    )
    if not samples:
        raise SystemExit("没有可用样本（检索均为空）。")

    # 带 reference 的指标需要每行都有 reference；否则剔除该指标
    metric_names = [m.strip() for m in args.metrics.split(",") if m.strip()]
    if args.skip_answer_relevancy:
        metric_names = [m for m in metric_names if m != "answer_relevancy"]
    if not metric_names:
        metric_names = [
            "context_relevance",
            "context_precision_ref",
            "faithfulness",
        ]

    if any(
        m.replace("-", "_")
        in ("context_precision_ref", "context_precision_with_reference")
        for m in metric_names
    ):
        if not all(s.get("reference") for s in samples):
            print(
                "[WARN] 已启用 context_precision_ref 但并非所有用例含 reference 字段，将移除此指标。"
            )
            metric_names = [
                m
                for m in metric_names
                if m.replace("-", "_")
                not in ("context_precision_ref", "context_precision_with_reference")
            ]

    metrics = _make_metrics(metric_names)

    max_n_ctx = max((len(s.get("retrieved_contexts") or []) for s in samples), default=0)
    max_n_ctx = max(1, max_n_ctx)
    uses_ctx_precision = any(
        m.strip().lower().replace("-", "_")
        in ("context_precision_ref", "context_precision_with_reference")
        for m in metric_names
    )
    explicit_job = os.environ.get("RAGAS_METRIC_JOB_TIMEOUT")
    if explicit_job:
        ragas_timeout = max(60, int(float(explicit_job)))
    elif uses_ctx_precision:
        # ragas LLMContextPrecisionWithReference：逐条 context 顺序调用裁判，整指标需在一次 wait_for 内完成
        ragas_timeout = max(
            ragas_timeout_base, int(max_n_ctx * judge_timeout + judge_timeout)
        )
    else:
        ragas_timeout = ragas_timeout_base

    print(
        f"[RAGAS] RunConfig.timeout={ragas_timeout}s | 检索条数上限={max_n_ctx} | "
        f"context_precision_ref={'是' if uses_ctx_precision else '否'}"
    )

    eval_ds = EvaluationDataset.from_list(_ragas_dataset_rows(samples))
    print(f"\n[RAGAS] 样本数={len(samples)} 指标={[type(m).__name__ for m in metrics]}")

    result = await aevaluate(
        eval_ds,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(timeout=ragas_timeout, max_workers=eval_max_workers),
        raise_exceptions=False,
        show_progress=True,
    )

    print("\n" + "=" * 60)
    print("RAGAS 汇总（宏平均，见 repr）:", repr(result))
    print("=" * 60)
    for i, row in enumerate(result.scores):
        print(f"\n--- 样本 {i+1} ---")
        for k, v in row.items():
            print(f"  {k}: {v}")

    _print_answer_keyword_report(samples)

    if args.json_out:
        out = {
            "aggregate_repr": repr(result),
            "per_sample": result.scores,
            "samples_preview": [
                {
                    "user_input": s["user_input"][:200],
                    "response_preview": (s.get("response") or "")[:300],
                    "n_contexts": len(s.get("retrieved_contexts") or []),
                }
                for s in samples
            ],
        }
        Path(args.json_out).write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n已写入: {args.json_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGAS RAG 评估")
    parser.add_argument("--golden", default="eval/golden_retrieval.json")
    parser.add_argument("--top-k", type=int, default=0, help="0 表示使用 JSON 内 top_k")
    parser.add_argument(
        "--metrics",
        default="context_relevance,context_precision_ref,faithfulness",
        help="逗号分隔；检索向推荐含 context_precision_ref（需每题 reference）",
    )
    parser.add_argument(
        "--skip-answer-relevancy",
        action="store_true",
        help="不做答案相关性（省 embedding 调用）",
    )
    parser.add_argument("--max-chunk-chars", type=int, default=6000)
    parser.add_argument("--json-out", default="", help="导出结果 JSON")
    args = parser.parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
