"""
命令行脚本：RAG 检索离线评测（黄金集 hit/MRR/章节命中等，可选 LLM judge）。
端到端 RAGAS 指标见同目录: python -m eval.run_ragas_eval（需 pip install -r requirements-eval.txt）。

在 backend 目录执行:
  python -m eval.run_retrieval_eval
  python -m eval.run_retrieval_eval --golden eval/golden_retrieval.json --top-k 5
  python -m eval.run_retrieval_eval --llm-judge --llm-judge-max-contexts 2

指标说明:
  - hit_any@k: top-k 中任一块是否出现 must_contain_any 中任一关键词
  - hit_all@k: must_contain_all 中每个词是否都在 top-k 并集中至少出现一次
  - mrr_keywords: 按 must_contain_any 命中「第一个有关键词的 chunk」的 1/rank
  - section_hit: 若配置了 expected_sections_any，是否至少有一块 section 落在其中
  - latency_ms: 单次检索耗时
  - --llm-judge 时模型：RAGAS_JUDGE_MODEL，未设则默认 deepseek-reasoner。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

# 保证以 `python -m eval.run_retrieval_eval` 从 backend 目录运行时能 import app
_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.services.knowledge import knowledge_service


@dataclass
class CaseResult:
    case_id: str
    question: str
    knowledge_base_name: Optional[str]
    top_k: int
    hit_any: bool
    hit_all: bool
    mrr: float
    section_hit: Optional[bool]
    latency_ms: float
    retrieved_sections: List[Optional[str]] = field(default_factory=list)
    preview_first: str = ""
    llm_scores: Optional[List[float]] = None
    error: Optional[str] = None


def _load_golden(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _score_retrieval(
    results: List[Dict[str, Any]],
    must_contain_any: List[str],
    must_contain_all: List[str],
    expected_sections_any: List[str],
) -> tuple[bool, bool, float, Optional[bool]]:
    texts = [(r.get("content") or "") for r in results]
    secs = [r.get("section") for r in results]

    hit_any = False
    if must_contain_any:
        hit_any = any(
            any(kw in t for kw in must_contain_any) for t in texts
        )
    else:
        hit_any = True

    hit_all = True
    if must_contain_all:
        joined = "\n".join(texts)
        hit_all = all(kw in joined for kw in must_contain_all)

    mrr = 0.0
    if must_contain_any:
        for i, t in enumerate(texts):
            if any(kw in t for kw in must_contain_any):
                mrr = 1.0 / (i + 1)
                break
    else:
        mrr = 1.0  # 未配置关键词约束时不参与「找首条命中」排名，记为满分以免拉低宏平均

    section_hit: Optional[bool] = None
    if expected_sections_any:
        section_hit = any((s in expected_sections_any) for s in secs if s)

    return hit_any, hit_all, mrr, section_hit


_SCORE_LINE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*$", re.MULTILINE)


async def _llm_score_contexts(question: str, contexts: List[str]) -> List[float]:
    """对每条 context 让 LLM 打 1-5 分（与答案相关性）。失败时返回空列表。"""
    if not contexts:
        return []
    numbered = "\n\n".join(
        f"[{i+1}]\n{c[:2000]}" for i, c in enumerate(contexts)
    )
    prompt = (
        "你是检索评估员。下面有用户问题和若干检索片段。\n"
        "请仅对每个片段给出 1-5 的整数分数（5=对回答问题非常关键，1=几乎无关）。\n"
        "输出格式：每行一个数字，对应片段 [1]、[2]... 的顺序，不要其它文字。\n\n"
        f"问题：{question}\n\n片段：\n{numbered}"
    )
    url = (settings.DEEPSEEK_BASE_URL or "").rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    judge_model = os.environ.get("RAGAS_JUDGE_MODEL") or "deepseek-reasoner"
    judge_timeout = float(os.environ.get("RAGAS_JUDGE_TIMEOUT", "120") or "120")
    body = {
        "model": judge_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 128,
    }
    try:
        async with httpx.AsyncClient(timeout=judge_timeout) as client:
            r = await client.post(url, headers=headers, json=body)
            r.raise_for_status()
            data = r.json()
            text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        nums = [float(m.group(1)) for m in _SCORE_LINE.finditer(text)]
        while len(nums) < len(contexts):
            nums.append(0.0)
        return nums[: len(contexts)]
    except Exception:
        return []


async def _run_one_case(
    case: Dict[str, Any],
    llm_judge: bool,
    llm_judge_max: int,
) -> CaseResult:
    cid = case.get("id", "?")
    q = case["question"]
    kb = case.get("knowledge_base_name")
    top_k = int(case.get("top_k") or default_top_k)
    any_kw = case.get("must_contain_any") or []
    all_kw = case.get("must_contain_all") or []
    sec_exp = case.get("expected_sections_any") or []

    t0 = time.perf_counter()
    try:
        async with AsyncSessionLocal() as db:
            results = await knowledge_service.search_similar_chunks(
                q, db, top_k=top_k, knowledge_base_name=kb
            )
    except Exception as e:
        ms = (time.perf_counter() - t0) * 1000
        return CaseResult(
            case_id=cid,
            question=q,
            knowledge_base_name=kb,
            top_k=top_k,
            hit_any=False,
            hit_all=False,
            mrr=0.0,
            section_hit=None,
            latency_ms=ms,
            error=str(e),
        )

    ms = (time.perf_counter() - t0) * 1000
    hit_any, hit_all, mrr, section_hit = _score_retrieval(
        results, any_kw, all_kw, sec_exp
    )
    secs = [r.get("section") for r in results]
    prev = (results[0].get("content") or "")[:120] if results else ""

    llm_scores: Optional[List[float]] = None
    if llm_judge and results:
        ctxs = [(r.get("content") or "") for r in results[:llm_judge_max]]
        llm_scores = await _llm_score_contexts(q, ctxs)

    return CaseResult(
        case_id=cid,
        question=q,
        knowledge_base_name=kb,
        top_k=top_k,
        hit_any=hit_any,
        hit_all=hit_all,
        mrr=mrr,
        section_hit=section_hit,
        latency_ms=ms,
        retrieved_sections=secs,
        preview_first=prev.replace("\n", " "),
        llm_scores=llm_scores,
    )


def _print_report(results: List[CaseResult]) -> None:
    print("\n" + "=" * 80)
    print("RAG 检索评估报告")
    print("=" * 80)
    for r in results:
        print(f"\n[{r.case_id}] kb={r.knowledge_base_name!r} top_k={r.top_k} latency={r.latency_ms:.0f}ms")
        if r.error:
            print(f"  ERROR: {r.error}")
            continue
        print(f"  hit_any: {r.hit_any} | hit_all: {r.hit_all} | mrr: {r.mrr:.4f} | section_hit: {r.section_hit}")
        print(f"  sections: {r.retrieved_sections}")
        print(f"  preview: {r.preview_first}...")
        if r.llm_scores:
            avg = sum(r.llm_scores) / max(len(r.llm_scores), 1)
            print(f"  llm_scores (1-5): {r.llm_scores} | avg={avg:.2f}")

    ok = [x for x in results if not x.error]
    if ok:
        print("\n" + "-" * 80)
        print(
            f"宏平均 hit_any: {sum(1 for x in ok if x.hit_any) / len(ok):.3f} "
            f"| 宏平均 MRR: {sum(x.mrr for x in ok) / len(ok):.4f} "
            f"| 平均延迟: {sum(x.latency_ms for x in ok) / len(ok):.0f} ms"
        )
        sec_cases = [x for x in ok if x.section_hit is not None]
        if sec_cases:
            print(
                f"section 约束命中率: {sum(1 for x in sec_cases if x.section_hit) / len(sec_cases):.3f} "
                f"({len(sec_cases)} 条用例含 section 期望)"
            )
        llm_ok = [x for x in ok if x.llm_scores]
        if llm_ok:
            all_s = [s for x in llm_ok for s in (x.llm_scores or [])]
            print(f"LLM 相关性均分 (所有片段): {sum(all_s)/max(len(all_s),1):.2f}")


async def _async_main(args: argparse.Namespace) -> List[CaseResult]:
    golden_path = Path(args.golden)
    if not golden_path.is_file():
        raise SystemExit(f"找不到黄金集: {golden_path}")

    data = _load_golden(golden_path)
    default_top = int(data.get("defaults", {}).get("top_k") or args.top_k)
    cases: List[Dict[str, Any]] = data.get("cases") or []

    out: List[CaseResult] = []
    for raw in cases:
        top_k = int(raw.get("top_k") or default_top)
        if args.top_k:
            top_k = int(args.top_k)
        case = {**raw, "top_k": top_k}
        r = await _run_one_case(
            case,
            llm_judge=args.llm_judge,
            llm_judge_max=args.llm_judge_max_contexts,
        )
        out.append(r)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 检索质量评估")
    parser.add_argument(
        "--golden",
        default="eval/golden_retrieval.json",
        help="黄金用例 JSON 路径（相对 backend 目录）",
    )
    parser.add_argument("--top-k", type=int, default=0, help="覆盖所有用例的 top_k，0 表示用 JSON 内配置")
    parser.add_argument("--llm-judge", action="store_true", help="对前几条 context 调用 LLM 打 1-5 相关性分")
    parser.add_argument(
        "--llm-judge-max-contexts",
        type=int,
        default=3,
        help="每个用例参与 LLM 评分的片段数上限",
    )
    parser.add_argument("--json-out", type=str, default="", help="将详细结果写入 JSON 文件")
    args = parser.parse_args()

    results = asyncio.run(_async_main(args))
    _print_report(results)

    if args.json_out:
        payload = [
            {
                "case_id": r.case_id,
                "question": r.question,
                "knowledge_base_name": r.knowledge_base_name,
                "top_k": r.top_k,
                "hit_any": r.hit_any,
                "hit_all": r.hit_all,
                "mrr": r.mrr,
                "section_hit": r.section_hit,
                "latency_ms": r.latency_ms,
                "retrieved_sections": r.retrieved_sections,
                "preview_first": r.preview_first,
                "llm_scores": r.llm_scores,
                "error": r.error,
            }
            for r in results
        ]
        Path(args.json_out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n已写入: {args.json_out}")


if __name__ == "__main__":
    main()
