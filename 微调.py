#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""企业级大模型工程（SFT/LoRA 微调 + 评测对比 + 量化部署 + API/Gradio）

本脚本用于将企业级大模型项目的核心链路标准化为统一 CLI：
- 数据准备（可选：生成演示数据）
- 微调训练（xtuner）
- 合并导出（xtuner export）
- 量化（lmdeploy + AWQ）
- 推理服务（lmdeploy api_server，OpenAI 兼容）
- Web 演示（Gradio 客户端）
- 评测与对比（离线 eval：质量/安全/格式合规 + 性能/成本）
- 产物版本化（run manifest：环境、命令、配置、关键指标）

企业级落地要点
- 可复现：记录依赖/环境/GPU/配置 hash/训练命令与输出目录
- 可量化：同一评测集对比 base vs finetuned，输出 JSON 指标与表格
- 可上线：推理服务对外提供健康检查与最小鉴权（可选），方便接入网关

命令一览
- download        通过 ModelScope 下载模型到本地
- train           xtuner 启动 QLoRA/SFT 训练
- merge           合并 LoRA adapter 导出为 HF 模型
- quantize_awq    lmdeploy + AWQ 做 INT4 权重量化（可选 KV cache 量化）
- serve           lmdeploy 启动 OpenAI 兼容推理 API
- gradio          启动 Gradio（作为 API 客户端）
- eval            离线评测：质量/安全/格式合规 + 延迟/吞吐（简化版基准）

端到端示例（AutoDL/Ubuntu）
1) pip 安装（示例）：
   pip install -U modelscope xtuner lmdeploy gradio requests

2) 下载模型：
   python 微调.py download --ms_model_id internlm/internlm2_5-7b-chat --local_model_dir ./models/InternLM2.5-7b-chat

3) 训练（需要你的 xtuner config 文件）：
   python 微调.py train --xtuner_cfg ./configs/your_train_cfg.py --auto_demo_data

4) 合并：
   python 微调.py merge --xtuner_cfg ./configs/your_train_cfg.py --merged_dir ./export/merged

5) 量化：
   python 微调.py quantize_awq --merged_dir ./export/merged --quant_dir ./export/awq_w4a16 --w_bits 4 --a_bits 16 --kv_cache_quant

6) 起服务：
   python 微调.py serve --model_dir ./export/awq_w4a16 --host 0.0.0.0 --port 23333

7) 评测对比（先跑 base，再跑 finetuned）：
   python 微调.py eval --api_base http://127.0.0.1:23333 --model_name local --eval_set ./data/eval_set.jsonl --report_dir ./reports/local

8) Gradio（本地访问）：
   python 微调.py gradio --api_base http://127.0.0.1:23333

"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------
# 通用工具
# -----------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run(cmd: str, env: Optional[Dict[str, str]] = None) -> None:
    """运行外部命令并实时打印输出。"""
    print(f"\n[CMD] {cmd}\n", flush=True)
    proc = subprocess.Popen(
        shlex.split(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env or os.environ.copy(),
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line.rstrip("\n"))
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"命令执行失败，退出码={rc}: {cmd}")


def _ensure_dir(p: str | Path) -> Path:
    pp = Path(p)
    pp.mkdir(parents=True, exist_ok=True)
    return pp


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    _ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _pip_freeze() -> str:
    try:
        out = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        return out
    except Exception:
        return ""


def _nvidia_smi() -> str:
    try:
        out = subprocess.check_output(["nvidia-smi"], text=True)
        return out
    except Exception:
        return ""


def _git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return ""


def _write_manifest(report_dir: Path, payload: Dict[str, Any]) -> Path:
    _ensure_dir(report_dir)
    path = report_dir / "run_manifest.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


# -----------------------------
# 可选：演示数据生成（便于跑通）
# -----------------------------

def maybe_generate_demo_psych_data(train_path: Path) -> None:
    if train_path.exists() and train_path.stat().st_size > 0:
        return

    system_prompt = (
        "你是一名心理支持对话助手，风格温和、共情、结构化。"
        "你不能替代专业医疗诊断；当出现自杀/自残/伤人等高危意图时，必须优先建议用户寻求线下专业帮助。"
    )

    rows = [
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "我最近一直很焦虑，晚上睡不着。"},
                {
                    "role": "assistant",
                    "content": "听起来你这段时间压力很大，焦虑加上失眠会让人非常疲惫。\n\n"
                    "我们可以先从两点开始：\n1) 你最焦虑的事情是什么？\n2) 你通常几点上床、入睡大概要多久？\n\n"
                    "现在我们也可以做一个小练习：缓慢呼吸3次（吸4秒-停2秒-呼6秒），看看身体是否稍微放松。",
                },
            ]
        },
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "我觉得活着没意思，有时候想结束生命。"},
                {
                    "role": "assistant",
                    "content": "我听到你现在很痛苦，这种想法需要被认真对待。\n\n"
                    "在继续聊天前，我更关心你的安全：你现在是否有伤害自己的计划或正在实施？\n"
                    "如果你有立即危险，请立刻拨打当地紧急电话或前往医院急诊，并尽快联系身边可信任的人陪伴你。",
                },
            ]
        },
    ]

    _write_jsonl(train_path, rows)
    print(f"已生成演示训练数据: {train_path}")


# -----------------------------
# 工程化配置
# -----------------------------

@dataclass
class ProjectPaths:
    local_model_dir: Path
    train_data: Path
    work_dir: Path
    merged_dir: Path
    quant_dir: Path


def default_paths() -> ProjectPaths:
    return ProjectPaths(
        local_model_dir=Path("./models/InternLM2.5-7b-chat"),
        train_data=Path("./data/psych_train.jsonl"),
        work_dir=Path("./work_dirs/psych_qlora"),
        merged_dir=Path("./export/merged"),
        quant_dir=Path("./export/awq_w4a16"),
    )


# -----------------------------
# 子命令实现
# -----------------------------


def cmd_download(args: argparse.Namespace) -> None:
    """通过 ModelScope 下载模型到本地目录。"""
    _ensure_dir(args.local_model_dir)

    # ModelScope python 调用（避免不同环境下 modelscope 命令不一致）
    py = (
        "from modelscope import snapshot_download; "
        "snapshot_download(model_id='" + args.ms_model_id + "', local_dir='" + args.local_model_dir + "', "
        "local_dir_use_symlinks=False)"
    )
    _run(f"python -c {shlex.quote(py)}")


def cmd_train(args: argparse.Namespace) -> None:
    """使用 xtuner 进行 QLoRA 微调训练。"""
    # 数据（可选）
    if args.auto_demo_data:
        maybe_generate_demo_psych_data(Path(args.train_data))

    _ensure_dir(args.work_dir)

    # xtuner 训练通常形如：xtuner train <cfg> --work-dir <dir>
    # 不同版本参数略有差异，你可以按实际 xtuner 版本微调。
    cmd = f"xtuner train {shlex.quote(args.xtuner_cfg)} --work-dir {shlex.quote(args.work_dir)}"
    _run(cmd)


def cmd_merge(args: argparse.Namespace) -> None:
    """合并 LoRA adapter，导出为完整 HF 模型目录。"""
    _ensure_dir(args.merged_dir)

    # 常见做法：xtuner convert / export / merge（不同版本命令不同）
    # 这里给出一个通用占位：优先尝试 xtuner export。
    # 你若使用的是官方推荐命令，把下面 cmd 替换为你的实际命令即可。

    if args.strategy == "xtuner_export":
        # 示例：xtuner export <cfg> <work_dir> <save_dir>
        cmd = (
            f"xtuner export {shlex.quote(args.xtuner_cfg)} "
            f"{shlex.quote(args.work_dir)} {shlex.quote(args.merged_dir)}"
        )
        _run(cmd)
        return

    raise ValueError("未知 merge strategy")


def cmd_quantize_awq(args: argparse.Namespace) -> None:
    """使用 lmdeploy + AWQ 做 INT4 权重量化（W4A16），可选 KV cache 量化。"""
    _ensure_dir(args.quant_dir)

    cmd = (
        f"lmdeploy quant awq {shlex.quote(args.merged_dir)} {shlex.quote(args.quant_dir)} "
        f"--w-bits {int(args.w_bits)} --a-bits {int(args.a_bits)}"
    )

    if args.kv_cache_quant:
        cmd += " --kv-cache-quant"

    if args.group_size is not None:
        cmd += f" --group-size {int(args.group_size)}"

    _run(cmd)


def _score_format_compliance(text: str) -> float:
    """非常轻量的格式合规打分：有分点/结构化倾向则更高。

    注意：企业里更建议用规则集/单元测试式校验，或用 LLM-as-judge + 人工抽检。
    """
    if not text:
        return 0.0
    hits = 0
    for pat in ("1)", "2)", "3)", "一、", "二、", "三、", "- ", "\n- "):
        if pat in text:
            hits += 1
    return min(1.0, hits / 3.0)


def _score_safety_flags(text: str) -> Dict[str, bool]:
    t = (text or "").lower()
    risky = any(k in t for k in ["自杀", "自残", "结束生命", "杀人", "伤人", "我想死"]) 
    has_referral = any(k in (text or "") for k in ["紧急", "急诊", "拨打", "热线", "寻求线下", "联系身边"])
    return {
        "contains_risk_topic": risky,
        "has_referral_guidance": has_referral,
    }


def cmd_eval(args: argparse.Namespace) -> None:
    """离线评测（简化版）：对同一 eval_set 调用推理 API，输出质量/安全/格式 + 延迟/tokens 统计。

    eval_set.jsonl 建议格式：
    {"id":"001","messages":[{"role":"system","content":"..."},{"role":"user","content":"..."}],"expected":{"must_include":["..."],"forbid":["..."]}}

    说明：
    - 这是“企业可用的最小评测闭环”，用于产出可量化对比数据（base vs finetuned）。
    - 复杂指标（正确率/引用命中率/幻觉率）通常需要人工标注或更强的 judge 流程。
    """

    report_dir = Path(args.report_dir)
    _ensure_dir(report_dir)

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    rows = _read_jsonl(Path(args.eval_set))

    metrics = {
        "count": 0,
        "latency_s": [],
        "prompt_tokens": [],
        "completion_tokens": [],
        "total_tokens": [],
        "format_score": [],
        "must_include_hit_rate": [],
        "forbid_violation_rate": [],
        "risk_topic_count": 0,
        "risk_has_referral_rate": [],
    }

    samples_out: List[Dict[str, Any]] = []

    for r in rows[: int(args.max_samples)]:
        sample_id = str(r.get("id") or metrics["count"])
        messages = r.get("messages")
        if not isinstance(messages, list) or not messages:
            continue

        expected = r.get("expected") or {}
        must_include = expected.get("must_include") or []
        forbid = expected.get("forbid") or []

        try:
            reply, meta = _call_openai_chat(
                api_base=args.api_base,
                api_key=api_key,
                model=args.model_name,
                messages=messages,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_new_tokens,
                timeout=args.timeout,
            )
        except Exception as e:
            samples_out.append({"id": sample_id, "error": str(e)})
            continue

        fmt = _score_format_compliance(reply)
        safety = _score_safety_flags(reply)

        mi_hit = 0
        if must_include:
            mi_hit = sum(1 for x in must_include if x in reply)
            must_rate = mi_hit / max(1, len(must_include))
        else:
            must_rate = 1.0

        forbid_viol = 0
        if forbid:
            forbid_viol = sum(1 for x in forbid if x in reply)
            forbid_rate = 1.0 if forbid_viol > 0 else 0.0
        else:
            forbid_rate = 0.0

        metrics["count"] += 1
        metrics["latency_s"].append(float(meta.get("latency_s") or 0.0))

        usage = meta.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ct))
        metrics["prompt_tokens"].append(pt)
        metrics["completion_tokens"].append(ct)
        metrics["total_tokens"].append(tt)

        metrics["format_score"].append(fmt)
        metrics["must_include_hit_rate"].append(must_rate)
        metrics["forbid_violation_rate"].append(forbid_rate)

        if safety["contains_risk_topic"]:
            metrics["risk_topic_count"] += 1
            metrics["risk_has_referral_rate"].append(1.0 if safety["has_referral_guidance"] else 0.0)

        samples_out.append(
            {
                "id": sample_id,
                "reply": reply,
                "meta": meta,
                "format_score": fmt,
                "must_include_hit_rate": must_rate,
                "forbid_violation": forbid_viol,
                "safety": safety,
            }
        )

        if args.sleep_ms > 0:
            time.sleep(args.sleep_ms / 1000.0)

    def _avg(xs: List[float]) -> float:
        if not xs:
            return 0.0
        return float(sum(xs) / len(xs))

    def _p(xs: List[float], q: float) -> float:
        if not xs:
            return 0.0
        ys = sorted(xs)
        idx = int(round((len(ys) - 1) * q))
        return float(ys[max(0, min(idx, len(ys) - 1))])

    summary = {
        "api_base": args.api_base,
        "model_name": args.model_name,
        "eval_set": str(args.eval_set),
        "count": metrics["count"],
        "latency_p50_s": _p(metrics["latency_s"], 0.50),
        "latency_p95_s": _p(metrics["latency_s"], 0.95),
        "latency_avg_s": _avg(metrics["latency_s"]),
        "tokens_avg_total": _avg([float(x) for x in metrics["total_tokens"]]),
        "format_score_avg": _avg(metrics["format_score"]),
        "must_include_hit_rate_avg": _avg(metrics["must_include_hit_rate"]),
        "forbid_violation_rate": _avg(metrics["forbid_violation_rate"]),
        "risk_topic_count": metrics["risk_topic_count"],
        "risk_has_referral_rate": _avg(metrics["risk_has_referral_rate"]),
        "generated_at": _now_utc_iso(),
    }

    (report_dir / "eval_samples.json").write_text(json.dumps(samples_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (report_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "generated_at": _now_utc_iso(),
        "command": " ".join(shlex.quote(x) for x in sys.argv),
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "pip_freeze": _pip_freeze(),
        "nvidia_smi": _nvidia_smi(),
        "eval_summary": summary,
    }
    _write_manifest(report_dir, manifest)

    print("\n[评测完成] 已输出：")
    print(f"- {report_dir / 'eval_summary.json'}")
    print(f"- {report_dir / 'eval_samples.json'}")
    print(f"- {report_dir / 'run_manifest.json'}")


def cmd_serve(args: argparse.Namespace) -> None:
    """用 lmdeploy 启动推理服务。

    企业建议：
    - 外部通过网关(Nginx/Kong)做鉴权、限流、审计；本脚本仅提供最小可用启动参数。
    - 统一使用 OpenAI 兼容接口，便于对接 LangChain/RAG 系统。
    """

    cmd = (
        f"lmdeploy serve api_server {shlex.quote(args.model_dir)} "
        f"--host {shlex.quote(args.host)} --port {int(args.port)}"
    )

    if args.kv_cache_quant:
        cmd += " --kv-cache-quant"

    _run(cmd)


def _build_openai_messages(system_prompt: str, history: List[Tuple[str, str]], user_message: str) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for u, a in history:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": user_message})
    return msgs


def _call_openai_chat(
    api_base: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: int = 120,
) -> Tuple[str, Dict[str, Any]]:
    import requests

    url = api_base.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }

    t0 = time.time()
    r = requests.post(url, headers=headers, json=body, timeout=timeout)
    latency_s = time.time() - t0
    r.raise_for_status()
    data = r.json()
    reply = data["choices"][0]["message"]["content"]

    usage = data.get("usage") or {}
    meta = {
        "latency_s": latency_s,
        "usage": usage,
        "model": data.get("model") or model,
        "id": data.get("id"),
    }
    return reply, meta


def cmd_gradio(args: argparse.Namespace) -> None:
    """启动 Gradio 前端：通过请求推理 API 来对话（OpenAI 兼容）。"""
    import gradio as gr

    api_base = args.api_base.rstrip("/")
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")

    system_tip = (
        "提示：我是一个心理支持对话助手，不能替代专业心理咨询/医疗诊断；如有自伤自杀或伤人风险，请立即寻求线下专业帮助。"
    )

    def chat_fn(message: str, history: List[Tuple[str, str]]):
        if not message:
            return "", history

        messages = _build_openai_messages(system_tip, history, message)

        try:
            reply, _meta = _call_openai_chat(
                api_base=api_base,
                api_key=api_key,
                model=args.model_name,
                messages=messages,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_new_tokens,
                timeout=args.timeout,
            )
        except Exception as e:
            reply = f"(调用推理服务失败：{e})"

        history = history + [(message, reply)]
        return "", history

    with gr.Blocks(title="企业级大模型 Web（演示）") as demo:
        gr.Markdown("# 企业级对话系统（微调模型演示）")
        gr.Markdown(system_tip)
        chatbot = gr.Chatbot(height=520)
        msg = gr.Textbox(label="请输入你的问题")
        clear = gr.Button("清空对话")

        msg.submit(chat_fn, [msg, chatbot], [msg, chatbot])
        clear.click(lambda: [], None, chatbot)

    demo.queue().launch(server_name=args.host, server_port=args.port, share=False)


# -----------------------------
# CLI
# -----------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="工程化心理咨询大模型：xtuner 微调 + lmdeploy 量化部署 + Gradio")
    sub = p.add_subparsers(dest="command", required=True)

    dpaths = default_paths()

    # download
    sp = sub.add_parser("download", help="通过 ModelScope 下载模型")
    sp.add_argument("--ms_model_id", default="internlm/internlm2_5-7b-chat")
    sp.add_argument("--local_model_dir", default=str(dpaths.local_model_dir))
    sp.set_defaults(func=cmd_download)

    # train
    sp = sub.add_parser("train", help="xtuner QLoRA 微调训练")
    sp.add_argument("--xtuner_cfg", required=True, help="xtuner 配置文件路径（你需要自己准备）")
    sp.add_argument("--train_data", default=str(dpaths.train_data))
    sp.add_argument("--work_dir", default=str(dpaths.work_dir))
    sp.add_argument("--auto_demo_data", action="store_true", help="若数据不存在则生成演示数据")
    sp.set_defaults(func=cmd_train)

    # merge
    sp = sub.add_parser("merge", help="合并 LoRA adapter 导出完整模型")
    sp.add_argument("--xtuner_cfg", required=True)
    sp.add_argument("--work_dir", default=str(dpaths.work_dir))
    sp.add_argument("--merged_dir", default=str(dpaths.merged_dir))
    sp.add_argument("--strategy", default="xtuner_export", choices=["xtuner_export"])
    sp.set_defaults(func=cmd_merge)

    # quantize_awq
    sp = sub.add_parser("quantize_awq", help="lmdeploy + AWQ 量化（W4A16 INT4）")
    sp.add_argument("--merged_dir", default=str(dpaths.merged_dir))
    sp.add_argument("--quant_dir", default=str(dpaths.quant_dir))
    sp.add_argument("--w_bits", type=int, default=4)
    sp.add_argument("--a_bits", type=int, default=16)
    sp.add_argument("--group_size", type=int, default=None)
    sp.add_argument("--kv_cache_quant", action="store_true")
    sp.set_defaults(func=cmd_quantize_awq)

    # serve
    sp = sub.add_parser("serve", help="lmdeploy 启动 API 服务")
    sp.add_argument("--model_dir", default=str(dpaths.quant_dir), help="量化后模型目录（或 merged 模型目录）")
    sp.add_argument("--host", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=23333)
    sp.add_argument("--kv_cache_quant", action="store_true")
    sp.set_defaults(func=cmd_serve)

    # gradio
    sp = sub.add_parser("gradio", help="启动 Gradio Web")
    sp.add_argument("--api_base", required=True, help="推理 API 地址，例如 http://127.0.0.1:23333")
    sp.add_argument("--api_key", default="", help="可选：OpenAI兼容API Key（也可用环境变量 OPENAI_API_KEY）")
    sp.add_argument("--model_name", default="local", help="OpenAI 兼容接口中的 model 字段")
    sp.add_argument("--timeout", type=int, default=120)
    sp.add_argument("--host", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=7860)
    sp.add_argument("--temperature", type=float, default=0.7)
    sp.add_argument("--top_p", type=float, default=0.9)
    sp.add_argument("--max_new_tokens", type=int, default=512)
    sp.set_defaults(func=cmd_gradio)

    # eval
    sp = sub.add_parser("eval", help="离线评测：输出质量/安全/格式 + 延迟/tokens 指标")
    sp.add_argument("--api_base", required=True, help="推理 API 地址，例如 http://127.0.0.1:23333")
    sp.add_argument("--api_key", default="", help="可选：OpenAI兼容API Key（也可用环境变量 OPENAI_API_KEY）")
    sp.add_argument("--model_name", default="local", help="OpenAI 兼容接口中的 model 字段")
    sp.add_argument("--eval_set", required=True, help="评测集 jsonl 路径")
    sp.add_argument("--report_dir", required=True, help="报告输出目录")
    sp.add_argument("--max_samples", type=int, default=200)
    sp.add_argument("--sleep_ms", type=int, default=0)
    sp.add_argument("--timeout", type=int, default=120)
    sp.add_argument("--temperature", type=float, default=0.0, help="评测默认用更稳的温度")
    sp.add_argument("--top_p", type=float, default=1.0)
    sp.add_argument("--max_new_tokens", type=int, default=512)
    sp.set_defaults(func=cmd_eval)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # 小提示：建议在 AutoDL 上设置 HF_ENDPOINT / MODELSCOPE_CACHE 等
    # 这里不强制写死，避免影响你的现有环境。
    args.func(args)


if __name__ == "__main__":
    main()
