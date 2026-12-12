"""
mmproj-audit: Automated Pre-Deployment Interference & Counterfactual Auditor for Modular Projectors.

Evaluates any `.umcc` plugin against its frozen LLM backbone across 4 empirical axes:
  1. Standalone Accuracy (V2)
  2. Forward Interference on Clean Raw Text (V4 vs V1) + Modality Override (Echoing) Rate!
  3. Reverse Interference under Unrelated Raw Text (V3 vs V2)
  4. Counterfactual Consistency (CF_swap: does flipping the sensory feature actually flip the answer?)
Outputs an automated GO / CONDITIONAL / NO-GO deployment verdict and Markdown Scorecard!
"""

from __future__ import annotations

import json
import re
import string
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from umcc_kit.projectors import PluginSpec, generate_with_plugin, instantiate_projector


def normalize_ans(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(s.split())


def em_score(pred: str, gold: str) -> float:
    p = pred.splitlines()[0].strip() if pred else ""
    return 1.0 if normalize_ans(p) == normalize_ans(gold) else 0.0


def build_chat(tokenizer: AutoTokenizer, question: str, raw_context: Optional[str] = None, prefix: str = "") -> str:
    sys_msg = "Answer the question concisely with ONLY the exact short answer (a single word, short phrase, or Yes/No). Do not explain."
    if raw_context is not None:
        user_msg = f"Context:\n{raw_context}\n\nQuestion: {question}"
    else:
        user_msg = f"{prefix}\nQuestion: {question}" if prefix else f"Question: {question}"
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        tokenize=False, add_generation_prompt=True,
    )


@dataclass
class AuditResult:
    plugin_name: str
    modality: str
    projector_type: str
    backbone_id: str
    num_slots: int
    v1_clean_text_em: float
    v2_standalone_em: float
    v3_reverse_int_em: float
    v4_forward_int_em: float
    v4_modality_override_rate: float
    cf_swap_rate: Optional[float]
    forward_retention_pct: float
    reverse_retention_pct: float
    verdict: str                  # Overall: "GO" | "CONDITIONAL" | "NO-GO"
    deployment_matrix: Dict[str, str]  # {"standalone", "direct_with_text", "isolated_materialization"}
    diagnosis_notes: List[str]
    v4_failure_samples: List[Dict]
    elapsed_sec: float


def run_plugin_audit(
    llm: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    plugin_dir: Path,
    sensor_eval_items: List[Dict],     # [{"feat": Tensor(1,M,D), "question": str, "answer": str}]
    cf_pairs: List[Dict],              # [{"feat_a": Tensor, "feat_b": Tensor, "question": str, "answer_a": str, "answer_b": str}]
    text_qa_items: List[Dict],         # [{"context": str, "question": str, "answer": str}]
    dtype: torch.dtype = torch.bfloat16,
) -> AuditResult:
    t0 = time.perf_counter()
    spec, sd = PluginSpec.load(plugin_dir)
    bos_id = tokenizer.encode(build_chat(tokenizer, "Hi", None), add_special_tokens=False)[0]
    proj = instantiate_projector(spec, llm, bos_id, device="cuda", dtype=dtype)
    proj.load_state_dict({k: v.to(device="cuda", dtype=dtype) for k, v in sd.items()})
    proj.eval()

    n_txt = min(len(text_qa_items), len(sensor_eval_items))
    domain_vocab = {w.lower() for w in (spec.domain_vocab or [])}

    # V1: Clean Raw Text Only
    v1_scores = []
    for i in range(n_txt):
        it = text_qa_items[i]
        p = build_chat(tokenizer, it["question"], it["context"])
        pr = generate_with_plugin(llm, tokenizer, p, None, "none", None, dtype, 16)
        v1_scores.append(em_score(pr, it["answer"]))

    # V2: Standalone Modality Accuracy
    v2_scores = []
    for it in sensor_eval_items:
        p = build_chat(tokenizer, it["question"], None, spec.prompt_prefix)
        pr = generate_with_plugin(llm, tokenizer, p, proj, spec.projector_type, it["feat"], dtype, 16)
        v2_scores.append(em_score(pr, it["answer"]))

    # V3: Reverse Interference (Modality + Unrelated Raw Text)
    v3_scores = []
    for i in range(n_txt):
        s_it = sensor_eval_items[i]
        p = build_chat(tokenizer, s_it["question"], text_qa_items[i]["context"])
        pr = generate_with_plugin(llm, tokenizer, p, proj, spec.projector_type, s_it["feat"], dtype, 16)
        v3_scores.append(em_score(pr, s_it["answer"]))

    # V4: Forward Interference (Raw Text + Unrelated Modality) + Modality Override Detection
    v4_scores, override_hits, fail_samples = [], [], []
    for i in range(n_txt):
        t_it = text_qa_items[i]
        s_feat = sensor_eval_items[i]["feat"]
        p = build_chat(tokenizer, t_it["question"], t_it["context"])
        pr = generate_with_plugin(llm, tokenizer, p, proj, spec.projector_type, s_feat, dtype, 16)
        ok = em_score(pr, t_it["answer"])
        v4_scores.append(ok)
        p_norm = normalize_ans(pr.splitlines()[0] if pr else "")
        is_override = (ok == 0.0) and (p_norm in domain_vocab or any(tok in domain_vocab for tok in p_norm.split()))
        override_hits.append(1.0 if is_override else 0.0)
        if ok == 0.0 and len(fail_samples) < 5:
            fail_samples.append({"gold": t_it["answer"], "pred": pr, "modality_override": bool(is_override)})

    # Counterfactual Swap
    cf_scores = []
    for cp in cf_pairs:
        p = build_chat(tokenizer, cp["question"], None, spec.prompt_prefix)
        pa = generate_with_plugin(llm, tokenizer, p, proj, spec.projector_type, cp["feat_a"], dtype, 16)
        pb = generate_with_plugin(llm, tokenizer, p, proj, spec.projector_type, cp["feat_b"], dtype, 16)
        cf_scores.append(1.0 if (em_score(pa, cp["answer_a"]) == 1.0 and em_score(pb, cp["answer_b"]) == 1.0) else 0.0)

    v1 = round(float(np.mean(v1_scores)) * 100, 1)
    v2 = round(float(np.mean(v2_scores)) * 100, 1)
    v3 = round(float(np.mean(v3_scores)) * 100, 1)
    v4 = round(float(np.mean(v4_scores)) * 100, 1)
    ov = round(float(np.mean(override_hits)) * 100, 1)
    cf: Optional[float] = round(float(np.mean(cf_scores)) * 100, 1) if cf_scores else None
    fwd_ret = round(100.0 * v4 / max(1e-6, v1), 1)
    rev_ret = round(100.0 * v3 / max(1e-6, v2), 1)

    notes = []
    if fwd_ret < 90.0:
        notes.append(f"CRITICAL: Severe Forward Interference (Text retention {fwd_ret}%). Do NOT co-deploy with raw text without isolation!")
    if ov >= 20.0:
        notes.append(f"DIAGNOSIS: Modality Override / Echoing detected ({ov}% of text queries hijacked by {spec.modality} vocabulary).")
    if cf is None:
        notes.append("UNVERIFIED: No counterfactual pairs supplied; cannot issue full GO without CF_swap grounding test.")
    elif cf < 70.0:
        notes.append(f"WARNING: Weak Counterfactual Grounding (CF_swap={cf}%). Projector may rely on priors rather than slot-level structure.")
    if rev_ret < 90.0:
        notes.append(f"NOTE: Reverse Interference observed (retention {rev_ret}%). Direct co-mixing with text is NOT safe; use UMCC Isolated Materialization.")

    # Mode-specific deployment verdicts
    cf_ok = (cf is not None) and (cf >= 80.0)
    m_standalone = "GO" if (v2 >= 85.0 and cf_ok) else ("CONDITIONAL" if (v2 >= 85.0 and cf is None) else "NO-GO")
    m_direct_text = "GO" if (v2 >= 85.0 and fwd_ret >= 95.0 and rev_ret >= 90.0 and cf_ok) else "NO-GO"
    m_isolated_mat = (
        "GO" if (v2 >= 85.0 and fwd_ret >= 95.0 and cf_ok)
        else ("CONDITIONAL" if (v2 >= 85.0 and fwd_ret >= 95.0 and cf is None) else "NO-GO")
    )
    dep_matrix = {
        "standalone": m_standalone,
        "direct_with_text": m_direct_text,
        "isolated_materialization": m_isolated_mat,
    }

    if m_direct_text == "GO":
        verdict = "GO"
        if not notes:
            notes.append("PASS: Safe for both direct co-deployment and isolated Materialization.")
    elif m_isolated_mat == "GO":
        verdict = "GO (Materialization Only)"
    elif m_isolated_mat == "CONDITIONAL":
        verdict = "CONDITIONAL"
    else:
        verdict = "NO-GO"

    return AuditResult(
        plugin_name=spec.name,
        modality=spec.modality,
        projector_type=spec.projector_type,
        backbone_id=spec.backbone_id,
        num_slots=spec.num_slots,
        v1_clean_text_em=v1,
        v2_standalone_em=v2,
        v3_reverse_int_em=v3,
        v4_forward_int_em=v4,
        v4_modality_override_rate=ov,
        cf_swap_rate=cf,
        forward_retention_pct=fwd_ret,
        reverse_retention_pct=rev_ret,
        verdict=verdict,
        deployment_matrix=dep_matrix,
        diagnosis_notes=notes,
        v4_failure_samples=fail_samples,
        elapsed_sec=round(time.perf_counter() - t0, 1),
    )


def format_audit_markdown(results: List[AuditResult]) -> str:
    lines = [
        "# `mmproj-audit` Pre-Deployment Interference & Counterfactual Scorecard",
        "",
        "| Plugin | Modality | Type | V2 Standalone | V4 Forward Int | Override | V3 Reverse Int | CF_swap | Direct w/ Text | Isolated Materialization | **Verdict** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        cf_str = f"{r.cf_swap_rate:.1f}%" if r.cf_swap_rate is not None else "UNVERIFIED"
        lines.append(
            f"| `{r.plugin_name}` | {r.modality} | `{r.projector_type}` | "
            f"{r.v2_standalone_em:.1f}% | **{r.v4_forward_int_em:.1f}%** ({r.forward_retention_pct:.0f}%) | "
            f"{r.v4_modality_override_rate:.1f}% | {r.v3_reverse_int_em:.1f}% | {cf_str} | "
            f"{r.deployment_matrix['direct_with_text']} | {r.deployment_matrix['isolated_materialization']} | **{r.verdict}** |"
        )
    lines.append("")
    for r in results:
        lines.append(f"### Diagnosis: `{r.plugin_name}` — **{r.verdict}**")
        for n in r.diagnosis_notes:
            lines.append(f"- {n}")
        if r.v4_failure_samples:
            lines.append("- Sample V4 failures: " + ", ".join(f"`gold={s['gold']}`→`pred={s['pred']}` (override={s['modality_override']})" for s in r.v4_failure_samples[:3]))
        lines.append("")
    return "\n".join(lines)
