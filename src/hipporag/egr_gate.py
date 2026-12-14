"""Gold-free routing, not a proof of entailment or answer correctness."""
import math
import re
import unicodedata
from dataclasses import dataclass,asdict
from typing import Any, Dict, Optional, Sequence

def normalize(text):
    text=unicodedata.normalize('NFKC',str(text)).casefold()
    return ' '.join(''.join(c if c.isalnum() or c.isspace() else ' ' for c in text).split())

def is_boolean_question(question):
    return bool(re.match(r'^\s*(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would|should|must)\b',question,re.I))

@dataclass(frozen=True)
class GateDecision:
    route_to_repair:bool
    reason:str
    normalized_answer:str
    matched_context_indices:tuple
    lexical_check_applicable:bool
    risk_score:Optional[float]=None
    risk_threshold:Optional[float]=None
    cost_ratio:Optional[float]=None
    risk_features:Optional[Dict[str,float]]=None
    def to_dict(self):return asdict(self)

def decide(question,answer,contexts):
    if len(contexts)<5:raise ValueError('gate requires Native5 before optional Dense additions')
    ans=normalize(answer)
    if not ans or ans in ('unknown','cannot be determined','cannot be determined from the provided text','cannot be determined from the text'):
        return GateDecision(True,'empty_or_explicit_abstention',ans,(),True)
    if ans in ('yes','no','true','false'):
        if is_boolean_question(question):return GateDecision(False,'boolean_nonextractive_exemption_unverified',ans,(),False)
        return GateDecision(True,'boolean_answer_to_nonboolean_question',ans,(),True)
    hits=tuple(i for i,text in enumerate(contexts) if ans in normalize(text))
    return GateDecision(not bool(hits),'answer_span_found_not_entailment' if hits else 'answer_span_absent',ans,hits,True)


# Default calibrated logistic regression weights for g_rule==0 risk scoring
# (intercept, u_nll, s_evid). Combined with string-rule fallback: g = g_rule OR (p_err > tau*(lambda)).
# Calibrated so tau*(lambda=2)=0.667 targets the high-error band (u_nll > 0.23 or s_evid < 0.70).
DEFAULT_RISK_WEIGHTS: Dict[str, float] = {
    'intercept': -0.20,
    'u_nll': 9.20,
    's_evid': -1.25,
    'h_lex': 0.0,
    'v_struct': 0.0,
}


def compute_answer_uncertainty(token_logprobs: Optional[Sequence[Dict[str, Any]]]) -> float:
    """Compute length-normalized negative log-likelihood of the answer span tokens."""
    if not token_logprobs:
        return 0.0
    # Locate the last occurrence of 'Answer:' in the token stream so NLL reflects answer confidence.
    accum = ''
    answer_start_idx = 0
    for idx, item in enumerate(token_logprobs):
        tok = str(item.get('token', ''))
        accum += tok
        if 'Answer:' in accum:
            answer_start_idx = idx + 1
    span = token_logprobs[answer_start_idx:] if answer_start_idx < len(token_logprobs) else token_logprobs
    nlls = []
    for item in span:
        tok = str(item.get('token', ''))
        if tok in ('<|im_end|>', '<|endoftext|>', '</s>', ''):
            continue
        lp = item.get('logprob')
        if lp is not None:
            nlls.append(-float(lp))
    if not nlls:
        return 0.0
    return float(sum(nlls) / len(nlls))


def extract_risk_features(
    question: str,
    answer: str,
    contexts: Sequence[str],
    *,
    token_logprobs: Optional[Sequence[Dict[str, Any]]] = None,
    reranker: Any = None,
) -> Dict[str, float]:
    """Extract 3D+ risk feature vector z(q, C_0, a_0) without Gold labels."""
    base = decide(question, answer, contexts)
    u_nll = compute_answer_uncertainty(token_logprobs)
    too_long = len(base.normalized_answer.split()) > 40
    v_struct = 1.0 if (too_long or base.reason in ('empty_or_explicit_abstention', 'boolean_answer_to_nonboolean_question')) else 0.0
    h_lex = 1.0 if (not base.route_to_repair and not too_long) else 0.0
    s_evid = 0.0
    if reranker is not None and hasattr(reranker, 'score') and contexts:
        query_ans = f"{question} Answer: {answer}"
        scores = reranker.score(query_ans, contexts)
        if scores:
            s_evid = float(max(scores))
    return {
        'u_nll': round(u_nll, 6),
        's_evid': round(s_evid, 6),
        'h_lex': h_lex,
        'v_struct': v_struct,
    }


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def decide_cost_sensitive(
    question: str,
    answer: str,
    contexts: Sequence[str],
    *,
    token_logprobs: Optional[Sequence[Dict[str, Any]]] = None,
    reranker: Any = None,
    cost_ratio: float = 2.0,
    weights: Optional[Dict[str, float]] = None,
) -> GateDecision:
    """Cost-sensitive Bayes risk gate: g = I[P_hat(y=1|z) > lambda/(1+lambda)]."""
    base = decide(question, answer, contexts)
    feats = extract_risk_features(question, answer, contexts, token_logprobs=token_logprobs, reranker=reranker)
    w = weights if weights is not None else DEFAULT_RISK_WEIGHTS
    logit = (
        float(w.get('intercept', 0.0))
        + float(w.get('u_nll', 0.0)) * feats['u_nll']
        + float(w.get('s_evid', 0.0)) * feats['s_evid']
        + float(w.get('h_lex', 0.0)) * feats['h_lex']
        + float(w.get('v_struct', 0.0)) * feats['v_struct']
    )
    p_err = _sigmoid(logit)
    lam = float(cost_ratio)
    tau = lam / (1.0 + lam)
    # String-rule deterministic gate serves as the safety floor (fallback):
    # g = g_rule OR (p_err > tau*(lambda)).
    rule_triggered = base.route_to_repair or (feats['v_struct'] >= 0.5)
    risk_triggered = p_err > tau
    route = rule_triggered or risk_triggered
    if rule_triggered:
        reason = base.reason if base.route_to_repair else 'overlong_answer_structural_violation'
    elif risk_triggered:
        reason = 'cost_sensitive_risk_above_tau'
    else:
        reason = 'cost_sensitive_risk_below_tau'
    return GateDecision(
        route_to_repair=route,
        reason=reason,
        normalized_answer=base.normalized_answer,
        matched_context_indices=base.matched_context_indices,
        lexical_check_applicable=base.lexical_check_applicable,
        risk_score=round(p_err, 6),
        risk_threshold=round(tau, 6),
        cost_ratio=lam,
        risk_features=feats,
    )

def run_grounded_gate(question,contexts,baseline_call,repair_call):
    """Callbacks own native QA and complete EGR+verification, unchanged.
    Baseline is called once. EGR callback is never invoked on bypass.
    """
    baseline=baseline_call();decision=decide(question,baseline['answer'],contexts)
    result=repair_call() if decision.route_to_repair else baseline
    return {**result,'grounded_gate':decision.to_dict(),'baseline_answer':baseline['answer']}
