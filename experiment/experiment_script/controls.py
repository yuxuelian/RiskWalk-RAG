"""Explicit experiment-only EGR control adapter, no production research flags.
Run no-retrieval by returning the frozen engine's unresolved protocol on the
first genuine retrieval request, never fabricating a supported answer.
"""
from contextlib import contextmanager

@contextmanager
def egr_control(*,disable_gate=False,no_retrieval=False,no_verifier=False,original_query=False,bridge_top_k=3,budget_offset=2):
 # Context is process-wide: one condition per process, never concurrent arms.
 import hipporag.egr_adapter as adapter
 original=adapter.EvidenceChainRepairRunner
 run_chain=adapter.run_chain
 verifier=adapter.verify_answer
 if no_verifier:
  adapter.verify_answer=lambda question, plans, result, judge, events: result
 if original_query:
  # Keep bridge rounds and passage budget; change only the retrieval query.
  from contextvars import ContextVar
  question=ContextVar('original_question')
  def bind_question(rag,solution,selected):
   token=question.set(solution.question)
   try:return run_chain(rag,solution,selected)
   finally:question.reset(token)
  adapter.run_chain=bind_question
 gate=None
 if disable_gate:
  import hipporag.egr_gate as gates
  gate=gates.decide
  def force(*args,**kwargs):
   decision=gate(*args,**kwargs)
   from dataclasses import replace
   return replace(decision,route_to_repair=True)
  gates.decide=force
 class Controlled(original):
  def __init__(self,judge,retrieve,emit=lambda _:None,*,dag_frontier_enabled=False):
   def bounded(messages):
    text,usage=judge(messages)
    if no_retrieval:
     import json
     # Keep model text intact except explicit unavailable-evidence termination;
     # parser itself decides valid missing-fact output inside the frozen runner.
     lines=text.splitlines()
     def needs_retrieval(line):
      label,sep,value=line.partition(':')
      if label.strip()!='Status' or not sep:return False
      try:return json.loads(value)=='need_retrieval'
      except ValueError:return False
     if any(needs_retrieval(line) for line in lines):
      lines=[('Status: "unresolved"' if line.startswith('Status:') else 'Breakpoint: null' if line.startswith('Breakpoint:') else line) for line in lines]
      text='\n'.join(lines)
    return text,usage
   def bridge(seed,k,round_number,existing):
    return retrieve(question.get() if original_query else seed,k,round_number,existing)
   super().__init__(bounded,bridge,emit,retrieval_top_k=bridge_top_k,budget_offset=budget_offset,dag_frontier_enabled=dag_frontier_enabled)
 adapter.EvidenceChainRepairRunner=Controlled
 try:yield
 finally:
  adapter.EvidenceChainRepairRunner=original
  adapter.run_chain=run_chain
  adapter.verify_answer=verifier
  if gate is not None:gates.decide=gate
