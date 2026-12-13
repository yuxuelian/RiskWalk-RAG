"""Concrete HippoRAG loader; never builds or writes shared indexes."""
import json,hashlib,os
from pathlib import Path
import urllib.request

class IdBoundPlans(dict):
 """Thread-local ID lookup prevents same-question records sharing different plans."""
 def __init__(self, rows):
  import threading
  self.rows=rows;self.local=threading.local()
 def bind_id(self,id):self.local.id=id
 def get(self,question,default=None):
  row=self.rows[getattr(self.local,'id',None)]
  assert row['question']==question
  return row['decomposed_questions']

def create(*,cfg,switches,output_root):
 from hipporag.HippoRAG import HippoRAG
 from hipporag.utils.config_utils import BaseConfig
 settings=dict(cfg['base_config']);assert settings['read_only_index'] is True
 assert not settings.get('force_index_from_scratch',False) and not settings.get('force_openie_from_scratch',False)
 repo=Path(__file__).resolve().parents[2].resolve()
 index=Path(cfg['index_root']).resolve();seal_path=Path(cfg['index_manifest']).resolve();seal=json.loads(seal_path.read_text())
 # Isolation guard: every input must live inside this worktree.
 for label,path in (('index_root',index),('index_manifest',seal_path)):
  assert path.is_relative_to(repo), f'{label} outside worktree: {path}'
 assert Path(settings['save_dir']).resolve().is_relative_to(repo), 'save_dir outside worktree'
 # SEALED paths are relative to the dataset index root; save_dir is its native subindex.
 sealed_root=seal_path.parent
 files=seal['files']
 if isinstance(files,list):files={entry['path']:entry['sha256'] for entry in files}
 assert isinstance(files,dict) and files
 # Explicit inventory path->sha256 is required, no missing-file fallback.
 assert Path(settings['save_dir']).resolve()==index.parent
 for rel,digest in files.items():
  candidate=sealed_root/rel;assert not candidate.is_symlink()
  p=candidate.resolve();p.relative_to(sealed_root);assert p.is_file()
  assert p.stat().st_mode & 0o222 == 0,'index artifacts must be sealed readonly'
  h=hashlib.sha256()
  with p.open('rb') as f:
   for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
  assert h.hexdigest()==digest
 assert seal['dataset']==cfg['dataset']
 req=urllib.request.Request(cfg['endpoint'].rstrip('/')+'/models')
 with urllib.request.urlopen(req,timeout=20) as response:identities=[x['id'] for x in json.load(response)['data']]
 assert cfg['model_identity'] in identities
 settings.update(switches);settings.update(qa_top_k=5,qa_workers=10)
 # HippoRAG derives its sealed working directory from the producer model label.
 # Open it under that existing label, then install the separately verified QA model.
 producer_identity=json.loads((index/'index_manifest.json').read_text()).get('openie',{}).get('identity',{})
 producer=producer_identity.get('model_name')
 assert producer
 # Restore the sealed producer's exact identity for read-only validation only.
 # QA is installed separately below without JSON response constraints.
 for key in ('temperature','seed','response_format'):
  if key in producer_identity:settings[key]=producer_identity[key]
 settings['llm_name']=producer
 # Install stateful lazy plans only after BaseConfig serialization during init.
 # dataclasses.asdict reconstructs dict subclasses and cannot copy clients/locks.
 init_settings=dict(settings)
 # Existing BaseConfig insists on precomputed plans when egr_enabled=True;
 # initialize immutable retrieval first, then enable the actual lazy runtime.
 if switches['egr_enabled']:init_settings['egr_enabled']=False
 rag=HippoRAG(global_config=BaseConfig(**init_settings))
 # Validate and materialize the sealed retrieval state before replacing QA.
 rag.prepare_retrieval_objects()
 if switches['egr_enabled']:
  from shared_cache import LazyPlans
  rag.global_config.egr_subqueries=LazyPlans(cfg,output_root)
  rag.global_config.egr_enabled=True
 from hipporag.llm.openai_gpt import CacheOpenAI
 qa_cfg=BaseConfig(llm_name=cfg['model_identity'],llm_base_url=cfg['endpoint'],llm_api_key_env=None,temperature=0,max_new_tokens=settings['max_new_tokens'],max_retry_attempts=0,llm_cache_dir=str(Path(output_root)/'llm-cache'),llm_extra_body={'enable_thinking':False,'chat_template_kwargs':{'enable_thinking':False}})
 qa=CacheOpenAI.from_experiment_config(qa_cfg)
 rag.qa_llm=qa;rag.extraction_llm=qa;rag.global_config.llm_name=cfg['model_identity']
 if rag.rerank_filter is not None:rag.rerank_filter.llm_infer_fn=qa.infer
 return rag,{'index_readonly':True,'model_verified':True,'single_index':True,'seal_inventory_files':len(files),'models':identities,'producer_model':producer}
