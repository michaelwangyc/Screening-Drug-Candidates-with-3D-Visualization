"""Unconditional character causal LM: KIBA initial training then disjoint fine-tuning.
Run: python train.py --source data/raw/kiba.tab --out NEW_DIRECTORY
Only ID1/X1 are read. No biological labels, target conditioning, or optimization.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,pathlib,json,hashlib,time,random,sys,importlib.metadata
import numpy as np,pandas as pd,torch
from torch import nn
from rdkit import Chem,RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')
class LM(nn.Module):
 def __init__(self,vocab):
  super().__init__();self.emb=nn.Embedding(vocab,48,padding_idx=0);self.gru=nn.GRU(48,128,2,batch_first=True);self.head=nn.Linear(128,vocab)
 def forward(self,x,h=None):
  y,h=self.gru(self.emb(x),h);return self.head(y),h

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(exist_ok=False,parents=True)
 seed=6140;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
 assert torch.cuda.is_available();device='cuda';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();save=lambda n,x:(out/n).write_text(json.dumps(x,indent=2),encoding='utf-8')
 raw=pd.read_csv(a.source,sep='\t',usecols=['ID1','X1']);pool={};reject=0
 for sm in sorted(raw.X1.dropna().unique()):
  m=Chem.MolFromSmiles(sm)
  if m is None:reject+=1;continue
  can=Chem.MolToSmiles(m,isomericSmiles=True)
  if len(Chem.GetMolFrags(m))!=1 or not 10<=m.GetNumHeavyAtoms()<=50 or not 150<=Descriptors.MolWt(m)<=600 or len(can)>120 or any(at.GetAtomicNum() not in [6,7,8,9,15,16,17,35,53] for at in m.GetAtoms()):reject+=1;continue
  key=Chem.MolToInchiKey(m);pool.setdefault(key,can)
 items=sorted(pool.items());rng=np.random.default_rng(seed);items=[items[i] for i in rng.permutation(len(items))];n=len(items);splits={'pretrain':items[:int(n*.7)],'finetune':items[int(n*.7):int(n*.9)],'holdout':items[int(n*.9):]};save('data_splits.json',{k:[{'inchikey':i,'smiles':s} for i,s in v] for k,v in splits.items()})
 # Fixed ASCII character vocabulary avoids learning vocabulary from the holdout.
 tokens=['<PAD>','<BOS>','<EOS>']+[chr(i) for i in range(33,127)];vocab={s:i for i,s in enumerate(tokens)};save('tokens.json',tokens)
 cfg={'seed':seed,'architecture':'2-layer unidirectional GRU','embedding_dim':48,'hidden_dim':128,'layers':2,'batch_size':128,'max_smiles_characters':120,'pretrain_epochs':40,'finetune_epochs':20,'pretrain_lr':.002,'finetune_lr':.0003,'generation_count':256,'temperature':.8,'generation_seed':6141,'source_url':'https://tdcommons.ai/multi_pred_tasks/dti/','source_sha256':sha(pathlib.Path(a.source)),'data_splits_sha256':sha(out/'data_splits.json'),'source_columns_read':['ID1','X1'],'raw_rows':len(raw),'raw_unique_smiles':int(raw.X1.nunique()),'excluded_raw_unique':reject,'eligible_unique_inchikey':n,'split_counts':{k:len(v) for k,v in splits.items()},'split_overlap':False,'selection':'single fragment, elements C N O F P S Cl Br I, heavy atoms 10-50, MW150-600, canonical length<=120; no activity labels','versions':{k:importlib.metadata.version(k) for k in ['torch','rdkit','numpy','pandas']},'device':torch.cuda.get_device_name(0)};save('config.json',cfg)
 keys=[set(i for i,s in v) for v in splits.values()];assert not(keys[0]&keys[1] or keys[0]&keys[2] or keys[1]&keys[2])
 def tensor(items):
  x=torch.zeros((len(items),122),dtype=torch.long)
  for j,(_,s) in enumerate(items):x[j,:len(s)+2]=torch.tensor([1]+[vocab[c] for c in s]+[2])
  return x.to(device)
 data={k:tensor(v) for k,v in splits.items()};model=LM(len(tokens)).to(device);cfg['parameters']=sum(p.numel() for p in model.parameters());save('config.json',cfg);logs=[]
 def loss(x):
  logits,_=model(x[:,:-1]);return nn.functional.cross_entropy(logits.flatten(0,1),x[:,1:].flatten(),ignore_index=0)
 def evaluate():
  model.eval()
  with torch.no_grad():return float(loss(data['holdout']))
 init_holdout=evaluate();stages={}
 for stage,epochs,lr in [('pretrain',40,.002),('finetune',20,.0003)]:
  if stage=='finetune':
   checkpoint=torch.load(out/'pretrain.pt',map_location=device,weights_only=True);model.load_state_dict(checkpoint);assert all(torch.equal(v,checkpoint[k]) for k,v in model.state_dict().items())
  opt=torch.optim.AdamW(model.parameters(),lr=lr);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
  for epoch in range(1,epochs+1):
   model.train();idx=torch.randperm(len(data[stage]),device=device);total=0;count=0
   for ids in idx.split(128):
    x=data[stage][ids];opt.zero_grad(set_to_none=True);l=loss(x);l.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();num=int((x[:,1:]!=0).sum());total+=float(l.detach())*num;count+=num
   row={'stage':stage,'epoch':epoch,'train_token_nll':total/count};logs.append(row)
   if epoch==1 or epoch%10==0:print(json.dumps(row),flush=True)
  torch.cuda.synchronize();stages[stage]={'seconds':time.perf_counter()-start,'epochs':epochs,'holdout_token_nll':evaluate(),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()};torch.save(model.state_dict(),out/(stage+'.pt'));stages[stage]['weights_sha256']=sha(out/(stage+'.pt'));save('training.json',{'initial_holdout_token_nll':init_holdout,'stages':stages,'epochs':logs})
 assert stages['pretrain']['weights_sha256']!=stages['finetune']['weights_sha256']
 torch.manual_seed(6141);torch.cuda.manual_seed_all(6141);model.eval();generated=[]
 with torch.no_grad():
  for batch in range(4):
   ids=torch.ones((64,1),dtype=torch.long,device=device);h=None;seq=[[] for _ in range(64)];finished=[False]*64
   for step in range(121):
    logits,h=model(ids,h);logits=logits[:,-1]/.8;logits[:,:2]=-float('inf');ids=torch.multinomial(logits.softmax(-1),1)
    for j,k in enumerate(ids[:,0].tolist()):
     if not finished[j]:
      if k==2:finished[j]=True
      else:seq[j].append(tokens[k])
   generated.extend([{'raw_smiles':''.join(s),'terminated':f} for s,f in zip(seq,finished)])
 train_sm={s for name in ['pretrain','finetune'] for _,s in splits[name]};train_keys=keys[0]|keys[1];allsource=set(pool);seen=set();candidates=[]
 for i,row in enumerate(generated):
  sm=row['raw_smiles'];m=Chem.MolFromSmiles(sm) if sm else None;valid=m is not None and m.GetNumAtoms()>0;can=Chem.MolToSmiles(m) if valid else None;key=Chem.MolToInchiKey(m) if valid else None;row.update(sample_id=i,rdkit_valid=valid,canonical_smiles=can,inchikey=key,novel_vs_training_canonical=valid and can not in train_sm,novel_vs_training_inchikey=valid and key not in train_keys,novel_vs_eligible_source=valid and key not in allsource)
  if valid and can not in seen:
   seen.add(can)
   if key not in train_keys:candidates.append(dict(row))
 save('generated_raw.json',generated);save('candidates.json',candidates);valid=[x for x in generated if x['rdkit_valid']];summary={'raw_sequences':len(generated),'terminated':sum(x['terminated'] for x in generated),'rdkit_valid':len(valid),'validity_rate':len(valid)/len(generated),'canonical_unique_valid':len(seen),'novel_canonical_unique':len({x['canonical_smiles'] for x in valid if x['novel_vs_training_canonical']}),'novel_inchikey_unique':len({x['inchikey'] for x in valid if x['novel_vs_training_inchikey']}),'candidate_rows':len(candidates),'finetune_loaded_pretrain_checkpoint':True,'checkpoints_differ':True,'limitations':'Small single-source proof of actual pretraining/fine-tuning. RDKit validity is not efficacy, safety, synthesizability or drug-likeness. KIBA is kinase-enriched; unconditional does not remove source bias. No label/target optimization; holdout not used for checkpoint selection.'};save('summary.json',summary);save('hashes.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()});print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
