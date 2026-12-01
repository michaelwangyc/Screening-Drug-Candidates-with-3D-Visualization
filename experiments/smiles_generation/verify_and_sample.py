"""Replay the recorded CUDA sampler without training or distributing source molecules."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import hashlib
import json
from pathlib import Path
import torch
from rdkit import Chem, RDLogger
from train import LM

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', type=Path, help='Optional locally regenerated/private data_splits.json; required to recompute novelty.')
    parser.add_argument('--output', type=Path, required=True, help='New verification JSON; refuses overwrite.')
    args = parser.parse_args()
    assert not args.output.exists(), 'Choose a new output file.'
    RDLogger.DisableLog('rdApp.*')
    root = Path(__file__).resolve().parent
    run = root / 'run_01'
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    expected = json.loads((run / 'replay_fingerprints.json').read_text())
    cfg = json.loads((run / 'config.json').read_text())
    tokens = json.loads((run / 'tokens.json').read_text())
    assert torch.cuda.is_available(), 'Recorded exact replay requires CUDA.'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    weights = {}
    for stage in ('pretrain', 'finetune'):
        file = run / (stage + '.pt')
        assert sha(file) == expected['weights_sha256'][stage]
        state = torch.load(file, map_location='cpu', weights_only=True)
        assert isinstance(state, dict) and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items())
        model = LM(len(tokens))
        model.load_state_dict(state, strict=True)
        assert sum(p.numel() for p in model.parameters()) == cfg['parameters']
        weights[stage] = state
    assert any(not torch.equal(weights['pretrain'][k], weights['finetune'][k]) for k in weights['pretrain'])
    model = LM(len(tokens)).cuda()
    model.load_state_dict(weights['finetune']); model.eval()
    torch.manual_seed(6141); torch.cuda.manual_seed_all(6141)
    sequences, terminated = [], []
    with torch.no_grad():
        for _ in range(4):
            ids = torch.ones((64, 1), dtype=torch.long, device='cuda')
            hidden = None; seq = [[] for _ in range(64)]; done = [False] * 64
            for _ in range(121):
                logits, hidden = model(ids, hidden)
                logits = logits[:, -1] / .8
                logits[:, :2] = -float('inf')
                ids = torch.multinomial(logits.softmax(-1), 1)
                for j, k in enumerate(ids[:, 0].tolist()):
                    if not done[j]:
                        if k == 2: done[j] = True
                        else: seq[j].append(tokens[k])
            sequences.extend(''.join(s) for s in seq); terminated.extend(done)
    assert [hashlib.sha256(s.encode()).hexdigest() for s in sequences] == expected['raw_sequence_sha256']
    assert terminated == expected['terminated']
    valid = []
    for s in sequences:
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is not None and mol.GetNumAtoms():
            valid.append((Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol)))
    unique = {s for s, _ in valid}
    assert len(valid) == expected['rdkit_valid'] and len(unique) == expected['canonical_unique']
    result = {'state_dict_only_both_checkpoints': True, 'checkpoint_hashes_match': True,
              'checkpoints_differ': True, 'parameters': cfg['parameters'],
              'checkpoint_reload_generation_exact_match': True, 'raw_count': len(sequences),
              'terminated': sum(terminated), 'rdkit_valid': len(valid), 'canonical_unique': len(unique),
              'novelty_recomputed': False, 'novel_vs_training': None,
              'versions': {'torch': torch.__version__, 'rdkit': __import__('rdkit').__version__}}
    if args.splits:
        assert sha(args.splits) == cfg['data_splits_sha256']
        splits = json.loads(args.splits.read_text())
        sets = [{x['inchikey'] for x in splits[k]} for k in ('pretrain','finetune','holdout')]
        assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
        training = {x['smiles'] for k in ('pretrain', 'finetune') for x in splits[k]}
        novel = unique - training
        novel_keys = {k for _, k in valid} - (sets[0] | sets[1])
        assert len(novel) == len(novel_keys) == expected['novel_vs_training']
        result.update(novelty_recomputed=True, novel_vs_training=len(novel), splits_sha256_match=True, all_split_overlaps_zero=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
