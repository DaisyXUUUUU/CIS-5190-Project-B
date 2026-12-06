"""Fill model_template.py with the pretrained config + vocab -> model.py; convert weights -> init_state.pt.
usage: python build.py <pretrained_dir> <out_dir>"""
import base64, json, os, sys, zlib
import torch
from safetensors.torch import load_file

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
cfg = json.load(open(os.path.join(src, 'config.json')))
vocab = open(os.path.join(src, 'vocab.txt'), encoding='utf-8').read().rstrip('\n')
assert len(vocab.split('\n')) == cfg['vocab_size'], (len(vocab.split('\n')), cfg['vocab_size'])
b64 = base64.b64encode(zlib.compress(vocab.encode('utf-8'), 9)).decode()
t = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_template.py')).read()
for k, v in {'__VOCAB_SIZE__': cfg['vocab_size'], '__HIDDEN__': cfg['hidden_size'], '__LAYERS__': cfg['num_hidden_layers'],
             '__HEADS__': cfg['num_attention_heads'], '__INTERMEDIATE__': cfg['intermediate_size'],
             '__MAX_POS__': cfg['max_position_embeddings'], '__VOCAB_B64__': b64}.items():
    t = t.replace(k, str(v))
open(os.path.join(out, 'model.py'), 'w').write(t)

st = os.path.join(src, 'model.safetensors')
sd = load_file(st) if os.path.exists(st) else torch.load(os.path.join(src, 'pytorch_model.bin'), map_location='cpu')
def strip(k):
    for p in ('bert.', 'electra.'):
        if k.startswith(p):
            return k[len(p):]
    return k
sd = {strip(k).replace('.gamma', '.weight').replace('.beta', '.bias'): v for k, v in sd.items()}
emb = cfg.get('embedding_size', cfg['hidden_size'])
assert emb == cfg['hidden_size'], f'embedding_size {emb} != hidden_size: needs an embeddings_project layer'
sys.path.insert(0, out)
from model import Model
torch.manual_seed(0)  # deterministic classifier init
m = Model()
own = m.state_dict()
loaded = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
missing = [k for k in own if k not in loaded]
print(f'loaded {len(loaded)} tensors; not from checkpoint: {missing}')
m.load_state_dict(loaded, strict=False)
torch.save(m.state_dict(), os.path.join(out, 'init_state.pt'))
print('model.py size', os.path.getsize(os.path.join(out, 'model.py')), 'bytes')
