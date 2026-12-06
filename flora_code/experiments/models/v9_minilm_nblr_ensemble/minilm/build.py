"""Step 1: fill model_template.py with the pretrained config + vocab -> model.py, and convert the
pretrained weights -> init_state.pt.  Run inside minilm/:
    python build.py ../../../pretrained/minilm .
"""
import base64, json, os, sys, zlib
import torch
from safetensors.torch import load_file

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
cfg = json.load(open(os.path.join(src, 'config.json')))
vocab = open(os.path.join(src, 'vocab.txt'), encoding='utf-8').read().rstrip('\n')
assert len(vocab.split('\n')) == cfg['vocab_size'], (len(vocab.split('\n')), cfg['vocab_size'])
b64 = base64.b64encode(zlib.compress(vocab.encode('utf-8'), 9)).decode()
t = open('model_template.py').read()
for k, v in {'__VOCAB_SIZE__': cfg['vocab_size'], '__HIDDEN__': cfg['hidden_size'], '__LAYERS__': cfg['num_hidden_layers'],
             '__HEADS__': cfg['num_attention_heads'], '__INTERMEDIATE__': cfg['intermediate_size'],
             '__MAX_POS__': cfg['max_position_embeddings'], '__VOCAB_B64__': b64}.items():
    t = t.replace(k, str(v))
open(os.path.join(out, 'model.py'), 'w').write(t)

sd = load_file(os.path.join(src, 'model.safetensors'))
sd = {(k[5:] if k.startswith('bert.') else k): v for k, v in sd.items()}
sys.path.insert(0, out)
from model import Model
m = Model()
own = m.state_dict()
loaded = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
missing = [k for k in own if k not in loaded]
print(f'loaded {len(loaded)} tensors; not from checkpoint: {missing}')
m.load_state_dict(loaded, strict=False)
torch.save(m.state_dict(), os.path.join(out, 'init_state.pt'))
print('model.py size', os.path.getsize(os.path.join(out, 'model.py')), 'bytes')
