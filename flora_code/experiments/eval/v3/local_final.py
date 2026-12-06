import sys, csv, numpy as np, torch, importlib.util
sys.path.insert(0, 'models/v7_nblr_style')
torch.set_num_threads(2)
rd = lambda p: [(r['headline'], int(r['label']), r['origin'], r['month']) for r in csv.DictReader(open(p, encoding='utf-8'))]
def imp(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
v7m = imp('models/v7_nblr_style/model.py', 'model'); sys.modules['model'] = v7m
v7t = imp('models/v7_nblr_style/train.py', 'v7train')
V = {'val_2025': rd('val_2025.csv'), 'val_late': rd('val_late.csv')}
m = v7t.fit(rd('train_2024plus_holdout.csv'), 0.05)
for vn, v in V.items():
    s = m.decision([d[0] for d in v]); np.save(f'v7_v3_{vn}.npy', s)
    print(f'v7 (2024+ holdout) {vn}: {np.mean((s > 0) == np.array([d[1] for d in v])):.4f}', flush=True)
full = rd('train_2024plus_full.csv')
m = v7t.fit(full, 0.05); torch.save(m.state_dict(), 'v7_v3_full.pt'); print('v7 full saved', len(full), flush=True)

sys.modules.pop('model'); sys.modules.pop('preprocess', None); sys.path.remove('models/v7_nblr_style')
sys.path.insert(0, 'work/v8build/out')
import train as t8
from model import Model
lm = Model(); lm.load_state_dict(torch.load('work/v8build/out/init_state.pt'))
t8.train(lm, [(d[0], d[1]) for d in full], 2, 5e-5, 1e-3)
torch.save(lm.state_dict(), 'minilm_v3_full.pt'); print('MiniLM full saved', flush=True)
