import sys, csv, numpy as np, torch
sys.path.insert(0, 'work/v8build/out')
import train as t8
from model import Model
torch.set_num_threads(2)
rd = lambda p: [(r['headline'], int(r['label'])) for r in csv.DictReader(open(p, encoding='utf-8'))]
V = {'VAL-2025': rd('val_2025.csv'), 'VAL-LATE': rd('val_late.csv')}
for name, path in [('old data', 'train_old_holdout.csv'), ('v3 2024+', 'train_2024plus_holdout.csv')]:
    tr = rd(path)
    m = Model(); m.load_state_dict(torch.load('work/v8build/out/init_state.pt'))
    t8.train(m, tr, 2, 5e-5, 1e-3)
    res = []
    for vn, v in V.items():
        with torch.no_grad():
            lg = torch.cat([m.logits([d[0] for d in v[i:i+256]]) for i in range(0, len(v), 256)])
        s = (lg[:, 1] - lg[:, 0]).numpy(); np.save(f'minilm_{name.replace(" ", "_")}_{vn}.npy', s)
        res.append(f'{vn} {np.mean((s > 0) == np.array([d[1] for d in v])):.4f}')
    print(f'MiniLM trained on {name} ({len(tr)}): ' + ' | '.join(res), flush=True)
