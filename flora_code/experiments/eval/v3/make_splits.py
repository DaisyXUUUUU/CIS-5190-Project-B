"""Freeze the v3 validation sets and the 2024+ training pool to CSV so every model (CPU or Colab) uses the same ones."""
import csv, runpy
g = runpy.run_path('data_exp.py', run_name='splits')   # rebuilds data / VAL_2025 / VAL_LATE / pool deterministically
yr = g['yr']
def dump(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['headline', 'label', 'origin', 'month']); w.writerows([[d[0], d[1], d[2], d[3]] for d in rows])
dump('val_2025.csv', g['VAL_2025']); dump('val_late.csv', g['VAL_LATE'])
dump('train_2024plus_holdout.csv', [d for d in g['pool'] if yr(d) >= 2024])                 # for checks
dump('train_2024plus_full.csv', [d for d in g['data'] if yr(d) >= 2024])                     # final training (includes val)
dump('train_old_holdout.csv', [d for d in g['pool'] if d[2] in ('provided', 'scraped')])     # old data, same holdout
print('written')
