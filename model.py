"""Local educational regression, using only the Python standard library."""
import argparse
import csv
import json
import math
import random
import sqlite3
from collections import Counter
from contextlib import closing
from statistics import mean, median, pstdev

CATEGORICAL = ['brand', 'processor', 'storage_type', 'gpu']
NUMERIC = ['ram_gb', 'storage_gb', 'screen_inches', 'weight_kg']
FEATURES = CATEGORICAL + NUMERIC
TARGET = 'price_inr'
COLUMNS = FEATURES + [TARGET]


def demo_data(n=600):
    rng = random.Random(42)
    cpus = {'i3': 3000, 'i5': 12000, 'i7': 28000, 'Ryzen 3': 3500, 'Ryzen 5': 11000, 'Ryzen 7': 26000}
    rows = []
    for _ in range(n):
        row = dict(brand=rng.choice(['Acer', 'Asus', 'Dell', 'HP', 'Lenovo']), processor=rng.choice(list(cpus)),
                   storage_type=rng.choices(['SSD', 'HDD'], [85, 15])[0], gpu=rng.choices(['Integrated', 'Dedicated'], [75, 25])[0],
                   ram_gb=rng.choice([4, 8, 16, 32]), storage_gb=rng.choice([256, 512, 1024, 2048]),
                   screen_inches=rng.choice([13.3, 14, 15.6, 16]), weight_kg=round(rng.uniform(1.1, 2.7), 2))
        price = 15000 + cpus[row['processor']] + row['ram_gb']*1100 + row['storage_gb']*12 + (row['storage_type']=='SSD')*6000 + (row['gpu']=='Dedicated')*23000 + (row['brand']=='Dell')*3500 + (row['screen_inches']-13.3)*1800 + rng.gauss(0,3500)
        row[TARGET] = round(max(10000, price), 2)
        rows.append(row)
    return rows


def positive(value):
    try:
        x = float(value)
        return x if math.isfinite(x) and x > 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


def clean(rows):
    result, seen = [], set()
    for raw in rows:
        missing = set(COLUMNS) - raw.keys()
        if missing:
            raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
        row = {k: (str(raw[k]).strip() or None) if raw[k] is not None else None for k in CATEGORICAL}
        row.update({k: positive(raw[k]) for k in NUMERIC+[TARGET]})
        key = tuple(row[k] for k in COLUMNS)
        if row[TARGET] is not None and key not in seen:
            result.append(row); seen.add(key)
    if len(result) < 30:
        raise ValueError('At least 30 distinct rows with positive prices are required.')
    if any(not any(r[k] is not None for r in result) for k in FEATURES):
        raise ValueError('Every feature must contain at least one valid value.')
    return result


def save_sql(rows, db='laptops.db', source='synthetic'):
    rows = clean(rows)
    with closing(sqlite3.connect(db)) as con, con:
        con.execute('BEGIN')
        con.execute('DROP TABLE IF EXISTS laptops')
        con.execute('CREATE TABLE laptops (' + ','.join(k+(' TEXT' if k in CATEGORICAL else ' REAL') for k in COLUMNS)+')')
        con.executemany('INSERT INTO laptops VALUES ('+','.join('?' for _ in COLUMNS)+')', [tuple(r[k] for k in COLUMNS) for r in rows])
        con.execute('CREATE TABLE IF NOT EXISTS metadata (source TEXT NOT NULL)')
        con.execute('DELETE FROM metadata')
        con.execute('INSERT INTO metadata VALUES (?)', (source,))
    return len(rows)


def read_sql(db='laptops.db'):
    with closing(sqlite3.connect(db)) as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute('SELECT '+','.join(COLUMNS)+' FROM laptops')], con.execute('SELECT source FROM metadata').fetchone()[0]


class Ridge:
    """One-hot encoding, median/mode imputation, standardization and L2 regularization."""
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def encode(self, row):
        vals = [1.0]
        for k in CATEGORICAL:
            v = row.get(k) or self.modes[k]
            vals.extend(float(v == opt) for opt in self.categories[k])
        for k in NUMERIC:
            v = positive(row.get(k)) or self.medians[k]
            vals.append((v-self.means[k])/self.scales[k])
        return vals

    def fit(self, rows):
        self.modes, self.categories, self.medians, self.means, self.scales = {}, {}, {}, {}, {}
        for k in CATEGORICAL:
            counts = Counter(r[k] for r in rows if r[k] is not None)
            self.modes[k] = counts.most_common(1)[0][0] if counts else 'Unknown'
            self.categories[k] = sorted(counts) if counts else ['Unknown']
            if len(self.categories[k]) > 100:
                raise ValueError('Too many categories in '+k+'; normalize category names first.')
        for k in NUMERIC:
            valid = [r[k] for r in rows if r[k] is not None]
            self.medians[k] = median(valid) if valid else 1.0
            filled = [r[k] if r[k] is not None else self.medians[k] for r in rows]
            self.means[k] = mean(filled); self.scales[k] = pstdev(filled) or 1.0
        x = [self.encode(r) for r in rows]; y = [r[TARGET] for r in rows]
        # Solve (X^T X + alpha I) beta = X^T y, leaving intercept unpenalized.
        cols = list(zip(*x)); p = len(cols)
        a = [[sum(u*v for u,v in zip(cols[i],cols[j])) + (self.alpha if i==j and i else 0) for j in range(p)] + [sum(u*v for u,v in zip(cols[i],y))] for i in range(p)]
        for j in range(p):
            pivot = max(range(j,p),key=lambda i:abs(a[i][j])); a[j],a[pivot] = a[pivot],a[j]
            div = a[j][j]
            if abs(div)<1e-12: raise ValueError('Singular training system')
            a[j] = [v/div for v in a[j]]
            for i in range(p):
                if i != j:
                    factor = a[i][j]; a[i] = [u-factor*v for u,v in zip(a[i],a[j])]
        self.weights = [row[-1] for row in a]
        return self

    def predict(self, rows):
        return [sum(w*v for w,v in zip(self.weights,self.encode(row))) for row in rows]


def scores(actual, predicted):
    errors = [a-p for a,p in zip(actual,predicted)]
    sse = sum(e*e for e in errors); sst = sum((a-mean(actual))**2 for a in actual)
    return {'MAE': mean(abs(e) for e in errors), 'RMSE': math.sqrt(sse/len(errors)), 'R2': 1-sse/sst if sst else None}


def train(rows):
    rows = clean(rows); random.Random(42).shuffle(rows)
    n = math.ceil(len(rows)*.2); test, training = rows[:n], rows[n:]
    model = Ridge().fit(training)
    actual = [r[TARGET] for r in test]; predicted = model.predict(test)
    baseline = [mean(r[TARGET] for r in training)]*n
    return {'Ridge':model}, {'Ridge':scores(actual,predicted), 'Mean baseline':scores(actual,baseline)}, [{'actual':a,'predicted':p} for a,p in zip(actual,predicted)]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--csv'); parser.add_argument('--db',default='laptops.db'); args = parser.parse_args()
    if args.csv:
        with open(args.csv,encoding='utf-8-sig',newline='') as file: rows=list(csv.DictReader(file))
    else: rows=demo_data()
    print('Rows:',save_sql(rows,args.db,'user CSV' if args.csv else 'synthetic'))
    rows,source=read_sql(args.db); _,metrics,_=train(rows); print('Source:',source); print(json.dumps(metrics,indent=2))

if __name__=='__main__': main()
