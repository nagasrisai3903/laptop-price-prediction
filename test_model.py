import math
import tempfile
import unittest
from pathlib import Path
from model import demo_data, clean, save_sql, read_sql, train, TARGET
from app import page

class Tests(unittest.TestCase):
    def test_sql_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'test.db'; self.assertEqual(save_sql(demo_data(100),db),100); rows,source=read_sql(db); self.assertEqual(len(rows),100); self.assertEqual(source,'synthetic')
    def test_missing_columns(self):
        with self.assertRaises(ValueError): clean([{'brand':'A'}])
    def test_bad_price_and_duplicate(self):
        rows=demo_data(100); rows[0][TARGET]=-1; rows.append(rows[1].copy()); self.assertEqual(len(clean(rows)),99)
    def test_imputation(self):
        rows=demo_data(100); rows[0]['ram_gb']=None; rows[0]['brand']=None; models,_,_=train(rows); self.assertTrue(math.isfinite(models['Ridge'].predict([rows[0]])[0]))
    def test_fit_predict(self):
        rows=demo_data(); models,metrics,points=train(rows); self.assertEqual(len(points),120); self.assertLess(metrics['Ridge']['RMSE'],metrics['Mean baseline']['RMSE']); rows[0]['brand']='Unseen'; self.assertTrue(math.isfinite(models['Ridge'].predict([rows[0]])[0]))
    def test_page(self):
        rows=demo_data(100); models,metrics,points=train(rows); body=page(rows,'synthetic',models,metrics,points,{'estimate':['1']}); self.assertIn('Estimated price:',body); self.assertIn('Synthetic demo dataset',body)

if __name__=='__main__': unittest.main()
