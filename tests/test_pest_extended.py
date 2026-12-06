import ast,json,hashlib,unittest
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def functions():
 tree=ast.parse((ROOT/'src/landscape.py').read_text(encoding='utf-8'))
 wanted={'read_eurostat_prices','read_spending_tracker','read_social_evidence','company_type_flags'}
 tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
 ns=dict(pd=pd,np=np,Path=Path,json=json)
 exec(compile(tree,'landscape.py','exec'),ns)
 return ns
class ExtendedPESTTests(unittest.TestCase):
 def test_mixed_company_and_unknown_are_not_dropped(self):
  f=functions()['company_type_flags']
  d=f(pd.Series(['COMPANY','COMPANY; UNKNOWN','COMPANY; COMPANY GOV NON-PROFIT; UNKNOWN','UNKNOWN','UNIVERSITY','COMPANY; UNIVERSITY']))
  self.assertEqual(d.is_recorded_company.tolist(),[True,True,True,False,False,False])
  self.assertTrue(d.type_review_required.iloc[1])
 def test_eurostat_ignores_wrong_A1_dimensions(self):
  d=functions()['read_eurostat_prices'](ROOT/'data/external/Eurostat_nrg_pc_205.xlsx')
  row=d[(d.geography=='Italy')&(d.period=='2021-S2')&(d.band=='IA')&(d.currency=='Euro')&(d.tax=='Excluding taxes and levies')].iloc[0]
  # Checked directly against Sheet 1, cell B27 in the supplied workbook.
  self.assertAlmostEqual(row.price,0.2056)
  self.assertEqual(d.period.min(),'2021-S2');self.assertEqual(d.period.max(),'2026-S1')
  self.assertEqual(d.band.nunique(),7)
  self.assertTrue(d.loc[d.raw_value.eq(':'),'price'].isna().all())
 def test_tracker_total_and_absence(self):
  detail,summary=functions()['read_spending_tracker'](ROOT/'data/external/iea_spending/policies.json',ROOT/'data/external/iea_spending/categories.json')
  self.assertEqual(len(detail),2561)
  self.assertAlmostEqual(summary.set_index('country').loc['United States','government_usd_bn'],593.69791)
  self.assertTrue(pd.isna(summary.set_index('country').loc['Japan','charging_usd_bn']))
 def test_social_series_and_populations(self):
  d=functions()['read_social_evidence'](ROOT/'data/external/social/social_pest_observations.csv')
  self.assertEqual(len(d),42)
  self.assertEqual(set(d.geography),{'England','United States'})
  self.assertEqual(d.loc[d.geography.eq('England'),'year'].max(),2023)
  self.assertEqual(d.query("series_id=='US_EV_CONSIDER' and year==2026").value_pct.iloc[0],32)
if __name__=='__main__':unittest.main()
