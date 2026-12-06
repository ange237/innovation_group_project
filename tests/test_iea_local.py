"""IEA aggregation checks use the supplied workbook and avoid PDF/network access."""
import ast
from pathlib import Path
import unittest
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def functions():
    tree=ast.parse((ROOT/'src/landscape.py').read_text(encoding='utf-8'))
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'iea_read_workbook','iea_country_panel'}]
    ns=dict(pd=pd,np=np)
    exec(compile(tree,'landscape.py','exec'),ns)
    return ns
class IEADataTests(unittest.TestCase):
    def test_world_2025_uses_ev_total_once_and_disjoint_chargers(self):
        f=functions();data,meta=f['iea_read_workbook'](ROOT/'data/external/EV data by country 2026.xlsx')
        panel=f['iea_country_panel'](data).set_index(['region_country','year'])
        row=panel.loc[('World',2025)]
        self.assertEqual(row.car_sales,21000000)
        self.assertEqual(row.public_charging_points,6970000)
        self.assertAlmostEqual(row.fast_ultrafast_share_pct,100*2670000/6970000)
        self.assertEqual(row.ldvs_per_public_point,11)
        self.assertEqual(meta['duplicate_rows_removed'],15)
    def test_projection_never_enters_historical_panel(self):
        f=functions();data,_=f['iea_read_workbook'](ROOT/'data/external/EV data by country 2026.xlsx')
        panel=f['iea_country_panel'](data)
        self.assertLessEqual(panel.year.max(),2025)
        self.assertFalse(panel.duplicated(['region_country','year']).any())
    def test_missing_component_is_not_zero(self):
        columns=['region_country','category','parameter','mode','powertrain','year','unit','value','Aggregate group']
        rows=[['X','Historical','EV charging points','EVSE','Publicly available slow',2025,'charging points',10,'Other']]
        row=functions()['iea_country_panel'](pd.DataFrame(rows,columns=columns)).iloc[0]
        self.assertTrue(pd.isna(row.public_charging_points))
        self.assertTrue(pd.isna(row.fast_ultrafast_share_pct))
if __name__=='__main__':unittest.main()
