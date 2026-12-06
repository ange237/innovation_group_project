"""Hand-calculated checks for the Step 2 revision; no remote database."""
import ast
import hashlib
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]

def funcs():
    tree=ast.parse((ROOT/'src/landscape.py').read_text(encoding='utf-8'))
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {
        'subfield_growth_table','contextual_subfield_growth','actor_period_dynamics',
        'compute_specialization','recent_specialization','screen_players'}]
    ns=dict(np=np,pd=pd,stats=stats,PAST_PERIOD=(2013,2017),RECENT_PERIOD=(2018,2022),
            LAST_COMPLETE_YEAR=2022,YEAR_MIN=2000,STEP2_CONFIG={})
    exec(compile(tree,'landscape.py','exec'),ns)
    return ns

class RevisionTests(unittest.TestCase):
    def test_anna_bytes_unchanged(self):
        edited=(ROOT/'src/landscape.py').read_bytes()
        self.assertEqual(hashlib.sha256(edited.split(b'# STEP OWNERSHIP')[0]).hexdigest(), '1e40fff8e3879894a6e69f3c191cade7dd70c58c29db5ba4b6672737a1b8e87a')
    def test_relative_growth_uses_entire_sector(self):
        f=funcs()['contextual_subfield_growth']
        codes=pd.DataFrame({'docdb_family_id':range(6),'cpc_subgroup':['X']*6,
                            'earliest_filing_year':[2013,2014,2018,2019,2020,2021]})
        totals=pd.DataFrame({'year':[2013,2014,2018,2019], 'families':[5,5,20,20]})
        row=f(codes,totals,(2013,2017),(2018,2022),2).iloc[0]
        self.assertAlmostEqual(row['growth_%'],100)
        self.assertAlmostEqual(row['sector_growth_pct'],300)
        self.assertAlmostEqual(row['relative_growth_index'],0.5)
        self.assertAlmostEqual(row['share_change_pp'],-10)
        self.assertEqual(row['trajectory'],'slower_than_sector')
    def test_new_code_has_no_fabricated_rate(self):
        codes=pd.DataFrame({'docdb_family_id':[1],'cpc_subgroup':['X'],'earliest_filing_year':[2022]})
        totals=pd.DataFrame({'year':[2013,2022],'families':[10,20]})
        row=funcs()['contextual_subfield_growth'](codes,totals,(2013,2017),(2018,2022),2).iloc[0]
        self.assertTrue(np.isnan(row['relative_growth_index']))
        self.assertEqual(row['trajectory'],'new_observed_code')
    def test_unequal_periods_and_zero_base_actor(self):
        links=pd.DataFrame({'docdb_family_id':[1,2,3,4,5], 'clean_name':['A','A','A','B','B'],
                            'earliest_filing_year':[2013,2018,2019,2018,2019], 'fractional_credit':[1.]*5})
        out=funcs()['actor_period_dynamics'](links,(2013,2013),(2018,2019),2).set_index('clean_name')
        self.assertAlmostEqual(out.loc['A','growth_pct'],0)
        self.assertTrue(np.isnan(out.loc['B','growth_pct']))
        self.assertEqual(out.loc['B','entry_status'],'first_observed_in_recent_period')
        self.assertEqual(out.loc['A','recent_active_years'],2)
    def test_rta_coverage_and_unowned_sector_families(self):
        names=pd.DataFrame({'docdb_family_id':[1,2], 'clean_name':['A','A'],
                            'earliest_filing_year':[2022,2022]})
        codes=pd.DataFrame({'docdb_family_id':[1,3], 'cpc_subgroup':['X','Y'],
                            'earliest_filing_year':[2022,2022]})
        row=funcs()['recent_specialization'](names,codes,(2018,2022)).iloc[0]
        self.assertAlmostEqual(row.RTA,2)
        self.assertAlmostEqual(row.coded_coverage_pct,50)
    def test_empty_rta_keeps_schema(self):
        names=pd.DataFrame(columns=['docdb_family_id','clean_name','earliest_filing_year'])
        codes=pd.DataFrame(columns=['docdb_family_id','cpc_subgroup','earliest_filing_year'])
        out=funcs()['recent_specialization'](names,codes,(2018,2022))
        self.assertIn('coded_coverage_pct',out.columns)

    def test_screen_two_lists_and_the_client(self):
        tree=ast.parse((ROOT/'src/landscape.py').read_text(encoding='utf-8'))
        tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {
            'company_type_flags','screen_players','screening_sensitivity'}]
        cfg={'min_recent_active_years':2,'min_screen_recent_families':2,'screen_top_n':2,
             'screen_min_window_families':2}
        ns=dict(np=np,pd=pd,PAST_PERIOD=(2013,2017),RECENT_PERIOD=(2018,2022),SCREEN_WINDOW=(2012,2019),
                CLIENT='CLIENT',STEP2_CONFIG=cfg)
        exec(compile(tree,'landscape.py','exec'),ns)
        names=['CLIENT','BIG','MID','SMALL','RISER','UNI']
        dynamics=pd.DataFrame({'clean_name':names,'families_recent':[9,9,9,9,9,9],'recent_active_years':[5]*6,
                               'latest_three_year_families':[3]*6,'fractional_credits_recent':[9.]*6,
                               'share_change_pp':[2.,-1.,0.5,0.2,1.5,3.]})
        meta=pd.DataFrame({'applicant':names,'psn_sector':['COMPANY']*5+['UNIVERSITY']})
        rta=pd.DataFrame({'clean_name':['MID','SMALL','RISER','UNI','CLIENT'],'cpc_subgroup':['X']*5,
                          'sufficient_base':[True]*5,'RTA':[2.]*5})
        growth=pd.DataFrame({'cpc_subgroup':['X'],'trajectory':['faster_than_sector']})
        # families in the 2012-2019 window: CLIENT 9, BIG 8, MID 5, SMALL 2, RISER 1, UNI 7
        rows=[(n,i) for n,k in [('CLIENT',9),('BIG',8),('MID',5),('SMALL',2),('RISER',1),('UNI',7)] for i in range(k)]
        apps=pd.DataFrame({'docdb_family_id':range(len(rows)),'clean_name':[r[0] for r in rows],
                           'earliest_filing_year':[2015]*len(rows)})
        cpc=pd.DataFrame(columns=['docdb_family_id','cpc_subgroup','earliest_filing_year'])
        out=ns['screen_players'](dynamics,rta,growth,apps,cpc,meta).set_index('clean_name')
        self.assertTrue(out.loc['BIG','in_present_list'] and out.loc['MID','in_present_list'])
        self.assertFalse(out.loc['SMALL','in_present_list'])          # 3rd by window families, list of 2
        self.assertTrue(np.isnan(out.loc['RISER','rank_present_weight']))   # below the minimum portfolio
        self.assertEqual(out.loc['RISER','rank_emerging'],1)          # UNI gains more but is not a company
        self.assertEqual(out.loc['MID','rank_emerging'],2)
        self.assertFalse(out.loc['BIG','in_emerging_list'])           # losing share
        self.assertTrue(out.loc['CLIENT','screening_reason'].startswith('client'))   # takes no place on a list
        self.assertTrue(np.isnan(out.loc['CLIENT','rank_present_weight']))
        self.assertEqual(set(out.index[out.selected_for_step3_review]),{'CLIENT','BIG','MID','RISER'})
        sens=ns['screening_sensitivity'](out.reset_index(),[1,2,3]).set_index('clean_name')
        self.assertEqual(sens.loc['SMALL','first_scored_at'],3)
        self.assertEqual(sens.loc['BIG','first_scored_at'],1)

if __name__=='__main__': unittest.main()
