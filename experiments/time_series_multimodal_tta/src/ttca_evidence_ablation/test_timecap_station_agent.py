"""Regression checks for the station endpoint and sample-level fallback."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ablation_stats import sha,write
from timecap_agent_station_fusion import TARGET
from timecap_station_agent import station_decision


class StationTests(unittest.TestCase):
    def test_contract_does_not_query_sources(self):
        dates=pd.date_range('2024-10-01',periods=2)
        with patch('timecap_station_agent.forecasts') as lookup:
            r=station_decision('weather_ny',dates,'KLGA','city rain',lambda pos:np.array([1,0])[pos],'/unused')
            lookup.assert_not_called()
        np.testing.assert_array_equal(r['prediction'],[1,0])
        self.assertFalse(r['used_station_head'].any())

    def test_missing_forecast_calls_original_once_for_missing_row(self):
        dates=pd.date_range('2024-10-01',periods=2)
        model=dict(mean=[0]*12,scale=[1]*12,coef=[0]*12,bias=-1.)
        policy=dict(task='weather_ny',station='KLGA',target=TARGET,chosen='forecast',
                    models=dict(forecast=[model]*3),cuts=dict(forecast=.5))
        g=np.zeros((2,12));g[1]=np.nan
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);p=folder/'models/weather_ny.json'
            write(p,policy);write(folder/'fit_lock.json',dict(models={'weather_ny':sha(p)}))
            calls=[]
            def fallback(pos):
                calls.extend(pos)
                return np.ones(len(pos),int)
            with patch('timecap_station_agent.forecasts',return_value=(g,np.zeros((2,4,6)))):
                r=station_decision('weather_ny',dates,'KLGA',TARGET,fallback,folder,folder)
        self.assertEqual(calls,[1])
        np.testing.assert_array_equal(r['prediction'],[0,1])
        self.assertEqual(r['issue'][0],np.datetime64('2024-09-30T12:00:00'))
        self.assertTrue(np.isnat(r['issue'][1]))


if __name__=='__main__':unittest.main()
