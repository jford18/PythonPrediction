
import os
import pandas as pd
import pickle
import numpy as np 
from datetime import datetime #Para crear fechas
from datetime import timedelta
import matplotlib.pyplot as plt
import seaborn as sns


## Modelos
from statsmodels.tsa.api import SimpleExpSmoothing
from statsmodels.tsa.api import Holt
from statsmodels.tsa.api import ExponentialSmoothing
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from sktime.forecasting.theta import ThetaForecaster
from sktime.transformations.series.impute import Imputer
from sklearn.preprocessing import MinMaxScaler

## Sktime
from sktime.utils.plotting import plot_series
from sktime.forecasting.model_selection import temporal_train_test_split
from sktime.forecasting.base import ForecastingHorizon
from sktime.performance_metrics.forecasting import mean_absolute_percentage_error
from sktime.performance_metrics.forecasting import mean_absolute_error
from sktime.forecasting.compose import ForecastingPipeline

from sktime.forecasting.statsforecast import StatsForecastAutoARIMA
from sktime.forecasting.ets import AutoETS
from sktime.forecasting.exp_smoothing import ExponentialSmoothing
from sktime.forecasting.arima import AutoARIMA
from sktime.forecasting.bats import BATS
from sktime.forecasting.tbats import TBATS
from sktime.forecasting.compose import EnsembleForecaster
# from sktime.forecasting.compose import RecursiveRegressionForecaster
from sktime.forecasting.compose import RecursiveTimeSeriesRegressionForecaster
from sktime.forecasting.compose import TransformedTargetForecaster
from sktime.forecasting.compose import make_reduction
from sktime.forecasting.model_selection import ForecastingGridSearchCV
from sktime.forecasting.model_selection import SingleWindowSplitter
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.theta import ThetaForecaster
from sktime.forecasting.trend import PolynomialTrendForecaster
from sktime.transformations.series.detrend import ConditionalDeseasonalizer
from sktime.transformations.series.detrend import Detrender
from sktime.transformations.series.detrend import Deseasonalizer
from sktime.transformations.series.boxcox import BoxCoxTransformer
from sktime.transformations.series.adapt import TabularToSeriesAdaptor

from sktime.utils.validation.forecasting import check_sp
from sktime.utils.validation.forecasting import check_y
from statsmodels.tsa.stattools import acf
from sklearn.base import clone

from sktime.forecasting.model_selection import ( ForecastingGridSearchCV, SlidingWindowSplitter)

from sklearn.neighbors import KNeighborsRegressor
from sktime.forecasting.compose import make_reduction

# import xgboost as xgb
# from xgboost import XGBRegressor
# from lightgbm import LGBMRegressor

from joblib.externals.loky.process_executor import TerminatedWorkerError
from joblib import Parallel
from joblib import delayed


def construct_sp_forecasters(sp):
    forecasters = {
        'AArima_SF_noPrep': StatsForecastAutoARIMA( sp=sp),     #, **kwargs) ,
        'ETS_noPrep': AutoETS(auto=True, sp=sp),     #, **kwargs)
        'ETS_NoSeas_noPrep': ExponentialSmoothing(trend="add", seasonal=None, sp=sp),
        'TBATS_noPrep': TBATS(sp=sp, use_trend=True, use_box_cox=False)
        }
    return forecasters

def construct_sp_forecasters_Multi(sp):
    forecasters = {
        'AArima_SF_Multi_noPrep': ForecastingPipeline(
            steps=[ ("imputer", Imputer(method="mean")),
                   ("minmaxscaler", TabularToSeriesAdaptor(MinMaxScaler())),
                   ("forecaster",  StatsForecastAutoARIMA() )] ),
        'ETS_Multi_noPrep': ForecastingPipeline(
            steps=[ ("imputer", Imputer(method="mean")),
                   ("minmaxscaler", TabularToSeriesAdaptor(MinMaxScaler())),
                   ("forecaster", AutoETS(auto=True) )] ),
        'ETS_noSeas_Multi_noPrep': ForecastingPipeline(
            steps=[ ("imputer", Imputer(method="mean")),
                   ("minmaxscaler", TabularToSeriesAdaptor(MinMaxScaler())),
                   ("forecaster", ExponentialSmoothing(trend="add", seasonal=None) )] ),
        'TBATS_Multi_noPrep': ForecastingPipeline(
            steps=[ ("imputer", Imputer(method="mean")),
                   ("minmaxscaler", TabularToSeriesAdaptor(MinMaxScaler())),
                   ("forecaster", BATS(use_trend=True, use_box_cox=False) )] ),
        }
    return forecasters
# def construct_sp_forecasters_Multi(sp):
#     forecasters = {
#         'AArima_SF_Multi_noPrep': ForecastingPipeline(
#             steps=[ ("imputer", Imputer(method="mean")),
#                    ("minmaxscaler", TabularToSeriesAdaptor(MinMaxScaler())),
#                    ("forecaster",  StatsForecastAutoARIMA(sp=sp) )] )
#         }
#     return forecasters

FORECASTERS = construct_sp_forecasters( 4)
FORECASTERS


FORECASTERS_MULT = construct_sp_forecasters_Multi(4)
FORECASTERS_MULT

FORECASTERS_MES = construct_sp_forecasters( 12 )
FORECASTERS_MES
