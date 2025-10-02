#!/usr/bin/env python3 -u

__author__ = ["Nestor Montano - Masapp"]

import os
import pandas as pd
import pickle
import numpy as np 
from datetime import datetime #Para crear fechas
from datetime import timedelta
import matplotlib.pyplot as plt
import seaborn as sns
import pyodbc
import pymssql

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
from sklearn.base import clone

from sktime.utils.validation.forecasting import check_sp
from sktime.utils.validation.forecasting import check_y
from statsmodels.tsa.stattools import acf
from sklearn.base import clone

from sktime.forecasting.model_selection import ( ForecastingGridSearchCV, SlidingWindowSplitter)
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import BayesianRidge

from sklearn.neighbors import KNeighborsRegressor
from sktime.forecasting.compose import make_reduction

from sktime.exceptions import FitFailedWarning
# import xgboost as xgb
# from xgboost import XGBRegressor
# from lightgbm import LGBMRegressor

from joblib.externals.loky.process_executor import TerminatedWorkerError
from joblib import Parallel
from joblib import delayed


from warnings import filterwarnings
from warnings import simplefilter
from warnings import simplefilter


from funciones_v1 import make_pipeline, deseasonalise, seasonality_test_R
from funciones_M_v1 import prono_st_entrenam_M_fase_01
from funciones_M_v1 import prono_st_entrenam_M_fase_02
# from funciones_M_v1 import prono_st_entrenam_Multi_fase_01
# from funciones_M_v1 import prono_ml_entrenam_fase_01
from funciones_M_v1 import loop_entrenamiento_M_fase_01
from funciones_M_v1 import loop_entrenamiento_M_fase_02


from forecasters_v0 import FORECASTERS
from forecasters_v0 import FORECASTERS_MULT
from forecasters_v0 import FORECASTERS_MES

def main():
    filterwarnings("ignore", module="sklearn")
    filterwarnings("ignore", module="statsmodels")
    filterwarnings("ignore", module="pandas")
    simplefilter("ignore", category=FitFailedWarning)
    simplefilter("ignore", category=FutureWarning)
    simplefilter("ignore", category=UserWarning)
    
    conn = pymssql.connect(
                         server = 'SRV-SANTA-CRUZ\SQLSERVER2017',
                         user = 'apl_modelo',
                         password = 'masapp_1234',
                         database = 'Negfar')
    # conn.close()
                      
    query= '''
          SELECT  id_producto, d.id_bodega, num_fraccion, 
                  year(FECHA) anio , month(FECHA) mes,  
                  SUM(cantidad_unid) cantidad_unid, 
                  SUM(cantidad_frac) cantidad_frac, count(1) lineas
          FROM    FACT_VENTA_DETALLE D 
                  LEFT  JOIN FACT_VENTA_CABECERA C 
                        ON   C.id_venta_cab = D.id_venta_cab 
          WHERE   d.fecha between DATEFROMPARTS (2019, 1, 1) and DATEFROMPARTS (2022, 7, 31)
                  and d.id_bodega in (28, 91, 31, 23, 9)
                  /*
                  and d.id_producto in (select B.id_producto
                                      from    (
                                              SELECT  top 500 d.id_producto, p.nombre, SUM(subtotal) sub
                                              FROM    FACT_VENTA_DETALLE D 
                                                      LEFT  JOIN FACT_VENTA_CABECERA C 
                                                            ON   C.id_venta_cab = D.id_venta_cab 
                                                      LEFT JOIN DIM_PRODUCTO P
                                                           on   p.id_producto = d.id_producto
                                              WHERE   d.fecha between DATEFROMPARTS (2019, 1, 1) and DATEFROMPARTS (2022, 7, 31)
                                                      and d.id_bodega in (28, 4, 18, 33, 26)
                                              GROUP BY d.ID_PRODUCTO, p.nombre
                                              order by sum(subtotal) desc ) B
                                              )
                    */
          GROUP BY id_producto, d.id_bodega, num_fraccion, year(FECHA), month(FECHA) 
          '''
    st_plural_M= pd.read_sql(query, conn)
    st_plural_M

    # rename all column names
    # st_plural.columns = ['id_semana', 'dia_ini', 'id_producto', 'id_bodega', 'week_ini', 'week_fin', 'cantidad_total' ]
    # st_plural['week_ini' ] = pd.to_datetime( st_plural['week_ini'].dt.date)
    st_plural_M['cantidad_total']= st_plural_M['cantidad_unid'] * st_plural_M['num_fraccion'] + st_plural_M['cantidad_frac']

    print( st_plural_M.groupby(['id_producto', 'id_bodega']).count() )

    # st_plural_M.info()
    st_plural_M['anio']= st_plural_M['anio'].astype('int')
    st_plural_M['mes'] = st_plural_M['mes'].astype('int')
    # st_plural_M.info()
    st_plural_M['periodo'] = st_plural_M.apply(lambda x: datetime(x['anio'], x['mes'], 1) , axis=1)
    # vta.set_index('periodo', inplace=True)
    # st_plural_M

    # full_index= pd.date_range(start= st_plural.week_ini.min(), end= st_plural.week_ini.max() + timedelta(50), freq= 'W-TUE')
    # full_index= pd.date_range(start= st_plural.week_ini.min(), end= st_plural.week_ini.max() + timedelta(50), freq= 'W-SAT')
    # full_index

    #### Crear X_time para forecast con variables eX_timeógenas
    ##### Variables generales de fecha
    # X_time va a ser si es inicio de mes, si es quincena y la semana del mes
    # X_time= pd.DataFrame({'week_ini': full_index})
    # X_time['week_sunday']= X_time['week_ini'] +  timedelta(days=6)
    # # X_time['EndMonth']= X_time['week_ini'] + pd.tseries.offsets.MonthEnd(1)
    # X_time['quincena']= X_time.apply(lambda row: 1 if (row.week_ini.day <= 15 and row.week_sunday.day >= 15) else 0  , axis=1)
    # X_time['fin_mes']= X_time.apply(lambda row: 1 if (row.week_ini.month != row.week_sunday.month) else 0  , axis=1)
    # X_time['dias_1ro']= X_time.week_ini.dt.day # Dias desde el 1ro del mes<
    # X_time['dias_15']=  X_time.apply(lambda row: (row.week_ini.day - 15) if (row.week_ini.day > 15 ) else 0  , axis=1)  # Dias desde el 15 del mes<
    # X_time.set_index('week_ini', inplace=True)
    # del X_time['week_sunday']
    # X_time

    N_JOBS= 3

    print( "Inicio:" + str(pd.Timestamp.now() ) )

    # res= loop_Prueba_Paral( st_plural, FORECASTERS, FORECASTERS_MULT, ML_REGRESSORS, X_time, pd.DataFrame(), 'week_ini', \
    #                               'cantidad_total', 'semanal', '2022_07_14_pr_v1', 'sp_01', 4, N_JOBS, "con_sod")
    # def loop_entrenamiento_M_fase02(datos, res_fase01, forecasters, regressors, var_fecha, var_datos, v_temporalidad, v_id_ejecucion):
    res= loop_entrenamiento_M_fase_02( st_plural_M, "res_fase01", FORECASTERS_MES, "NA", \
                                       'periodo', 'cantidad_total', 'mensual', '2022_08_07_M_v1', N_JOBS )

    print( "Fin:" + str(pd.Timestamp.now() ) )
    print( "Cantidad de dfs en res: " + str(len(res)))
    
    print("--------- pickle res --------")
    # save results
    with open('entre_f02_2022_08_07_M_v1_res.pickle', 'wb') as handle:
      pickle.dump(res, handle, protocol=pickle.HIGHEST_PROTOCOL)
    
    df_res= pd.DataFrame()
    for lst in res:
        df_res= pd.concat([df_res, pd.concat( lst )])
    df_res.info()
    df_res
   
    print("--------- pickle df_res --------")
    # save results
    with open('entre_f02_2022_08_07_M_v1_dfres.pickle', 'wb') as handle:
      pickle.dump(df_res, handle, protocol=pickle.HIGHEST_PROTOCOL)
    
    
    
    # print("--------- qry Delete --------")
    # qry= "DELETE FROM PL_ENTRENAM_FASE_01 WHERE id_ejecucion = '"+ str(v_id_ejecucion ) +"' "\
    #                     "and id_split = '"+ v_id_split +"' and TEMPORALIDAD = '"+ v_temporalidad + "' " 
    # print(qry)                            
    # con_sod.execute(qry)
    # con_sod.commit()
        
    print("--------- qry Insert --------")
    cursor = conn.cursor()
    # Insert Dataframe into SQL Server:
    for index, row in df_res.iterrows():
        cursor.execute("INSERT INTO PL_ENTRENAM_FASE_02 values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (row.ID_EJECUCION, row.FECHA_EJECUCION, row.FECHA_INI, row.FECHA_FIN, row.ID_PRODUCTO, row.ID_BODEGA,
                    row.TEMPORALIDAD, row.MODELO, row.FECHA_PRED, row.TF_PRED, row.cantidad_total, row.DURACION_MIN) )
        # cursor.execute("INSERT INTO PL_ENTRENAM_FASE_01 (id_ejecucion, fecha_ejecucion, id_split, fecha_ini, fecha_fin, id_producto, id_bodega, temporalidad, modelo, fecha_pred, tf_pred, y_pred, y_real) values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        #                 (row.ID_EJECUCION, row.FECHA_EJECUCION, row.ID_SPLIT, row.FECHA_INI, row.FECHA_FIN, row.ID_PRODUCTO, row.ID_BODEGA,
        #                 row.TEMPORALIDAD, row.MODELO, row.FECHA_PRED, row.TF_PRED, row.cantidad_total_pred, row.cantidad_total_test) )
        # print("--------- qry Insert --------")
        # print("INSERT INTO PL_ENTRENAM_FASE_01 (id_ejecucion, fecha_ejecucion, id_split, fecha_ini, fecha_fin, id_producto, id_bodega, temporalidad, modelo, fecha_pred, tf_pred, y_pred, y_real) values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        #                 row.ID_EJECUCION, row.FECHA_EJECUCION, row.ID_SPLIT, row.FECHA_INI, row.FECHA_FIN, row.ID_PRODUCTO, row.ID_BODEGA,
        #                 row.TEMPORALIDAD, row.MODELO, row.FECHA_PRED, row.TF_PRED, row.cantidad_total_pred, row.cantidad_total_test)
    
    cursor.close()
    conn.commit()
    


    # print( "Inicio:" + str(pd.Timestamp.now() ) )
    #
    # res= loop_entrenamiento_fase_01( st_plural, FORECASTERS, FORECASTERS_MULT, ML_REGRESSORS, X_time, pd.DataFrame(), 'week_ini', \
    #                           'cantidad_total', 'semanal', '2022_07_12_v1', 'sp_01', 4, N_JOBS, con_sod)
    print( "Fin:" + str(pd.Timestamp.now() ) )
    print("Done.")
    return res


if __name__ == "__main__":
    main()



# 
# ## Borrar pruebas
# id_pr: 43105  id_bod: CG005
# 
# st_plural.loc[ (st_plural.id_producto==43105) & (st_plural.id_bodega == 'CG005')]
