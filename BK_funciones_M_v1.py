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
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import BayesianRidge

from sklearn.neighbors import KNeighborsRegressor
from sktime.forecasting.compose import make_reduction

# import xgboost as xgb
# from xgboost import XGBRegressor
# from lightgbm import LGBMRegressor

from joblib.externals.loky.process_executor import TerminatedWorkerError
from joblib import Parallel
from joblib import delayed


from warnings import filterwarnings
from warnings import simplefilter
from warnings import simplefilter
from sktime.exceptions import FitFailedWarning


## Entrenamiento Fase 1
def prono_st_entrenam_M_fase_01(forecaster, y_train, y_test, fh, sp, v_temporalidad, v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega, conn):
    print('---------------Inicia prono_st_entrenam_fase_01')
    print('---------------'+str(forecaster))
    """Entrena el modelo en una serie y guarda resultados en base de datos"""
    # silence warnings
    filterwarnings("ignore", module="sklearn")
    filterwarnings("ignore", module="statsmodels")
    filterwarnings("ignore", module="pandas")
    simplefilter("ignore", category=FitFailedWarning)
    simplefilter("ignore", category=FutureWarning)
    simplefilter("ignore", category=UserWarning)
    
    # check forecasting horizon
    assert len(fh) == len(y_test)
    # clone forecaster
    f = clone(forecaster)
    # fit
    f.fit(y_train)
    # predict
    y_pred = f.predict( fh )
    # print('----y_pred')
    # print(y_pred)
    
    df_res= y_pred.join(y_test, lsuffix='_pred', rsuffix='_test')
    v_t_fin= pd.Timestamp.now()
    duracion_min= (v_t_fin - v_t_ini).seconds/(60)
    print("-----df_res----")
    print( "len(df_res): " + str( len(df_res) ) )
    # print( df_res )
    # print( '----str( df_res.index )' )
    # print( str( df_res.index ) )
    # print( '----str( pd.to_datetime( str( df_res.index ) + -01, format= "%Y-%m-%d")' )
    # print( str( pd.to_datetime( str( df_res.index ) + '-01', format= "%Y-%m-%d") ) )
    
    # FECHA_EJECUCION | TEMPORALIDAD | MODELO | Y_PRED | REAL    
    df_res['ID_EJECUCION']= v_id_ejecucion
    df_res['FECHA_EJECUCION']= v_fecha_ejecucion
    df_res['ID_SPLIT']= v_id_split
    df_res['FECHA_INI']= pd.to_datetime( str( v_fecha_ini ) + '-01', format= "%Y-%m-%d").date()  # Aqui cambia vs semanal
    df_res['FECHA_FIN']= pd.to_datetime( str( v_fecha_fin ) + '-01', format= "%Y-%m-%d").date()  # Aqui cambia vs semanal
    df_res['ID_PRODUCTO']= v_producto
    df_res['ID_BODEGA']= v_bodega
    df_res['TEMPORALIDAD']= v_temporalidad
    df_res['MODELO']= v_modelo
    # df_res['FECHA_PRED'] = pd.to_datetime( str( df_res.index ) + '-01', format= "%Y-%m-%d").date()  # Aqui cambia vs semanal
    df_res['FECHA_PRED'] = df_res.index.to_timestamp().date  # Aqui cambia vs semanal
    df_res['TF_PRED'] = df_res.reset_index().index + 1
    df_res['DURACION_MIN'] = duracion_min
    qry= "DELETE FROM PL_ENTRENAM_FASE_01 WHERE id_ejecucion = '"+ str(v_id_ejecucion ) +"' "\
                            "and id_split = '"+ v_id_split +"' and TEMPORALIDAD = '"+ v_temporalidad + \
                            "' and MODELO = '"+ v_modelo + "' " \
                            "and id_producto = '"+ str(v_producto) +"' and id_bodega = '"+ str(v_bodega) + "'"
    # print("-------- qry delete ---")
    # print(qry)                            
    # conn.execute(qry)
    # conn.commit()
    # cursor = conn.cursor()
    # Insert Dataframe into SQL Server:
    #     for index, row in df_res.iterrows():
    #         cursor.execute("INSERT INTO PL_ENTRENAM_FASE_01 (id_ejecucion, fecha_ejecucion, id_split, fecha_ini, fecha_fin, id_producto, id_bodega, temporalidad, modelo, fecha_pred, tf_pred, y_pred, y_real) values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
    #                         v_id_ejecucion, row.FECHA_EJECUCION, v_id_split, v_fecha_ini, v_fecha_fin, v_producto, v_bodega,
    #                         row.TEMPORALIDAD, row.MODELO, row.FECHA_PRED, row.TF_PRED, row.cantidad_total_pred, row.cantidad_total_test)
    #         print("--------- qry Insert --------")
    #         print("INSERT INTO PL_ENTRENAM_FASE_01 (id_ejecucion, fecha_ejecucion, id_split, fecha_ini, fecha_fin, id_producto, id_bodega, temporalidad, modelo, fecha_pred, tf_pred, y_pred, y_real) values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
    #                         v_id_ejecucion, row.FECHA_EJECUCION, v_id_split, v_fecha_ini, v_fecha_fin, v_producto, v_bodega,
    #                         row.TEMPORALIDAD, row.MODELO, row.FECHA_PRED, row.TF_PRED, row.cantidad_total_pred, row.cantidad_total_test)

    #     conn.commit()
    #     cursor.close()
    print('---------------Fin prono_st_entrenam_fase_01')
    return df_res



## Entrenamiento Fase 2
def prono_st_entrenam_M_fase_02(forecaster, y_train, fh, v_temporalidad, v_modelo, v_id_ejecucion, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega):
    print('---------------Inicia prono_st_entrenam_fase_01')
    print('---------------'+str(forecaster))
    v_t_ini= pd.Timestamp.now()
    """Entrena el modelo en una serie y guarda resultados en base de datos"""
    # silence warnings
    filterwarnings("ignore", module="sklearn")
    filterwarnings("ignore", module="statsmodels")
    filterwarnings("ignore", module="pandas")
    simplefilter("ignore", category=FitFailedWarning)
    simplefilter("ignore", category=FutureWarning)
    simplefilter("ignore", category=UserWarning)
    
    # check forecasting horizon
    
    # clone forecaster
    f = clone(forecaster)
    # fit
    f.fit(y_train)
    # predict
    y_pred = f.predict( fh )
    # print('----y_pred')
    # print(y_pred)
    
    # df_res= y_pred.join(y_test, lsuffix='_pred', rsuffix='_test')
    df_res= pd.DataFrame(y_pred)
    v_t_fin= pd.Timestamp.now()
    duracion_min= (v_t_fin - v_t_ini).seconds/(60)
    print("-----df_res----")
    print( "len(df_res): " + str( len(df_res) ) )
    # print( df_res )
    # print( '----str( df_res.index )' )
    # print( str( df_res.index ) )
    # print( '----str( pd.to_datetime( str( df_res.index ) + -01, format= "%Y-%m-%d")' )
    # print( str( pd.to_datetime( str( df_res.index ) + '-01', format= "%Y-%m-%d") ) )
    
    # FECHA_EJECUCION | TEMPORALIDAD | MODELO | Y_PRED | REAL   
    df_res['ID_EJECUCION']= v_id_ejecucion
    df_res['FECHA_EJECUCION']= v_fecha_ejecucion
    # df_res['ID_SPLIT']= v_id_split
    df_res['FECHA_INI']= pd.to_datetime( str( v_fecha_ini ) + '-01', format= "%Y-%m-%d").date()  # Aqui cambia vs semanal
    df_res['FECHA_FIN']= pd.to_datetime( str( v_fecha_fin ) + '-01', format= "%Y-%m-%d").date()  # Aqui cambia vs semanal
    df_res['ID_PRODUCTO']= v_producto
    df_res['ID_BODEGA']= v_bodega
    df_res['TEMPORALIDAD']= v_temporalidad
    df_res['MODELO']= v_modelo
    # df_res['FECHA_PRED'] = pd.to_datetime( str( df_res.index ) + '-01', format= "%Y-%m-%d").date()  # Aqui cambia vs semanal
    df_res['FECHA_PRED'] = df_res.index.to_timestamp().date  # Aqui cambia vs semanal
    df_res['TF_PRED'] = df_res.reset_index().index + 1
    df_res['DURACION_MIN'] = duracion_min
    print('---------------Fin prono_st_entrenam_fase_01')
    return df_res



### Cabecera de funcion 
## Serie de tiempo con venta por bodegas y productos
## X a ser consideradas
## Temporalidad
## Nombre de columna con fecha
def loop_entrenamiento_M_fase_01(datos, forecasters, forecasters_multi, regressors, X_time, X_vta, var_fecha, var_datos, v_temporalidad, v_id_ejecucion, v_id_split, v_sp, N_JOBS, con_sod):
    # silence warnings
    filterwarnings("ignore", module="sklearn")
    filterwarnings("ignore", module="statsmodels")
    filterwarnings("ignore", module="pandas")
    simplefilter("ignore", category=FitFailedWarning)
    simplefilter("ignore", category=FutureWarning)
    simplefilter("ignore", category=UserWarning)
            
    v_fecha_ejecucion= pd.Timestamp.today().date() 
    
    if v_temporalidad== 'semanal':
        v_freq= 'W-MON'
    elif v_temporalidad== 'mensual':
        v_freq= 'MS'
    # full_index= pd.date_range(start= datos[ var_fecha].min(), end= datos[ var_fecha].max(), freq= v_freq )
    full_index= pd.date_range(start= datos[ var_fecha].min(), end= datos[ var_fecha].max(), freq= v_freq )
    print('--full_index')
    # print(full_index)
    df_lst_pro_bod = datos[["id_producto", "id_bodega"]].drop_duplicates()
    # pd.unique( st_plural[["id_producto", "id_bodega"]].values.ravel('K'))
    # df_lst_pro_bod
    #### for por serie
    lista_resultados=[]
    df_resultados= pd.DataFrame()
    # [{'cantidad_total_pred':, 'cantidad_total_test', 'ID_EJECUCION',
    #      'FECHA_EJECUCION', 'ID_SPLIT', 'FECHA_INI', 'FECHA_FIN', 'ID_PRODUCTO',
    #      'ID_BODEGA', 'TEMPORALIDAD', 'MODELO', 'FECHA_PRED', 'TF_PRED'}]]
    for id_pr, id_bod in zip( df_lst_pro_bod.id_producto, df_lst_pro_bod.id_bodega):
        print("------------********************-------------")
        print("id_pr: " + str(id_pr) + "id_bod: " + str(id_bod))
        #### Filtrar serie
        st_simple = datos.loc[  (datos['id_producto']== id_pr) &  
                                    (datos['id_bodega']== id_bod) , 
                                    [var_fecha, var_datos] ]
        print("-----st_simple----")
        print( "len(st_simple): " + str( len(st_simple) ) )
        if len(st_simple) < 30 : continue
        #### Crear serie 
        st_simple.set_index( var_fecha, inplace=True)
        # st_simple
        #### Crear indice
        new_index= full_index[ full_index >= st_simple.index.min()]
        print("-----new_index----")
        # print(new_index)
        #### Reindexar y completar con 0
        st_simple= st_simple.reindex(new_index, fill_value= 0)
        st_simple.index= st_simple.index.to_period('M')
        print("-----st_simple reindexado----")
        # print(st_simple)
        ### Modelamiento Generalidades
        #### Cortar en train y test
        # y_train, y_test, X_train, X_test = temporal_train_test_split(st_simple, X_mod, test_size= 2)
        y_train, y_test = temporal_train_test_split(st_simple, test_size= 4)
        # y_train= st_simple
        
        ## Horizonte de forecast
        fh = ForecastingHorizon(y_test.index, is_relative=False)
        # fh = ForecastingHorizon( [1,2,3,4], is_relative= True )
        # fh
        
        v_fecha_ini= y_train.index.min()
        v_fecha_fin= y_train.index.max()
        
        print('---------------Inicia Try')
        # prono_st_entrenam_fase_01(forecaster, y_train, y_test, fh, sp, v_temporalidad, v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega)
        # catch errors to continue with remaining models, even when some
        # models fail
        try:
            # iterate over individual series in data set
            results = Parallel(n_jobs=N_JOBS)(
                delayed(prono_st_entrenam_M_fase_01)(
                    forecaster,
                    y_train,
                    y_test,
                    fh,
                    4,
                    v_temporalidad,
                    name,#v_modelo,
                    v_id_ejecucion,
                    v_id_split,
                    v_fecha_ejecucion,
                    v_fecha_ini,
                    v_fecha_fin,
                    id_pr,
                    id_bod,
                    con_sod
                )
                for name, forecaster in forecasters.items()
            )
            lista_resultados.append(results)
        
        except (TerminatedWorkerError, KeyboardInterrupt, SystemExit):
            raise
        # catch all other exceptions and continue
        except Exception as e:
            print(
              f"{e}")
            continue
    print("Done.")
    return lista_resultados


def loop_entrenamiento_M_fase_02(datos, res_fase01, forecasters, regressors, var_fecha, var_datos, v_temporalidad, v_id_ejecucion, N_JOBS):
    # silence warnings
    filterwarnings("ignore", module="sklearn")
    filterwarnings("ignore", module="statsmodels")
    filterwarnings("ignore", module="pandas")
    simplefilter("ignore", category=FitFailedWarning)
    simplefilter("ignore", category=FutureWarning)
    simplefilter("ignore", category=UserWarning)
            
    v_fecha_ejecucion= pd.Timestamp.today().date() 
    
    if v_temporalidad== 'semanal':
        v_freq= 'W-MON'
    elif v_temporalidad== 'mensual':
        v_freq= 'MS'
    # full_index= pd.date_range(start= datos[ var_fecha].min(), end= datos[ var_fecha].max(), freq= v_freq )
    full_index= pd.date_range(start= datos[ var_fecha].min(), end= datos[ var_fecha].max(), freq= v_freq )
    print('--full_index')
    # print(full_index)
    df_lst_pro_bod = datos[["id_producto", "id_bodega"]].drop_duplicates()
    # pd.unique( st_plural[["id_producto", "id_bodega"]].values.ravel('K'))
    # df_lst_pro_bod
    #### for por serie
    lista_resultados=[]
    df_resultados= pd.DataFrame()
    # [{'cantidad_total_pred':, 'cantidad_total_test', 'ID_EJECUCION',
    #      'FECHA_EJECUCION', 'ID_SPLIT', 'FECHA_INI', 'FECHA_FIN', 'ID_PRODUCTO',
    #      'ID_BODEGA', 'TEMPORALIDAD', 'MODELO', 'FECHA_PRED', 'TF_PRED'}]]
    for id_pr, id_bod in zip( df_lst_pro_bod.id_producto, df_lst_pro_bod.id_bodega):
        print("------------********************-------------")
        print("id_pr: " + str(id_pr) + "id_bod: " + str(id_bod))
        #### Filtrar serie
        st_simple = datos.loc[  (datos['id_producto']== id_pr) &  
                                    (datos['id_bodega']== id_bod) , 
                                    [var_fecha, var_datos] ]
        print("-----st_simple----")
        print( "len(st_simple): " + str( len(st_simple) ) )
        if len(st_simple) < 24 : continue
        #### Crear serie 
        st_simple.set_index( var_fecha, inplace=True)
        # st_simple
        #### Crear indice
        new_index= full_index[ full_index >= st_simple.index.min()]
        print("-----new_index----")
        # print(new_index)
        #### Reindexar y completar con 0
        st_simple= st_simple.reindex(new_index, fill_value= 0)
        st_simple.index= st_simple.index.to_period('M')
        print("-----st_simple reindexado----")
        # print(st_simple)
        ### Modelamiento Generalidades
        #### Cortar en train y test
        # y_train, y_test, X_train, X_test = temporal_train_test_split(st_simple, X_mod, test_size= 2)
        # y_train, y_test = temporal_train_test_split(st_simple, test_size= 4)
        y_train= st_simple
        
        ## Horizonte de forecast
        # fh = ForecastingHorizon(y_test.index, is_relative=False)
        fh = ForecastingHorizon( [1,2,3,4], is_relative= True )
        # fh
        
        v_fecha_ini= y_train.index.min()
        v_fecha_fin= y_train.index.max()
        
        print('---------------Inicia Try')
        # def prono_st_entrenam_M_fase_02(forecaster, y_train, fh, v_temporalidad, v_modelo, v_id_ejecucion, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega):
        # catch errors to continue with remaining models, even when some
        # models fail
        try:
            # iterate over individual series in data set
            results = Parallel(n_jobs=N_JOBS)(
                delayed(prono_st_entrenam_M_fase_02)(
                    forecaster,
                    y_train,                    
                    fh,
                    v_temporalidad,
                    name,#v_modelo,
                    v_id_ejecucion,
                    v_fecha_ejecucion,
                    v_fecha_ini,
                    v_fecha_fin,
                    id_pr,
                    id_bod
                )
                for name, forecaster in forecasters.items()
            )
            lista_resultados.append(results)
        except (TerminatedWorkerError, KeyboardInterrupt, SystemExit):
            raise
        # catch all other exceptions and continue
        except Exception as e:
            print(
              f"{e}")
            continue
    print("Done.")
    return lista_resultados
