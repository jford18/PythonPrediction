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


from sklearn.neighbors import KNeighborsRegressor
from sktime.forecasting.compose import make_reduction



from joblib.externals.loky.process_executor import TerminatedWorkerError
from joblib import Parallel
from joblib import delayed


from warnings import filterwarnings
from warnings import simplefilter
from warnings import simplefilter
from sktime.exceptions import FitFailedWarning


def seasonality_test_R(y, sp):
    y = check_y(y)
    y = np.asarray(y)
    n_timepoints = len(y)
    sp = check_sp(sp)
    if sp == 1:
        return False
    if n_timepoints < 3 * sp:
        warn(
            "Did not perform seasonality test, as `y`` is too short for the "
            "given `sp`, returned: False")
        return False
    else:
        coefs = acf(y, nlags=sp, fft=False)  # acf coefficients
        coef = coefs[sp]  # coefficient to check
        tcrit = 1.645  # 90% confidence level
        limits = tcrit / np.sqrt(n_timepoints) * np.sqrt(
            np.cumsum(np.append(1, 2 * coefs[1:] ** 2)))
        limit = limits[sp - 1]  #  zero-based indexing
        return np.abs(coef) > limit


def make_pipeline(*estimators):
    """Helper function to make pipeline"""
    steps = [(estimator.__class__.__name__, estimator) for estimator in
             estimators]
    return TransformedTargetForecaster(steps)
    

def deseasonalise(forecaster, seasonality_test=seasonality_test_R, **kwargs):
    return make_pipeline(
        ConditionalDeseasonalizer(seasonality_test, **kwargs),
        forecaster
    )
    

## Entrenamiento Fase 1
def prono_st_entrenam_fase_01(forecaster, y_train, y_test, fh, sp, v_temporalidad, v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega):
    
    print('---------------Inicia prono_st_entrenam_fase_01')
    print('---------------'+str(forecaster))
    """Entrena el modelo en una serie y guarda resultados en base de datos"""
    # silence warnings
    filterwarnings("ignore", module="sklearn")
    filterwarnings("ignore", module="statsmodels")
    filterwarnings("ignore", module="pandas")
    filterwarnings("ignore", module="xgboost")
    filterwarnings("ignore", module="lightgbm")
    simplefilter("ignore", category=FitFailedWarning)
    simplefilter("ignore", category=FutureWarning)
    simplefilter("ignore", category=UserWarning)
    # check forecasting horizon
    v_t_ini= pd.Timestamp.now()#Hora inicial
    
    assert len(fh) == len(y_test)
    # clone forecaster
    f = clone(forecaster)
    # fit
    f.fit(y_train)
    # predict
    y_pred = f.predict( fh )
    print('----y_pred')
    # print(y_pred)
    df_res= y_pred.join(y_test, lsuffix='_pred', rsuffix='_test')
    
    v_t_fin= pd.Timestamp.now() #hora final
    duracion_min= (v_t_fin - v_t_ini).seconds/(60) #duracio
    
    # FECHA_EJECUCION | TEMPORALIDAD | MODELO | Y_PRED | REAL    
    df_res['ID_EJECUCION']= v_id_ejecucion
    df_res['FECHA_EJECUCION']= v_fecha_ejecucion
    df_res['ID_SPLIT']= v_id_split
    df_res['FECHA_INI']= v_fecha_ini
    df_res['FECHA_FIN']= v_fecha_fin
    df_res['ID_PRODUCTO']= v_producto
    df_res['ID_BODEGA']= v_bodega
    df_res['TEMPORALIDAD']= v_temporalidad
    df_res['MODELO']= v_modelo
    df_res['FECHA_PRED'] = df_res.index
    df_res['TF_PRED'] = df_res.reset_index().index + 1
    df_res['DURACION_MIN'] = duracion_min
    qry= "DELETE FROM PL_ENTRENAM_FASE_01 WHERE id_ejecucion = '"+ str(v_id_ejecucion ) +"' "\
                            "and id_split = '"+ v_id_split +"' and TEMPORALIDAD = '"+ v_temporalidad + \
                            "' and MODELO = '"+ v_modelo + "' " \
                            "and id_producto = '"+ str(v_producto) +"' and id_bodega = '"+ str(v_bodega) + "'"
    print("-------- qry delete ---")
    # print(qry)                            
    # conn.execute(qry)
    # conn.commit()
    # cursor = conn.cursor()
    # # Insert Dataframe into SQL Server:
    # for index, row in df_res.iterrows():
    #     cursor.execute("INSERT INTO PL_ENTRENAM_FASE_01 (id_ejecucion, fecha_ejecucion, id_split, fecha_ini, fecha_fin, id_producto, id_bodega, temporalidad, modelo, fecha_pred, tf_pred, y_pred, y_real) values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
    #                     v_id_ejecucion, row.FECHA_EJECUCION, v_id_split, v_fecha_ini, v_fecha_fin, v_producto, v_bodega,
    #                     row.TEMPORALIDAD, row.MODELO, row.FECHA_PRED, row.TF_PRED, row.cantidad_total_pred, row.cantidad_total_test)
    #     print("--------- qry Insert --------")
    #     print("INSERT INTO PL_ENTRENAM_FASE_01 (id_ejecucion, fecha_ejecucion, id_split, fecha_ini, fecha_fin, id_producto, id_bodega, temporalidad, modelo, fecha_pred, tf_pred, y_pred, y_real) values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
    #                     v_id_ejecucion, row.FECHA_EJECUCION, v_id_split, v_fecha_ini, v_fecha_fin, v_producto, v_bodega,
    #                     row.TEMPORALIDAD, row.MODELO, row.FECHA_PRED, row.TF_PRED, row.cantidad_total_pred, row.cantidad_total_test)
    # 
    # conn.commit()
    # cursor.close()
    print('---------------Fin prono_st_entrenam_fase_01')
    return df_res
    
    
    
def prono_st_entrenam_Multi_fase_01(forecaster, y_train, y_test, X_train, X_test, fh, sp, v_temporalidad, 
                                    v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega):
    print('---------------Inicia prono_st_entrenam_Multi_fase_01')
    print('---------------'+str(forecaster))
    """Entrena el modelo en una serie y guarda resultados en base de datos"""
    # silence warnings
    filterwarnings("ignore", module="sklearn")
    filterwarnings("ignore", module="statsmodels")
    filterwarnings("ignore", module="pandas")
    filterwarnings("ignore", module="xgboost")
    filterwarnings("ignore", module="lightgbm")
    simplefilter("ignore", category=FitFailedWarning)
    simplefilter("ignore", category=FutureWarning)
    simplefilter("ignore", category=UserWarning)
    
    v_t_ini= pd.Timestamp.now()#Hora inicial
    
    print("--------- NEW ------------")
    print("--------------------------")
    print("v_temporalidad " + v_temporalidad + "v_modelo " + v_modelo + "v_id_ejecucion " + v_id_ejecucion + "v_id_split " + v_id_split)
    print( "v_producto " + str(v_producto) + "v_bodega " + str(v_bodega))
    print( str(forecaster) )
    # check forecasting horizon
    assert len(fh) == len(y_test)
    print("len(fh) == len(y_test)" +  str(len(fh) == len(y_test)))
    print("len(y_train)" +  str( len(y_train)))
    # clone forecaster
    f = clone(forecaster)
    # fit
    f.fit(y_train, X_train)
    # predict
    y_pred = f.predict(fh=fh, X=X_test)
    # print('----y_pred')
    # print(y_pred)
    df_res= y_pred.join(y_test, lsuffix='_pred', rsuffix='_test')
    print("-----df_res----")
    v_t_fin= pd.Timestamp.now() #hora final
    duracion_min= (v_t_fin - v_t_ini).seconds/(60) #duracio
    
    print( "len(df_res): " + str( len(df_res) ) )
    # FECHA_EJECUCION | TEMPORALIDAD | MODELO | Y_PRED | REAL    
    df_res['ID_EJECUCION']= v_id_ejecucion
    df_res['FECHA_EJECUCION']= v_fecha_ejecucion
    df_res['ID_SPLIT']= v_id_split
    df_res['FECHA_INI']= v_fecha_ini
    df_res['FECHA_FIN']= v_fecha_fin
    df_res['ID_PRODUCTO']= v_producto
    df_res['ID_BODEGA']= v_bodega
    df_res['TEMPORALIDAD']= v_temporalidad
    df_res['MODELO']= v_modelo
    df_res['FECHA_PRED'] = df_res.index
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
    # # Insert Dataframe into SQL Server:
    # for index, row in df_res.iterrows():
    #     cursor.execute("INSERT INTO PL_ENTRENAM_FASE_01 (id_ejecucion, fecha_ejecucion, id_split, fecha_ini, fecha_fin, id_producto, id_bodega, temporalidad, modelo, fecha_pred, tf_pred, y_pred, y_real) values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
    #                     v_id_ejecucion, row.FECHA_EJECUCION, v_id_split, v_fecha_ini, v_fecha_fin, v_producto, v_bodega,
    #                     row.TEMPORALIDAD, row.MODELO, row.FECHA_PRED, row.TF_PRED, row.cantidad_total_pred, row.cantidad_total_test)
    #     print("--------- qry Insert --------")
    #     print("INSERT INTO PL_ENTRENAM_FASE_01 (id_ejecucion, fecha_ejecucion, id_split, fecha_ini, fecha_fin, id_producto, id_bodega, temporalidad, modelo, fecha_pred, tf_pred, y_pred, y_real) values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
    #                     v_id_ejecucion, row.FECHA_EJECUCION, v_id_split, v_fecha_ini, v_fecha_fin, v_producto, v_bodega,
    #                     row.TEMPORALIDAD, row.MODELO, row.FECHA_PRED, row.TF_PRED, row.cantidad_total_pred, row.cantidad_total_test)
    # 
    # conn.commit()
    # cursor.close()
    print('---------------Fin prono_st_entrenam_Multi_fase_01')
    return df_res
    

    
    ## Entrenamiento Fase 1
def prono_st_entrenam_fase_02(forecaster, y_train, fh,  v_temporalidad, v_modelo, v_id_ejecucion, 
                              v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega):
    
    print('---------------Inicia prono_st_entrenam_fase_02')
    print('---------------'+str(forecaster))
    """Entrena el modelo en una serie y guarda resultados en base de datos"""
    # silence warnings
    filterwarnings("ignore", module="sklearn")
    filterwarnings("ignore", module="statsmodels")
    filterwarnings("ignore", module="pandas")
    simplefilter("ignore", category=FitFailedWarning)
    simplefilter("ignore", category=FutureWarning)
    simplefilter("ignore", category=UserWarning)
    v_t_ini= pd.Timestamp.now()
    
    # clone forecaster
    f = clone(forecaster)
    # fit
    f.fit(y_train)
    # predict
    y_pred = f.predict( fh )
    print('----y_pred')
    # print(y_pred)
    # df_res= y_pred.join(y_test, lsuffix='_pred', rsuffix='_test')
    df_res= pd.DataFrame(y_pred)
    print( "---len(df_res): " + str( len(df_res) ) )
    v_t_fin= pd.Timestamp.now()
    duracion_min= (v_t_fin - v_t_ini).seconds/(60)
    df_res['ID_EJECUCION']= v_id_ejecucion
    df_res['FECHA_EJECUCION']= v_fecha_ejecucion
    # df_res['ID_SPLIT']= v_id_split
    df_res['FECHA_INI']= v_fecha_ini
    df_res['FECHA_FIN']= v_fecha_fin
    df_res['ID_PRODUCTO']= v_producto
    df_res['ID_BODEGA']= v_bodega
    df_res['TEMPORALIDAD']= v_temporalidad
    df_res['MODELO']= v_modelo
    df_res['FECHA_PRED'] = df_res.index
    df_res['TF_PRED'] = df_res.reset_index().index + 1
    df_res['DURACION_MIN'] = duracion_min
    print('---------------Fin prono_st_entrenam_fase_01')
    return df_res
    
    
    
def prono_st_entrenam_Multi_fase_02(forecaster, y_train, X_train, X_test, fh, v_temporalidad, 
                                    v_modelo, v_id_ejecucion, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega):
    print('---------------Inicia prono_st_entrenam_Multi_fase_01')
    print('---------------'+str(forecaster))
    """Entrena el modelo en una serie y guarda resultados en base de datos"""
    # silence warnings
    filterwarnings("ignore", module="sklearn")
    filterwarnings("ignore", module="statsmodels")
    filterwarnings("ignore", module="pandas")
    simplefilter("ignore", category=FitFailedWarning)
    simplefilter("ignore", category=FutureWarning)
    simplefilter("ignore", category=UserWarning)
    
    v_t_ini= pd.Timestamp.now()#Hora inicial

    # print("v_temporalidad " + v_temporalidad + "v_modelo " + v_modelo + "v_id_ejecucion " + v_id_ejecucion + "v_id_split " + v_id_split)
    # print( "v_producto " + str(v_producto) + "v_bodega " + str(v_bodega))
    # print( str(forecaster) )

    # clone forecaster
    f = clone(forecaster)
    # fit
    f.fit(y_train, X_train)
    # predict
    y_pred = f.predict(fh=fh, X=X_test)
    # print('----y_pred')
    # print(y_pred)
    # df_res= y_pred.join(y_test, lsuffix='_pred', rsuffix='_test')
    df_res= pd.DataFrame(y_pred)
    print( "---len(df_res): " + str( len(df_res) ) )
    v_t_fin= pd.Timestamp.now() #hora final
    duracion_min= (v_t_fin - v_t_ini).seconds/(60) #duracion
    df_res['ID_EJECUCION']= v_id_ejecucion
    df_res['FECHA_EJECUCION']= v_fecha_ejecucion
    # df_res['ID_SPLIT']= v_id_split
    df_res['FECHA_INI']= v_fecha_ini
    df_res['FECHA_FIN']= v_fecha_fin
    df_res['ID_PRODUCTO']= v_producto
    df_res['ID_BODEGA']= v_bodega
    df_res['TEMPORALIDAD']= v_temporalidad
    df_res['MODELO']= v_modelo
    df_res['FECHA_PRED'] = df_res.index
    df_res['TF_PRED'] = df_res.reset_index().index + 1
    df_res['DURACION_MIN'] = duracion_min
    print('---------------Fin prono_st_entrenam_Multi_fase_01')
    return df_res

### Cabecera de funcion 
## Serie de tiempo con venta por bodegas y productos
## X a ser consideradas
## Temporalidad
## Nombre de columna con fecha
def loop_entrenamiento_fase_01(datos, forecasters, forecasters_multi, regressors, X_time, X_vta, var_fecha, var_datos, 
                              v_temporalidad, v_id_ejecucion, v_id_split, v_sp, N_JOBS):
  filterwarnings("ignore", module="sklearn")
  filterwarnings("ignore", module="statsmodels")
  filterwarnings("ignore", module="pandas")
  simplefilter("ignore", category=FitFailedWarning)
  simplefilter("ignore", category=FutureWarning)
  simplefilter("ignore", category=UserWarning)
    
  v_fecha_ejecucion= pd.Timestamp.today().date() 

  if v_temporalidad== 'semanal':
    v_freq= 'W-TUE' ###OJO CAMBIAR
  elif v_temporalidad== 'mensual':
    v_freq= 'MS'
  # full_index= pd.date_range(start= datos[ var_fecha].min(), end= datos[ var_fecha].max(), freq= v_freq )
  full_index= pd.date_range(start= '2019-01-01', end= datos[ var_fecha].max(), freq= v_freq )
  # print('--full_index')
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
    print(st_simple)
    if len(st_simple) < 120 : continue
    #### Crear serie 
    st_simple.set_index( var_fecha, inplace=True)
    # st_simple
    #### Crear indice
    new_index= full_index[ full_index >= st_simple.index.min()]
    print("-----new_index----")
    # print(new_index)
    #### Reindexar y completar con 0
    st_simple= st_simple.reindex(new_index, fill_value= 0)
    print("-----st_simple reindexado----")
    # print(st_simple)
    #### X para el tiempo   
    X_time_mod = X_time.loc[ X_time.index.isin(new_index), : ]
    print("-----X_time_mod----")
    # print(X_time_mod)
    # print(X_time_mod.info())
    # #### Filtrar venta mensual
    X_vta_simple= pd.DataFrame( )
    # X_vta_simple = X_vta.loc[  (X_vta['id_producto']== id_pr) &  
    #                             (X_vta['id_bodega']== id_bod) , 
    #                             [var_fecha, var_datos] ]
    print("-----X_vta_simple 2----")
    # print(X_vta_simple)
    print( "st_simple.shape:" + str(st_simple.shape) + " X_time.shape:" + str(X_time.shape) + \
    " X_vta_simple.shape:" + str(X_vta_simple.shape))
    if X_vta_simple.shape[0] > 0:
      #X_vta_simple.set_index( var_fecha, inplace=True)
      X_vta_simple.set_index( pd.DatetimeIndex( X_vta_simple[var_fecha]), inplace=True)    
      # print("-----X_vta_simple con index----")
      # print(X_vta_simple)
      # print(X_vta_simple.info())
      # st_simple
      X_vta_mod= X_vta_simple.loc[ X_vta_simple.index.isin(new_index), X_vta_simple.columns != var_fecha]
      # print(X_vta_mod)
      X_mod= X_time_mod.join(X_vta_mod, lsuffix='_pred', rsuffix='_test')        
    else:
      X_mod= X_time_mod
    print("-----X_mod----")  
    print(X_mod)
    ### Modelamiento Generalidades
    #### Cortar en train y test
    y_train, y_test, X_train, X_test = temporal_train_test_split(st_simple, X_mod, test_size= 4)
    ## Horizonte de forecast
    fh = ForecastingHorizon(y_test.index, is_relative=False)
    # fh
    v_fecha_ini= y_train.index.min()
    v_fecha_fin= y_train.index.max()
    
    # prono_st_entrenam_fase_01(forecaster, y_train, y_test, fh, sp, v_temporalidad, v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega)
    # for name, forecaster in forecasters.items():
    #     result= prono_st_entrenam_fase_01(
    #         forecaster,
    #         y_train, 
    #         y_test, 
    #         fh, 
    #         4,
    #         v_temporalidad, 
    #         name,#v_modelo, 
    #         v_id_ejecucion, 
    #         v_id_split, 
    #         v_fecha_ejecucion, 
    #         v_fecha_ini, 
    #         v_fecha_fin, 
    #         id_pr, 
    #         id_bod
    #         )
    #     lista_resultados.append( result)
    #     df_resultados= pd.concat([df_resultados, result], ignore_index=True)
    #     # save results
    #     with open('df_resultados.pickle', 'wb') as handle:
    #         pickle.dump(df_resultados, handle, protocol=pickle.HIGHEST_PROTOCOL)
    #     # prono_st_entrenam_fase_01(forecaster, y_train, y_test, fh, sp, v_temporalidad, v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega)
    # for name, forecaster in forecasters_multi.items():
    #     result= prono_st_entrenam_Multi_fase_01(
    #         forecaster,
    #         y_train, 
    #         y_test, 
    #         X_train, 
    #         X_test, 
    #         fh, 
    #         4,
    #         v_temporalidad, 
    #         name,#v_modelo, 
    #         v_id_ejecucion, 
    #         v_id_split, 
    #         v_fecha_ejecucion, 
    #         v_fecha_ini, 
    #         v_fecha_fin, 
    #         id_pr, 
    #         id_bod
    #         )
    #     lista_resultados.append( result)
    #     df_resultados= pd.concat([df_resultados, result], ignore_index=True)
    #     with open('df_resultados.pickle', 'wb') as handle:
    #         pickle.dump(df_resultados, handle, protocol=pickle.HIGHEST_PROTOCOL)
    # for name, ml_regressor in regressors.items():
    #     result= prono_ml_entrenam_fase_01(
    #         ml_regressor[0],
    #         ml_regressor[1],
    #         y_train, 
    #         y_test, 
    #         fh, 
    #         4,
    #         v_temporalidad, 
    #         name,#v_modelo, 
    #         v_id_ejecucion, 
    #         v_id_split, 
    #         v_fecha_ejecucion, 
    #         v_fecha_ini, 
    #         v_fecha_fin, 
    #         id_pr, 
    #         id_bod
    #         )
    #     lista_resultados.append( result)
    #     df_resultados= pd.concat([df_resultados, result], ignore_index=True)
    #     with open('df_resultados.pickle', 'wb') as handle:
    #         pickle.dump(df_resultados, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print('---------------Inicia Try')
    # prono_st_entrenam_fase_01(forecaster, y_train, y_test, fh, sp, v_temporalidad, v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega)
    # catch errors to continue with remaining models, even when some
    # models fail
    try:
        # iterate over individual series in data set
        # results = Parallel(n_jobs=N_JOBS, backend="threading")(
        results_1 = Parallel(n_jobs=N_JOBS)(
            delayed(prono_st_entrenam_fase_01)(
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
                id_bod
            )
            for name, forecaster in forecasters.items()
        )
        # lista_resultados.append(results)
        # save results
        # with open(id_pr + '_' + id_bod + 'prono_st_entrenam_fase_01.pickle', 'wb') as handle:
        #   pickle.dump(results, handle, protocol=pickle.HIGHEST_PROTOCOL)
        #
        # results = Parallel(n_jobs=N_JOBS, backend="threading")(
        results_2 = Parallel(n_jobs=N_JOBS)(
            delayed(prono_st_entrenam_Multi_fase_01)(
                forecaster,
                y_train,
                y_test,
                X_train,
                X_test,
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
                id_bod
            )
            for name, forecaster in forecasters_multi.items()
        )
        # lista_resultados.append(results)
        # save results
        # with open(id_pr + '_' + id_bod + 'prono_st_entrenam_fase_01.pickle', 'wb') as handle:
        #   pickle.dump(results, handle, protocol=pickle.HIGHEST_PROTOCOL)
        #
        # try:
        # iterate over individual series in data set
        # results = Parallel(n_jobs=N_JOBS, backend="threading")(
        results_3 = Parallel(n_jobs=N_JOBS)(
            delayed(prono_ml_entrenam_fase_01)(
                ml_regressor[0],
                ml_regressor[1],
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
                id_bod
            )
            for name, ml_regressor in regressors.items()
        )
        # lista_resultados.append(results)
        # save results
        # with open(id_pr + '_' + id_bod + 'prono_st_entrenam_fase_01.pickle', 'wb') as handle:
        #   pickle.dump(results, handle, protocol=pickle.HIGHEST_PROTOCOL)
    # raise key exceptions
    except (TerminatedWorkerError, KeyboardInterrupt, SystemExit):
        raise
    # catch all other exceptions and continue
    except Exception as e:
        print(
          f"{e}")
        continue
  print("Done.")
  return [results_1, results_2, results_3]
  

#*****************************
def func_prueba(forecaster, y_train, y_test, fh, sp, v_temporalidad, v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega, conn):
    print('---------------Inicia Func Prueba')
    return y_test


#*****************************
def loop_entrenamiento_fase_02_ant(datos, forecasters, forecasters_multi, regressors, X_time, X_vta, var_fecha, var_datos, 
                              v_temporalidad, v_id_ejecucion, v_id_split, v_sp, N_JOBS):
    filterwarnings("ignore", module="sklearn")
    filterwarnings("ignore", module="statsmodels")
    filterwarnings("ignore", module="pandas")
    simplefilter("ignore", category=FitFailedWarning)
    simplefilter("ignore", category=FutureWarning)
    simplefilter("ignore", category=UserWarning)
    v_fecha_ejecucion= pd.Timestamp.today().date() 
    if v_temporalidad== 'semanal':
        v_freq= 'W-MON' ###OJO CAMBIAR
    elif v_temporalidad== 'mensual':
        v_freq= 'MS'
    # full_index= pd.date_range(start= datos[ var_fecha].min(), end= datos[ var_fecha].max(), freq= v_freq )
    full_index= pd.date_range(start= datos[ var_fecha].min(), end= datos[ var_fecha].max(), freq= v_freq )
    print('--full_index')
    print(full_index)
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
        print(st_simple)
        if len(st_simple) < 120 : continue
        #### Crear serie 
        st_simple.set_index( var_fecha, inplace=True)
        # st_simple
        #### Crear indice
        new_index= full_index[ full_index >= st_simple.index.min()]
        print("-----new_index----")
        print(new_index)
        #### Reindexar y completar con 0
        st_simple= st_simple.reindex(new_index, fill_value= 0)
        print("-----st_simple reindexado----")
        print(st_simple)
        #### X para el tiempo   
        X_time_mod = X_time.loc[ (X_time.index >= st_simple.index.min() ) & 
                             (X_time.index <= full_index.max() + timedelta( weeks = 5) ), : ]
        print("-----X_time_mod----")
        print(X_time_mod)
        print(X_time_mod.info())
        # #### Filtrar venta mensual
        # X_vta_simple= pd.DataFrame( )
        X_vta_simple = X_vta.loc[  (X_vta['id_producto']== id_pr) &  
                                    (X_vta['id_bodega']== id_bod) , 
                                    [var_fecha, var_datos] ]
        print("-----X_vta_simple----")
        print(X_vta_simple)
        print( "st_simple.shape:" + str(st_simple.shape) + " X_time.shape:" + str(X_time.shape) + \
        " X_vta_simple.shape:" + str(X_vta_simple.shape))
        if X_vta_simple.shape[0] > 0:
            #X_vta_simple.set_index( var_fecha, inplace=True)
            X_vta_simple.set_index( pd.DatetimeIndex( X_vta_simple[var_fecha]), inplace=True)    
            # print("-----X_vta_simple con index----")
            # print(X_vta_simple)
            # print(X_vta_simple.info())
            # st_simple
            X_vta_mod= X_vta_simple.loc[ (X_vta_simple.index >= st_simple.index.min() ) & 
                                   (X_vta_simple.index <= full_index.max() + timedelta( weeks = 5) ), X_vta_simple.columns != var_fecha]
            # print(X_vta_mod)
            X_mod= X_time_mod.join(X_vta_mod, lsuffix='_pred', rsuffix='_test')        
        else:
            X_mod= X_time_mod
        print("-----X_mod----")  
        print(X_mod)
        ### Modelamiento Generalidades
        #### Cortar en train y test
        # y_train, y_test, X_train, X_test = temporal_train_test_split(st_simple, X_mod, test_size= 4)
        X_train = X_mod.loc[ (X_mod.index >= st_simple.index.min() ) & 
                   (X_mod.index <= full_index.max() ) , :]
        y_train= st_simple
        ## Horizonte de forecast
        # fh = ForecastingHorizon(y_test.index, is_relative=False)
        fh = ForecastingHorizon( [1,2,3,4,5], is_relative= True )
        
        X_test = X_mod.loc[ (X_mod.index > full_index.max() ) & 
                   (X_mod.index <= full_index.max() + timedelta( weeks = 5) ) , :]
        # fh
        v_fecha_ini= y_train.index.min()
        v_fecha_fin= y_train.index.max()

        # prono_st_entrenam_fase_01(forecaster, y_train, y_test, fh, sp, v_temporalidad, v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega)
        # for name, forecaster in forecasters.items():
        #     result= prono_st_entrenam_fase_01(
        #         forecaster,
        #         y_train, 
        #         y_test, 
        #         fh, 
        #         4,
        #         v_temporalidad, 
        #         name,#v_modelo, 
        #         v_id_ejecucion, 
        #         v_id_split, 
        #         v_fecha_ejecucion, 
        #         v_fecha_ini, 
        #         v_fecha_fin, 
        #         id_pr, 
        #         id_bod
        #         )
        #     lista_resultados.append( result)
        #     df_resultados= pd.concat([df_resultados, result], ignore_index=True)
        #     # save results
        #     with open('df_resultados.pickle', 'wb') as handle:
        #         pickle.dump(df_resultados, handle, protocol=pickle.HIGHEST_PROTOCOL)
        #     # prono_st_entrenam_fase_01(forecaster, y_train, y_test, fh, sp, v_temporalidad, v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega)
        # for name, forecaster in forecasters_multi.items():
        #     result= prono_st_entrenam_Multi_fase_01(
        #         forecaster,
        #         y_train, 
        #         y_test, 
        #         X_train, 
        #         X_test, 
        #         fh, 
        #         4,
        #         v_temporalidad, 
        #         name,#v_modelo, 
        #         v_id_ejecucion, 
        #         v_id_split, 
        #         v_fecha_ejecucion, 
        #         v_fecha_ini, 
        #         v_fecha_fin, 
        #         id_pr, 
        #         id_bod
        #         )
        #     lista_resultados.append( result)
        #     df_resultados= pd.concat([df_resultados, result], ignore_index=True)
        #     with open('df_resultados.pickle', 'wb') as handle:
        #         pickle.dump(df_resultados, handle, protocol=pickle.HIGHEST_PROTOCOL)
        # for name, ml_regressor in regressors.items():
        #     result= prono_ml_entrenam_fase_01(
        #         ml_regressor[0],
        #         ml_regressor[1],
        #         y_train, 
        #         y_test, 
        #         fh, 
        #         4,
        #         v_temporalidad, 
        #         name,#v_modelo, 
        #         v_id_ejecucion, 
        #         v_id_split, 
        #         v_fecha_ejecucion, 
        #         v_fecha_ini, 
        #         v_fecha_fin, 
        #         id_pr, 
        #         id_bod
        #         )
        #     lista_resultados.append( result)
        #     df_resultados= pd.concat([df_resultados, result], ignore_index=True)
        #     with open('df_resultados.pickle', 'wb') as handle:
        #         pickle.dump(df_resultados, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print('---------------Inicia Try')
        # prono_st_entrenam_fase_01(forecaster, y_train, y_test, fh, sp, v_temporalidad, v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega)
        # catch errors to continue with remaining models, even when some
        # models fail
        try:            
            # iterate over individual series in data set
            results_1 = Parallel(n_jobs=N_JOBS)(
                delayed(prono_st_entrenam_fase_01)(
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
                    id_bod
                )
                for name, forecaster in forecasters.items()
            )
            lista_resultados.append(results_1)
            print( "*********** lista_resultados paso 1: " + str(len(lista_resultados)))

            results_2 = Parallel(n_jobs=N_JOBS)(
                delayed(prono_st_entrenam_Multi_fase_01)(
                    forecaster,
                    y_train,
                    y_test,
                    X_train,
                    X_test,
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
                    id_bod
                )
                for name, forecaster in forecasters_multi.items()
            )
            lista_resultados.append(results_2)
            print( "*********** lista_resultados paso 2: " + str(len(lista_resultados)))

            
        except (TerminatedWorkerError, KeyboardInterrupt, SystemExit):
            raise
        # catch all other exceptions and continue
        except Exception as e:
            print(
              f"{e}")
            continue
    print("Done.")
    return lista_resultados





#*****************************
def loop_Prueba_Paral(datos, forecasters, forecasters_multi, regressors, X_time, X_vta, var_fecha, var_datos, 
                              v_temporalidad, v_id_ejecucion, v_id_split, v_sp, N_JOBS):
    filterwarnings("ignore", module="sklearn")
    filterwarnings("ignore", module="statsmodels")
    filterwarnings("ignore", module="pandas")
    filterwarnings("ignore", module="xgboost")
    filterwarnings("ignore", module="lightgbm")
    simplefilter("ignore", category=FitFailedWarning)
    simplefilter("ignore", category=FutureWarning)
    simplefilter("ignore", category=UserWarning)
    v_fecha_ejecucion= pd.Timestamp.today().date() 
    if v_temporalidad== 'semanal':
        v_freq= 'W-MON' ###OJO CAMBIAR
    elif v_temporalidad== 'mensual':
        v_freq= 'MS'
    # full_index= pd.date_range(start= datos[ var_fecha].min(), end= datos[ var_fecha].max(), freq= v_freq )
    full_index= pd.date_range(start= '2019-01-01', end= datos[ var_fecha].max(), freq= v_freq )
    print('--full_index')
    print(full_index)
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
        print(st_simple)
        if len(st_simple) < 120 : continue
        #### Crear serie 
        st_simple.set_index( var_fecha, inplace=True)
        # st_simple
        #### Crear indice
        # new_index= full_index[ full_index >= st_simple.index.min()]
        new_index= full_index[ full_index >= pd.to_datetime(st_simple.index).min()]  

        print("-----new_index----")
        print(new_index)
        #### Reindexar y completar con 0
        st_simple= st_simple.reindex(new_index, fill_value= 0)
        print("-----st_simple reindexado----")
        print(st_simple)
        #### X para el tiempo   
        X_time_mod = X_time.loc[ X_time.index.isin(new_index), : ]
        print("-----X_time_mod----")
        # print(X_time_mod)
        print(X_time_mod.info())
        # #### Filtrar venta mensual
        # X_vta_simple= pd.DataFrame( )
        X_vta_simple = X_vta.loc[  (X_vta['id_producto']== id_pr) &  
                                    (X_vta['id_bodega']== id_bod) , 
                                    [var_fecha, var_datos] ]
        print("-----X_vta_simple----")
        print(X_vta_simple)
        print( "st_simple.shape:" + str(st_simple.shape) + " X_time.shape:" + str(X_time.shape) + \
        " X_vta_simple.shape:" + str(X_vta_simple.shape))
        if X_vta_simple.shape[0] > 0:
            #X_vta_simple.set_index( var_fecha, inplace=True)
            X_vta_simple.set_index( pd.DatetimeIndex( X_vta_simple[var_fecha]), inplace=True)    
            # print("-----X_vta_simple con index----")
            # print(X_vta_simple)
            # print(X_vta_simple.info())
            # st_simple
            X_vta_mod= X_vta_simple.loc[ X_vta_simple.index.isin(new_index), X_vta_simple.columns != var_fecha]
            # print(X_vta_mod)
            X_mod= X_time_mod.join(X_vta_mod, lsuffix='_pred', rsuffix='_test')        
        else:
            X_mod= X_time_mod
        print("-----X_mod----")  
        print(X_mod)
        ### Modelamiento Generalidades
        #### Cortar en train y test
        y_train, y_test, X_train, X_test = temporal_train_test_split(st_simple, X_mod, test_size= 4)
        ## Horizonte de forecast
        fh = ForecastingHorizon(y_test.index, is_relative=False)
        # fh
        v_fecha_ini= y_train.index.min()
        v_fecha_fin= y_train.index.max()
        
        print('---------------Inicia Try')
        # prono_st_entrenam_fase_01(forecaster, y_train, y_test, fh, sp, v_temporalidad, v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega)
        # catch errors to continue with remaining models, even when some
        # models fail
        try:            
            # iterate over individual series in data set
            results_1 = Parallel(n_jobs=N_JOBS)(
                delayed(prono_st_entrenam_fase_01)(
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
                    id_bod                
                )
                for name, forecaster in forecasters.items()
            )
            lista_resultados.append(results_1)
            print( "*********** lista_resultados paso 1: " + str(len(lista_resultados)))

            results_2 = Parallel(n_jobs=N_JOBS)(
                delayed(prono_st_entrenam_Multi_fase_01)(
                    forecaster,
                    y_train,
                    y_test,
                    X_train,
                    X_test,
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
                    id_bod
                )
                for name, forecaster in forecasters_multi.items()
            )
            lista_resultados.append(results_2)
            print( "*********** lista_resultados paso 2: " + str(len(lista_resultados)))

           
        except (TerminatedWorkerError, KeyboardInterrupt, SystemExit):
            raise
        # catch all other exceptions and continue
        except Exception as e:
            print(
              f"{e}")
            continue
    print("Done.")
    return lista_resultados



def loop_entrenamiento_fase_02(datos, forecasters, forecasters_multi, regressors, X_time, X_vta, var_fecha, var_datos, 
                              v_temporalidad, v_id_ejecucion, N_JOBS):
    filterwarnings("ignore", module="sklearn")
    filterwarnings("ignore", module="statsmodels")
    filterwarnings("ignore", module="pandas")
    simplefilter("ignore", category=FitFailedWarning)
    simplefilter("ignore", category=FutureWarning)
    simplefilter("ignore", category=UserWarning)
    v_fecha_ejecucion= pd.Timestamp.today().date() 
    if v_temporalidad== 'semanal':
        v_freq= 'W-MON' ###OJO CAMBIAR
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
        print(st_simple)
        
        #### Crear serie 
        st_simple.set_index( var_fecha, inplace=True)
        # st_simple
        #### Crear indice
        # new_index= full_index[ full_index >= st_simple.index.min()]
        new_index= full_index[ full_index >= pd.to_datetime(st_simple.index).min()]  
        print("-----new_index----")
        # print(new_index)
        #### Reindexar y completar con 0
        st_simple= st_simple.reindex(new_index, fill_value= 0)
        print("-----st_simple reindexado----")
        # print(st_simple)
        
        if len(st_simple) < 120 : continue
        
        #### X para el tiempo   
        X_time_mod = X_time.loc[ (X_time.index >= st_simple.index.min() ) & 
                             (X_time.index <= full_index.max() + timedelta( weeks = 5) ), : ]
        print("-----X_time_mod----")
        # print(X_time_mod)
        print(X_time_mod.info())
        # #### Filtrar venta mensual
        # X_vta_simple= pd.DataFrame( )
        X_vta_simple = X_vta.loc[  (X_vta['id_producto']== id_pr) &  
                                    (X_vta['id_bodega']== id_bod) , 
                                    [var_fecha, var_datos] ]
        print("-----X_vta_simple----")
        print(X_vta_simple)
        print( "st_simple.shape:" + str(st_simple.shape) + " X_time.shape:" + str(X_time.shape) + \
        " X_vta_simple.shape:" + str(X_vta_simple.shape))
        if X_vta_simple.shape[0] > 0:
            #X_vta_simple.set_index( var_fecha, inplace=True)
            X_vta_simple.set_index( pd.DatetimeIndex( X_vta_simple[var_fecha]), inplace=True)    
            # print("-----X_vta_simple con index----")
            # print(X_vta_simple)
            # print(X_vta_simple.info())
            # st_simple
            X_vta_mod= X_vta_simple.loc[ (X_vta_simple.index >= st_simple.index.min() ) & 
                                   (X_vta_simple.index <= full_index.max() + timedelta( weeks = 5) ), X_vta_simple.columns != var_fecha]
            # print(X_vta_mod)
            X_mod= X_time_mod.join(X_vta_mod, lsuffix='_pred', rsuffix='_test')        
        else:
            X_mod= X_time_mod
        print("-----X_mod----")  
        print(X_mod)
        ### Modelamiento Generalidades
        #### Cortar en train y test
        # y_train, y_test, X_train, X_test = temporal_train_test_split(st_simple, X_mod, test_size= 4)
        X_train = X_mod.loc[ (X_mod.index >= st_simple.index.min() ) & 
                   (X_mod.index <= full_index.max() ) , :]
        y_train= st_simple
        ## Horizonte de forecast
        # fh = ForecastingHorizon(y_test.index, is_relative=False)
        fh = ForecastingHorizon( [1,2,3,4,5], is_relative= True )
        
        X_test = X_mod.loc[ (X_mod.index > full_index.max() ) & 
                   (X_mod.index <= full_index.max() + timedelta( weeks = 5) ) , :]
        # fh
        v_fecha_ini= y_train.index.min()
        v_fecha_fin= y_train.index.max()
        
        print('---------------Inicia Try')
        # prono_st_entrenam_fase_01(forecaster, y_train, y_test, fh, sp, v_temporalidad, v_modelo, v_id_ejecucion, v_id_split, v_fecha_ejecucion, v_fecha_ini, v_fecha_fin, v_producto, v_bodega)
        # catch errors to continue with remaining models, even when some
        # models fail
        try:            
            # iterate over individual series in data set
            results_1 = Parallel(n_jobs=N_JOBS)(
                delayed(prono_st_entrenam_fase_02)(
                    forecaster,
                    y_train,
                    # y_test,
                    fh,
                    # 4,
                    v_temporalidad,
                    name,#v_modelo,
                    v_id_ejecucion,
                    # v_id_split,
                    v_fecha_ejecucion,
                    v_fecha_ini,
                    v_fecha_fin,
                    id_pr,
                    id_bod
                )
                for name, forecaster in forecasters.items()
            )
            lista_resultados.append(results_1)
            print( "*********** lista_resultados paso 1: " + str(len(lista_resultados)))

            results_2 = Parallel(n_jobs=N_JOBS)(
                delayed(prono_st_entrenam_Multi_fase_02)(
                    forecaster,
                    y_train,
                    # y_test,
                    X_train,
                    X_test,
                    fh,
                    # 4,
                    v_temporalidad,
                    name,#v_modelo,
                    v_id_ejecucion,
                    # v_id_split,
                    v_fecha_ejecucion,
                    v_fecha_ini,
                    v_fecha_fin,
                    id_pr,
                    id_bod
                )
                for name, forecaster in forecasters_multi.items()
            )
            lista_resultados.append(results_2)
            print( "*********** lista_resultados paso 2: " + str(len(lista_resultados)))

            
        except (TerminatedWorkerError, KeyboardInterrupt, SystemExit):
            raise
        # catch all other exceptions and continue
        except Exception as e:
            print(
              f"{e}")
            continue
    print("Done.")
    return lista_resultados
