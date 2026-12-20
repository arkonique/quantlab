"""Descriptive statistics for numeric vectors and timestamped pandas Series.

Sample moments use n-1. Series align by index. Vectors align by position.
All cross-sectional calculations use one complete sample across all inputs.
"""
from numbers import Integral

import numpy as np
import pandas as pd


SINGLE = frozenset("count sum min max mean median std variance stderr range iqr mad skew kurtosis quantile zscore autocorr".split())
PAIR = frozenset(("corr", "cov", "spearman", "beta", "r2"))
ROLLING = frozenset("sum min max mean median std variance skew kurtosis zscore corr cov beta".split())
ALIASES = {"var":"variance", "stdev":"std", "correlation":"corr", "covariance":"cov",
           "kurt":"kurtosis", "percentile":"quantile", "autocorrelation":"autocorr"}


def _integer(value, name):
    if isinstance(value,bool) or not isinstance(value,Integral) or value<1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _sample(values, window=None, *, complete=True):
    if not values:
        raise ValueError("Supply a numeric series or vector")
    dated = [isinstance(x,pd.Series) for x in values]
    if any(dated) and not all(dated):
        raise ValueError("Cannot pair an indexed series with an unindexed vector")
    columns = []
    for x in values:
        if isinstance(x,pd.Series):
            if not x.index.is_unique:
                raise ValueError("Duplicate index labels in statistics input")
            s = x
        else:
            arr = np.asarray(x)
            if arr.ndim!=1:
                raise ValueError("Expected a one-dimensional numeric vector")
            s = pd.Series(arr)
        if s.dtype.kind not in "biuf":
            raise ValueError("Statistics require numeric data")
        columns.append(s if s.dtype==np.dtype(float) else s.astype(float))
    if not any(dated) and len({len(x) for x in columns})>1:
        raise ValueError("Vectors must have equal lengths")
    data = pd.concat(columns,axis=1,join="inner",ignore_index=True)
    data = data.replace([np.inf,-np.inf],np.nan)
    if complete:
        data = data.dropna()
    if data.empty:
        raise ValueError("No matching finite observations")
    if window is not None:
        n = _integer(window,"Window")
        if len(data)<n:
            raise ValueError(f"Window needs {n} observations, only {len(data)} available")
        data = data.tail(n)
    return data


def _corr(x,y):
    if len(x)<2 or x.nunique()<2 or y.nunique()<2:
        return np.nan
    return float(x.corr(y))


def _one(metric,x,lag,q):
    if metric=="count":
        return len(x)
    if metric=="range":
        return x.max()-x.min()
    if metric=="iqr":
        return x.quantile(.75)-x.quantile(.25)
    if metric=="mad":
        return (x-x.median()).abs().median()
    if metric=="stderr":
        return x.std()/np.sqrt(len(x))
    if metric=="quantile":
        if not 0<=q<=1:
            raise ValueError("Quantile must be between 0 and 1")
        return x.quantile(q)
    if metric=="autocorr":
        k = _integer(lag,"Lag")
        if len(x)<k+2:
            return np.nan
        return _corr(x.iloc[k:],x.shift(k).iloc[k:])
    if metric=="zscore":
        sd = x.std()
        return (x.iloc[-1]-x.mean())/sd if sd>0 else np.nan
    if metric in ("skew","kurtosis") and x.nunique()<2:
        return np.nan
    return getattr(x,"var" if metric=="variance" else metric)()


def _pair(metric,x,y):
    if metric=="spearman":
        return _corr(x.rank(),y.rank())
    if metric=="cov":
        return x.cov(y) if len(x)>1 else np.nan
    if metric=="beta":
        return x.cov(y)/y.var() if len(x)>1 and y.nunique()>1 else np.nan
    r = _corr(x,y)
    return r*r if metric=="r2" else r


def calculate(metric,*values,window=None,lag=1,q=.5):
    """Compute a single statistic on the last window complete observations."""
    metric = ALIASES.get(metric,metric)
    if metric not in SINGLE | PAIR:
        raise ValueError(f"Unknown statistic '{metric}'")
    size = 2 if metric in PAIR else 1
    if len(values)!=size:
        raise ValueError(f"{metric} expects {size} input series")
    return _calculate(metric,_sample(values,window),lag,q)


def _calculate(metric,data,lag=1,q=.5):
    x = data[0]
    result = _one(metric,x,lag,q) if metric in SINGLE else _pair(metric,x,data[1])
    if not np.isfinite(result):
        minimum = lag+2 if metric=="autocorr" else {"skew":3,"kurtosis":4}.get(metric,2)
        if len(x)<minimum:
            raise ValueError(f"{metric} needs at least {minimum} observations, got {len(x)}")
        raise ValueError(f"{metric} is undefined for constant data or zero variance")
    return result.item() if isinstance(result,np.generic) else result


def mean(x,window=None):
    return calculate("mean",x,window=window)


def median(x,window=None):
    return calculate("median",x,window=window)


def quantile(x,q,window=None):
    return calculate("quantile",x,window=window,q=q)


def autocorr(x,lag=1,window=None):
    return calculate("autocorr",x,window=window,lag=lag)


def std(x,window=None):
    return calculate("std",x,window=window)


def variance(x,window=None):
    return calculate("variance",x,window=window)


def corr(x,y,window=None):
    return calculate("corr",x,y,window=window)


def cov(x,y,window=None):
    return calculate("cov",x,y,window=window)


def spearman(x,y,window=None):
    return calculate("spearman",x,y,window=window)


def beta(y,x,window=None):
    return calculate("beta",y,x,window=window)


correlation = corr
covariance = cov


def describe(x,window=None):
    """Sample summary. Undefined values in a summary are NaN."""
    return _describe(_sample([x],window)[0])


def _describe(x):
    result = {m:_one(m,x,1,.5) for m in
              "count mean median std variance stderr min max range iqr mad skew kurtosis zscore autocorr".split()}
    result.update({f"p{p}":v for p,v in zip((5,25,75,95),x.quantile([.05,.25,.75,.95]))})
    return result


def regress(y,x,window=None):
    """Least squares fit of y = intercept + slope*x. RMSE uses n."""
    return _regress(_sample([y,x],window))


def _regress(data):
    y,x = data[0],data[1]
    if len(x)<2 or x.nunique()<2:
        raise ValueError("Regression needs at least two distinct predictor values")
    slope = _pair("beta",y,x)
    intercept = y.mean()-slope*x.mean()
    errors = y-(intercept+slope*x)
    return {"count":len(y),"intercept":intercept,"slope":slope,"r2":_pair("r2",y,x),
            "rmse":np.sqrt((errors**2).mean()),"residual std":errors.std()}


def matrix(values,method="corr",window=None):
    """Correlation or covariance matrix for a mapping of series or a DataFrame."""
    if method not in ("corr","cov","spearman"):
        raise ValueError("Matrix method must be corr, cov or spearman")
    pairs = list(values.items())
    if len(pairs)<2 or len(dict(pairs))!=len(pairs):
        raise ValueError("A matrix needs at least two distinct series names")
    data = _sample([v for _,v in pairs],window)
    if len(data)<2:
        raise ValueError("A matrix needs at least two matching observations")
    data.columns = [k for k,_ in pairs]
    if method=="cov":
        return data.cov()
    return data.rank().corr() if method=="spearman" else data.corr()


def rolling(metric,*values,window):
    """Return trailing statistics with the same index as the aligned inputs."""
    metric = ALIASES.get(metric,metric)
    n = _integer(window,"Window")
    if metric not in ROLLING:
        raise ValueError("Rolling statistics: "+", ".join(sorted(ROLLING)))
    size = 2 if metric in PAIR else 1
    if len(values)!=size:
        raise ValueError(f"{metric} expects {size} input series")
    data = _sample(values,complete=False)
    if data.empty or n>len(data):
        raise ValueError(f"Window needs {n} rows, only {len(data)} available")
    minimum = {"mean":1,"sum":1,"min":1,"max":1,"median":1,"skew":3,"kurtosis":4}.get(metric,2)
    if n<minimum:
        raise ValueError(f"Rolling {metric} needs a window of at least {minimum}")
    x = data[0]
    roll = x.rolling(n)
    if metric in PAIR:
        y = data[1]
        if metric=="beta":
            v = y.rolling(n).var()
            result = roll.cov(y)/v.where(v>0)
        else:
            result = getattr(roll,metric)(y)
    elif metric=="zscore":
        sd = roll.std()
        result = (x-roll.mean())/sd.where(sd>0)
    else:
        result = getattr(roll,{"variance":"var","kurtosis":"kurt"}.get(metric,metric))()
    return result.replace([np.inf,-np.inf],np.nan).rename(metric)
