import abc

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple, Dict


def annotate(**kwargs):

    def wrapper(func):
        func.__annotations__.update(kwargs)
        return func

    return wrapper


class BatchMaker(metaclass=abc.ABCMeta):

    @abc.abstractmethod
    def make_batch(self, batch_size: int, win_size: int) -> dict:
        pass


class ModelBase(metaclass=abc.ABCMeta):

    @abc.abstractmethod
    def forecast_fit(
        self,
        train_valid_data: pd.DataFrame,
        *,
        covariates: Optional[dict] = None,
        train_ratio_in_tv: float = 1.0,
        **kwargs,
    ) -> "ModelBase":
        pass

    @abc.abstractmethod
    def forecast(
        self,
        horizon: int,
        series: pd.DataFrame,
        *,
        covariates: Optional[dict] = None,
    ) -> np.ndarray:
        pass

    @annotate(not_implemented_batch=True)
    def batch_forecast(
        self, horizon: int, batch_maker: BatchMaker, **kwargs
    ) -> np.ndarray:
        raise NotImplementedError("Not implemented batch forecasting!")

    @property
    @abc.abstractmethod
    def model_name(self):

        pass

    def __repr__(self):
        return self.model_name
