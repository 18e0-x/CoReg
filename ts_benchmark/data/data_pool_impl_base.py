import abc
from typing import Optional

import pandas as pd


class DataPoolImpl(metaclass=abc.ABCMeta):

    @abc.abstractmethod
    def get_series(self, name: str) -> Optional[pd.DataFrame]:
        pass

    @abc.abstractmethod
    def get_series_meta_info(self, name: str) -> Optional[pd.Series]:
        pass
