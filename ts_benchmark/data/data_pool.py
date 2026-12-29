from typing import NoReturn

from ts_benchmark.data.data_pool_impl_base import DataPoolImpl
from ts_benchmark.utils.design_pattern import Singleton


class DataPool(metaclass=Singleton):

    def __init__(self):
        self.pool = None

    def set_pool(self, pool: DataPoolImpl) -> NoReturn:
        self.pool = pool

    def get_pool(self) -> DataPoolImpl:
        return self.pool
