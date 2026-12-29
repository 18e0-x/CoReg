import abc
from typing import NoReturn

from ts_benchmark.data.data_source import DataSource


class DataServer(metaclass=abc.ABCMeta):

    @abc.abstractmethod
    def start_async(self) -> NoReturn:
        pass
