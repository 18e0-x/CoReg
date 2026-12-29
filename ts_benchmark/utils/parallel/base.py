
from __future__ import absolute_import

import abc
from typing import Any, NoReturn


class TaskResult(metaclass=abc.ABCMeta):

    @abc.abstractmethod
    def result(self) -> Any:
        pass

    @abc.abstractmethod
    def put(self, value: Any) -> NoReturn:
        pass


class SharedStorage(metaclass=abc.ABCMeta):

    @abc.abstractmethod
    def put(self, name: str, value: Any) -> NoReturn:
        pass

    @abc.abstractmethod
    def get(self, name: str, default_value: Any = None) -> Any:
        pass
