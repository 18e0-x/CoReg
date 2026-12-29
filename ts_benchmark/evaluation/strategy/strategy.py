import abc
import base64
import inspect
import json
import logging
import os
import pickle
import tempfile
from functools import cached_property, lru_cache
from typing import Any, NoReturn, List, Dict, Optional

import numpy as np
import pandas as pd

from ts_benchmark.evaluation.evaluator import Evaluator
from ts_benchmark.models import ModelFactory


class _Base64PickleWriter:

    def __init__(self, output):
        self.output = output
        self.remainder = b""

    def write(self, data) -> int:
        view = memoryview(data).cast("B")
        size = len(view)
        offset = 0
        if self.remainder:
            needed = 3 - len(self.remainder)
            prefix = self.remainder + bytes(view[:needed])
            offset = min(needed, size)
            if len(prefix) == 3:
                self.output.write(base64.b64encode(prefix))
                self.remainder = b""
            else:
                self.remainder = prefix
                return size
        chunk_size = 3 * 256 * 1024
        aligned_stop = size - ((size - offset) % 3)
        while offset < aligned_stop:
            stop = min(offset + chunk_size, aligned_stop)
            self.output.write(base64.b64encode(view[offset:stop]))
            offset = stop
        if offset < size:
            self.remainder = bytes(view[offset:size])
        return size

    def finish(self) -> None:
        if self.remainder:
            self.output.write(base64.b64encode(self.remainder))
            self.remainder = b""


class StreamEncodedData:

    def __init__(self, path: str):
        self.path = path

    @classmethod
    def from_data(cls, data: Any) -> "StreamEncodedData":
        fd, path = tempfile.mkstemp(prefix="tfb_encoded_", suffix=".b64")
        os.close(fd)
        try:
            with open(path, "wb") as output:
                writer = _Base64PickleWriter(output)
                pickle.dump(data, writer)
                writer.finish()
            return cls(path)
        except BaseException:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            raise

    def iter_text_chunks(self, chunk_size: int = 1024 * 1024):
        with open(self.path, "r", encoding="ascii") as source:
            while True:
                chunk = source.read(chunk_size)
                if not chunk:
                    break
                yield chunk

    def cleanup(self) -> None:
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass


class ResultCollector:

    def __init__(self):
        self.results = []

    def add(self, result: Any) -> NoReturn:
        self.results.append(result)

    def collect(self) -> List:
        return self.results

    def reset(self) -> NoReturn:
        self.results = []

    def get_size(self) -> int:
        return len(self.results)


class Strategy(metaclass=abc.ABCMeta):

    REQUIRED_CONFIGS = ["strategy_name"]
    DEFAULT_CONFIG_KEY = "__default__"

    def __init__(self, strategy_config: Dict, evaluator: Evaluator):
        self.strategy_config = strategy_config
        self.evaluator = evaluator

        self._check_config()

    @abc.abstractmethod
    def execute(self, series_name: str, model_factory: ModelFactory) -> Any:
        pass

    def get_config_str(self, required_configs_only: bool = False) -> str:
        if required_configs_only:
            return json.dumps(
                {
                    k: v
                    for k, v in self.strategy_config.items()
                    if k in self.get_required_configs()
                }
            )
        else:
            return json.dumps(self.strategy_config, sort_keys=True)

    def _check_config(self) -> NoReturn:
        provided_args = set(self.strategy_config)
        required_args = set(self.get_required_configs())
        missing_args = required_args - provided_args
        extra_args = provided_args - required_args
        if missing_args:
            error_message = f"Missing options: {', '.join(sorted(missing_args))} "
            raise RuntimeError(error_message)
        if extra_args:
            error_message = f"Unknown options: {', '.join(sorted(extra_args))} "
            logging.warning(error_message)

    def get_collector(self) -> ResultCollector:
        return ResultCollector()

    @classmethod
    @lru_cache(maxsize=1)
    def get_required_configs(cls) -> List[str]:
        ret = []
        for super_cls in inspect.getmro(cls):
            if hasattr(super_cls, "REQUIRED_CONFIGS"):
                ret.extend(super_cls.REQUIRED_CONFIGS)
        return sorted(set(ret))

    @staticmethod
    @abc.abstractmethod
    def accepted_metrics() -> List[str]:
        pass

    @property
    @abc.abstractmethod
    def field_names(self) -> List[str]:
        pass

    @cached_property
    def _field_name_to_idx(self) -> Dict:
        return {k: i for i, k in enumerate(self.field_names)}

    def get_default_result(self, **kwargs) -> List:
        ret = self.evaluator.default_result()
        ret += [np.nan] * (len(self.field_names) - len(ret))
        for k, v in kwargs.items():
            if k not in self._field_name_to_idx:
                raise ValueError(f"Unknown field name {k}")
            ret[self._field_name_to_idx[k]] = v
        return ret

    def _encode_data(self, data: Any) -> str:
        encoded = pickle.dumps(data)
        encoded = base64.b64encode(encoded).decode("utf-8")
        return encoded

    def _get_scalar_config_value(
        self, config_name: str, series_name: Optional[str]
    ) -> Any:
        if config_name not in self.strategy_config:
            raise ValueError(f"Missing config {config_name}.")
        config_value = self.strategy_config[config_name]
        if isinstance(config_value, dict):
            if (
                series_name not in config_value
                and self.DEFAULT_CONFIG_KEY not in config_value
            ):
                raise ValueError(
                    f"Config {config_name} for series {series_name} is missing, "
                    f"please add {config_name} or a {self.DEFAULT_CONFIG_KEY} key to "
                    "the configuration dict"
                )

            return config_value.get(series_name, config_value[self.DEFAULT_CONFIG_KEY])
        else:
            return config_value

    def _get_meta_info(
        self, meta_info: Optional[pd.Series], field: str, default: Any
    ) -> Any:
        return meta_info[field].item() if meta_info is not None else default
