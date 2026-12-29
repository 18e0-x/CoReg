import importlib
import logging
from typing import NoReturn, Optional, Dict

import pandas as pd

from ts_benchmark.data.data_server_base import DataServer
from ts_benchmark.data.data_pool_impl_base import DataPoolImpl
from ts_benchmark.data.data_pool import DataPool
from ts_benchmark.data.data_source import DataSource
from ts_benchmark.utils.parallel import ParallelBackend, SharedStorage


logger = logging.getLogger(__name__)


class GlobalStorageDataServer(DataServer):

    def __init__(self, data_src: DataSource, backend: ParallelBackend) -> NoReturn:
        self.data_src = data_src
        self.backend = backend

    def start_async(self) -> NoReturn:
        logger.info("Data server starting...")
        logger.info("Start sending data to the global storage.")
        storage = self.backend.shared_storage
        storage.put("dataset_state", self.data_src.dataset.get_state())
        storage.put("dataset_class_module", self.data_src.DATASET_CLASS.__module__)
        storage.put("dataset_class_name", self.data_src.DATASET_CLASS.__name__)
        logger.info("Notifying all workers to sync data from the global storage.")
        self.backend.add_worker_initializer(sync_data)
        self.backend.execute_on_workers(sync_data)
        logger.info("Data server started.")


class GlobalStorageDataPool(DataPoolImpl):

    def __init__(self, storage: SharedStorage):
        self.storage = storage
        self._global_dataset = None

    def get_series(self, name: str) -> Optional[pd.DataFrame]:
        if self._global_dataset is None:
            raise ValueError("Data is not ready.")
        return self._global_dataset.get_series(name)

    def get_series_meta_info(self, name: str) -> Optional[pd.Series]:
        if self._global_dataset is None:
            raise ValueError("Data is not ready.")
        return self._global_dataset.get_series_meta_info(name)

    def sync_data(self) -> NoReturn:
        self._global_dataset = self._build_dataset()

    def _build_dataset(self) -> DataSource:
        dataset_class_module = self.storage.get("dataset_class_module")
        dataset_class_name = self.storage.get("dataset_class_name")
        dataset_class = getattr(
            importlib.import_module(dataset_class_module), dataset_class_name
        )
        dataset = dataset_class()
        dataset.set_state(self.storage.get("dataset_state"))
        return dataset


def sync_data(env: Dict) -> NoReturn:
    pool = GlobalStorageDataPool(env["storage"])
    pool.sync_data()
    DataPool().set_pool(pool)
