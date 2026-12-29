from typing import Optional, Dict, NoReturn

import pandas as pd


class Dataset:

    def __init__(self):
        self._metadata = None
        self._data_dict = {}

    @property
    def metadata(self) -> Optional[pd.DataFrame]:
        return self._metadata

    def set_data(
        self,
        data_dict: Optional[Dict[str, pd.DataFrame]] = None,
        metadata: Optional[pd.DataFrame] = None,
    ) -> NoReturn:
        new_metadata = metadata if metadata is not None else self._metadata
        new_data_dict = data_dict if data_dict is not None else self._data_dict

        self._validate_data(new_data_dict, new_metadata)

        self._metadata = new_metadata
        self._data_dict = new_data_dict

    def _validate_data(
        self, data_dict: Dict[str, pd.DataFrame], metadata: Optional[pd.DataFrame]
    ) -> NoReturn:
        pass

    def update_data(self, inc_data_dict: Dict[str, pd.DataFrame]) -> NoReturn:
        self._validate_update_data(inc_data_dict)
        self._data_dict.update(inc_data_dict)

    def _validate_update_data(self, inc_data_dict: Dict[str, pd.DataFrame]) -> NoReturn:
        pass

    def clear_data(self) -> NoReturn:
        self._metadata = None
        self._data_dict = {}

    def get_series(self, name: str) -> Optional[pd.DataFrame]:
        return self._data_dict.get(name, None)

    def get_series_meta_info(self, name: str) -> Optional[pd.Series]:
        if name not in self._data_dict:
            return None
        if self._metadata is None or name not in self._metadata.index:
            return None
        return self._metadata.loc[name]

    def has_series(self, name: str) -> bool:
        return name in self._data_dict

    def has_series_meta_info(self, name: str) -> bool:
        return (
            self.has_series(name)
            and self._metadata is not None
            and name in self._metadata.index
        )

    def get_state(self) -> Dict:
        return {
            "metadata": self._metadata,
            "data_dict": self._data_dict,
        }

    def set_state(self, state: Dict) -> NoReturn:
        self._metadata = state["metadata"]
        self._data_dict = state["data_dict"]
