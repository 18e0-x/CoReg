

from collections import OrderedDict
from typing import List, Optional, Tuple
import pandas as pd


def _parse_target_channel(
    target_channel: Optional[List], num_columns: int
) -> List[int]:
    if target_channel is None:
        return list(range(num_columns))

    target_columns = []
    for item in target_channel:
        if isinstance(item, int):
            actual_index = item if item >= 0 else num_columns + item
            if 0 <= actual_index < num_columns:
                target_columns.append(actual_index)
            else:
                raise IndexError(
                    f"target_channel configuration error: Column index {item} is out of range (total columns: {num_columns})."
                )
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            start, end = item
            start = start if start >= 0 else num_columns + start
            end = end if end >= 0 else num_columns + end

            if not (0 <= start < num_columns):
                raise IndexError(
                    f"target_channel configuration error: Slice start index {item[0]} is out of range (total columns: {num_columns})."
                )
            if not (0 <= end <= num_columns):
                raise IndexError(
                    f"target_channel configuration error: Slice end index {item[1]} is out of range (total columns: {num_columns})."
                )
            if start > end:
                raise ValueError(
                    f"target_channel configuration error: Slice start index {start} is greater than end index {end}."
                )

            slice_indices = list(range(start, end))
            target_columns.extend(slice_indices)
        else:
            raise ValueError(
                f"target_channel configuration error: Invalid configuration item {item}."
            )

    target_columns_unique = list(OrderedDict.fromkeys(target_columns))
    return target_columns_unique


def split_channel(
    df: pd.DataFrame, target_channel: Optional[List] = None
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    num_columns = df.shape[1]

    target_columns = _parse_target_channel(target_channel, num_columns)

    if target_channel is not None:
        all_columns = set(range(num_columns))
        exog_columns = sorted(all_columns - set(target_columns))
    else:
        exog_columns = []

    target_df = df.iloc[:, target_columns]
    exog_df = (
        df.iloc[:, exog_columns] if exog_columns else None
    )
    return target_df, exog_df


def split_time(data: pd.DataFrame, index: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    return data.iloc[:index, :], data.iloc[index:, :]
