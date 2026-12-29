import functools
import json
import logging
import traceback
from typing import Callable, Tuple, List, Generator

import pandas as pd
import tqdm

from ts_benchmark.evaluation.evaluator import Evaluator
from ts_benchmark.evaluation.strategy import STRATEGY
from ts_benchmark.evaluation.strategy.constants import FieldNames
from ts_benchmark.evaluation.strategy.strategy import Strategy
from ts_benchmark.models import ModelFactory
from ts_benchmark.utils.parallel import ParallelBackend, TaskResult

logger = logging.getLogger(__name__)


def _safe_execute(fn: Callable, args: Tuple, get_default_result: Callable):
    try:
        return fn(*args)
    except Exception as e:
        log = f"{traceback.format_exc()}\n{e}"
        return get_default_result(**{FieldNames.LOG_INFO: log})


class EvalResult:

    def __init__(
        self,
        strategy: Strategy,
        result_list: List[TaskResult],
        model_factory: ModelFactory,
        series_list: List[str],
    ):
        self.result_list = result_list
        self.strategy = strategy
        self.model_factory = model_factory
        self.series_list = series_list

    def collect(self) -> Generator[pd.DataFrame, None, None]:
        collector = self.strategy.get_collector()
        min_interval = (
            0 if len(self.result_list) < 100 else 0.1
        )
        for i, result in enumerate(
            tqdm.tqdm(
                self.result_list,
                desc=f"collecting {self.model_factory.model_name}",
                mininterval=min_interval,
            )
        ):
            collector.add(
                _safe_execute(
                    result.result,
                    (),
                    functools.partial(
                        self.strategy.get_default_result,
                        **{FieldNames.FILE_NAME: self.series_list[i]},
                    ),
                )
            )
            if collector.get_size() > 100000:
                result_df = build_result_df(
                    collector.collect(), self.model_factory, self.strategy
                )
                yield result_df
                collector.reset()

        if collector.get_size() > 0:
            result_df = build_result_df(
                collector.collect(), self.model_factory, self.strategy
            )
            yield result_df


def eval_model(
    model_factory: ModelFactory, series_list: list, evaluation_config: dict
) -> EvalResult:
    strategy_class = STRATEGY.get(evaluation_config["strategy_args"]["strategy_name"])
    if strategy_class is None:
        raise RuntimeError("strategy_class is none")

    metric = evaluation_config["metrics"]
    if metric == "all":
        metric = list(strategy_class.accepted_metrics())
    elif isinstance(metric, (str, dict)):
        metric = [metric]

    metric = [
        {"name": metric_info} if isinstance(metric_info, str) else metric_info
        for metric_info in metric
    ]

    invalid_metrics = [
        m.get("name")
        for m in metric
        if m.get("name") not in strategy_class.accepted_metrics()
    ]
    if invalid_metrics:
        raise RuntimeError(
            "The evaluation index to be evaluated does not exist: {}".format(
                invalid_metrics
            )
        )

    evaluator = Evaluator(metric)

    strategy = strategy_class(evaluation_config["strategy_args"], evaluator)

    eval_backend = ParallelBackend()
    result_list = []
    for series_name in tqdm.tqdm(
        series_list, desc=f"scheduling {model_factory.model_name}"
    ):
        result_list.append(
            eval_backend.schedule(strategy.execute, (series_name, model_factory))
        )

    return EvalResult(strategy, result_list, model_factory, series_list)


def build_result_df(
    result_list: List, model_factory: ModelFactory, strategy: Strategy
) -> pd.DataFrame:
    result_df = pd.DataFrame(result_list, columns=strategy.field_names)
    if FieldNames.MODEL_PARAMS not in result_df.columns:
        result_df.insert(
            0,
            FieldNames.MODEL_PARAMS,
            json.dumps(model_factory.model_hyper_params, sort_keys=True),
        )
    result_df.insert(0, FieldNames.STRATEGY_ARGS, strategy.get_config_str())
    result_df.insert(0, FieldNames.MODEL_NAME, model_factory.model_name)

    missing_fields = set(FieldNames.all_fields()) - set(result_df.columns)
    if missing_fields:
        raise ValueError(
            "These required fields are missing in the result df: {}".format(
                missing_fields
            )
        )
    return result_df
