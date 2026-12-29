import importlib
import logging
from typing import Any, Union, Dict, Callable, List

from ts_benchmark.baselines import ADAPTER

logger = logging.getLogger(__name__)


def _import_attribute(attr_path: str) -> Any:
    package_name, name = attr_path.rsplit(".", 1)
    package = importlib.import_module(package_name)
    return getattr(package, name, None)


def import_model_info(model_path: str) -> Union[Dict, Callable]:
    model_info = _import_attribute(model_path)

    if not isinstance(model_info, (Dict, Callable)):
        raise ValueError(
            f"Unsupported model info with type {type(model_info).__name__}"
        )

    return model_info


def get_model_info(model_config: Dict) -> Union[Dict, Callable]:
    model_name_candidates = [
        (
            model_config["model_name"][7:]
            if model_config["model_name"].startswith("global.")
            else None
        ),
        "ts_benchmark.baselines." + model_config["model_name"],
        model_config["model_name"],
    ]
    model_name_candidates = list(filter(None, model_name_candidates))

    model_info = None
    for model_name in model_name_candidates:
        try:
            logger.info("Trying to load model %s", model_name)
            model_info = import_model_info(model_name)
        except (ImportError, AttributeError) as e:
            logger.info("Loading model %s failed", model_name)
            logger.info(f"Error: {e}")
            continue
        else:
            break

    adapter_name = model_config.get("adapter")
    if adapter_name is not None:
        if adapter_name not in ADAPTER:
            raise ValueError(f"Unknown adapter {adapter_name}")
        model_info = _import_attribute(ADAPTER[adapter_name])(model_info)

    return model_info


def get_model_hyper_params(
    recommend_model_hyper_params: Dict, required_hyper_params: Dict, model_config: Dict
) -> Dict:
    model_hyper_params = {
        arg_name: recommend_model_hyper_params[arg_std_name]
        for arg_name, arg_std_name in required_hyper_params.items()
        if arg_std_name in recommend_model_hyper_params
    }
    model_hyper_params.update(model_config.get("model_hyper_params", {}))
    missing_hp = set(required_hyper_params) - set(model_hyper_params)
    if missing_hp:
        raise ValueError("These hyper parameters are missing : {}".format(missing_hp))
    return model_hyper_params


class ModelFactory:

    def __init__(
        self,
        model_name: str,
        model_factory: Callable,
        model_hyper_params: dict,
    ):
        self.model_name = model_name
        self.model_factory = model_factory
        self.model_hyper_params = model_hyper_params

    def __call__(self) -> Any:
        return self.model_factory(**self.model_hyper_params)


def get_models(all_model_config: Dict) -> List[ModelFactory]:
    model_factory_list = []
    for model_config in all_model_config["models"]:
        model_info = get_model_info(model_config)
        fallback_model_name = model_config["model_name"].split(".")[-1]

        if isinstance(model_info, Dict):
            model_factory = model_info.get("model_factory")
            if model_factory is None:
                raise ValueError("model_factory is none")
            required_hyper_params = model_info.get("required_hyper_params", {})
            model_name = model_info.get("model_name", fallback_model_name)
        elif isinstance(model_info, Callable):
            model_factory = model_info
            required_hyper_params = {}
            if hasattr(model_factory, "required_hyper_params"):
                required_hyper_params = model_factory.required_hyper_params()
            model_name = fallback_model_name
        else:
            raise ValueError(f"Unexpected model info type {type(model_info).__name__}")

        model_hyper_params = get_model_hyper_params(
            all_model_config.get("recommend_model_hyper_params", {}),
            required_hyper_params,
            model_config,
        )
        model_factory_list.append(
            ModelFactory(model_name, model_factory, model_hyper_params)
        )
    return model_factory_list
