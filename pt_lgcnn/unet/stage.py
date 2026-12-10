from pt_lgcnn.config.yaml_parser import AppConfig, HoptParameters, MLStageConfig, UNetParameters
from pt_lgcnn.data.datasets import dataset_type
from pt_lgcnn.data.run_data import RunData
from pt_lgcnn.unet.model import Model
from pt_lgcnn.unet.training import build_model, prepare_data, training
from pt_lgcnn.utils import logging as log  # noqa: F401
from pt_lgcnn.utils.utils_args import load_yaml, save_yaml
from pathlib import Path

import optuna
from optuna.trial import TrialState


def _apply_model_parameter_defaults(args: dict, parameter: UNetParameters) -> None:
    """Fill training args from fixed ``model_parameters`` (non-hopt path)."""
    args["len_box"] = parameter.len_box
    args["skip_per_dir"] = parameter.skip_per_dir
    args["stride"] = parameter.stride
    args["dilation"] = parameter.dilation
    args["activation_fct"] = parameter.activation
    args["norm"] = parameter.norm
    args["repeat_inner"] = parameter.repeat_inner
    args["optimizer"] = parameter.optimizer
    args["bool_cutouts"] = parameter.bool_cutouts
    args["batchsize"] = parameter.batchsize
    args["depth"] = parameter.depth
    args["init_features"] = parameter.init_features
    args["kernel_size"] = parameter.kernel_size
    args["inputs"] = "".join(parameter.inputs)
    args["outputs"] = "".join(parameter.outputs)
    args["train_loss"] = parameter.train_loss


def load_trained_model(
    model_dir: Path, stage_name: str, parameter: UNetParameters, device: str
) -> tuple[Model, list[str]]:
    """The trained U-Net in ``model_dir`` (a hopt trial folder uses its own parameters) and its input keys."""
    args = {"stage": stage_name}
    _apply_model_parameter_defaults(args, parameter)
    trial_params = model_dir / "trial_params.yaml"
    if trial_params.is_file():
        args.update({k: v for k, v in load_yaml(trial_params).items() if k != "trial_number"})
    info = load_yaml(model_dir / "info.yaml")
    model = build_model(args, len(info["Inputs"]), len(info["Labels"]))
    model.load(model_dir, device)
    model.eval()
    return model, list(args["inputs"])


def _suggest_hopt_params(trial: optuna.Trial, hopt: HoptParameters) -> dict:
    """Sample one Optuna trial from YAML ``hopt_parameters``."""
    return {
        "len_box": trial.suggest_categorical("len_box", hopt.len_box),
        "skip_per_dir": trial.suggest_categorical("skip_per_dir", hopt.skip_per_dir),
        "stride": trial.suggest_categorical("stride", hopt.stride),
        "dilation": trial.suggest_categorical("dilation", hopt.dilation),
        "activation_fct": trial.suggest_categorical("activation_fct", hopt.activation),
        "norm": trial.suggest_categorical("norm", hopt.norm),
        "repeat_inner": trial.suggest_categorical("repeat_inner", hopt.repeat_inner),
        "optimizer": trial.suggest_categorical("optimizer", hopt.optimizer),
        "bool_cutouts": trial.suggest_categorical("bool_cutouts", hopt.bool_cutouts),
        "batchsize": trial.suggest_categorical("batchsize", hopt.batchsize),
        "depth": trial.suggest_categorical("depth", hopt.depth),
        "init_features": trial.suggest_categorical("init_features", hopt.init_features),
        "kernel_size": trial.suggest_categorical("kernel_size", hopt.kernel_size),
        "inputs": trial.suggest_categorical("inputs", ["".join(item) for item in hopt.inputs]),
        "outputs": trial.suggest_categorical("outputs", ["".join(item) for item in hopt.outputs]),
        "train_loss": trial.suggest_categorical("train_loss", hopt.train_loss),
    }


def _trial_folder_name(trial_number: int, params: dict) -> str:
    """Readable per-trial directory under stage3/ (keeps all combinations inspectable)."""
    parts = [f"trial_{trial_number:04d}"]
    for key, prefix in (
        ("depth", "d"),
        ("init_features", "f"),
        ("kernel_size", "k"),
        ("batchsize", "bs"),
        ("norm", "n"),
        ("train_loss", "loss"),
    ):
        if key in params and params[key] is not None:
            parts.append(f"{prefix}{params[key]}")
    return "_".join(parts)


def stage_cnn(
    config: AppConfig,
    stage_config: MLStageConfig,
    stage_name: str,
    mode: str,
    data: RunData,
    destination: Path,
) -> Path:
    """Train / test / hopt the U-Net of ``stage_name`` in ``destination``; returns the folder of the model to use
    (``destination``, or the best trial for hopt)."""
    run_configuration = config.run_configuration
    physical_parameters = config.general_configuration.physical_parameters
    args = {
        "stage": stage_name,
        "case": mode,
        "seed": run_configuration.seed,
        "model": destination,
        "visualize_epochs": stage_config.general.visualize_epochs,
        "render_images": stage_config.general.visualize,
        "destination": destination,
        "epochs": stage_config.training.epochs,
        "datapoints": config.general_configuration.datapoints,
        "device": run_configuration.device,
        "scheduler": stage_config.training,
        "ambient_temperature_C": physical_parameters.ambient_temperature_C,
        "temperature_spread_C": physical_parameters.temperature_spread_C,
        "dataset_type": dataset_type(physical_parameters),
    }
    prepared: dict[tuple[str, str], tuple] = {}  # (inputs, outputs) -> prepare_data, shared by the hopt trials

    def run_training(run_args: dict) -> float:
        key = (run_args["inputs"], run_args["outputs"])
        if key not in prepared:
            prepared[key] = prepare_data(run_args, data)
        return training(run_args, *prepared[key])

    args["destination"].mkdir(parents=True, exist_ok=True)

    if mode == "hopt":
        if stage_config.hopt_parameters is None:
            raise ValueError(f"{stage_name}: mode 'hopt' requires general_configuration.{stage_name}.hopt_parameters")

        hopt = stage_config.hopt_parameters
        study_dir = args["destination"]
        log.info(f"Optuna study directory: {study_dir}")
        study = optuna.create_study(
            direction="minimize",
            storage=f"sqlite:///{study_dir}/optuna_study.db",
            study_name=f"{run_configuration.run_name}_{stage_name}",
            load_if_exists=True,
        )

        def run_hopt(trial: optuna.Trial) -> float:
            args_copy = args.copy()
            args_copy["case"] = "train"

            suggested = _suggest_hopt_params(trial, hopt)
            args_copy.update(suggested)

            trial_dir = study_dir / _trial_folder_name(trial.number, suggested)
            args_copy["destination"] = trial_dir
            args_copy["model"] = trial_dir
            trial_dir.mkdir(parents=True, exist_ok=True)

            save_yaml({"trial_number": trial.number, **suggested}, trial_dir / "trial_params.yaml")
            log.info(f"Trial {trial.number} → {trial_dir.name}")

            val_loss = run_training(args_copy)
            save_yaml(
                {"trial_number": trial.number, "val_loss": val_loss, **suggested},
                trial_dir / "trial_result.yaml",
            )
            return float(val_loss)

        study.optimize(run_hopt, n_trials=hopt.n_trials)

        pruned_trials = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
        complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])

        log.info("Study statistics: ")
        log.info(f"  Pruned trials: {len(pruned_trials)}")
        log.info(f"  Complete trials: {len(complete_trials)}")
        log.info(f"  Number of finished trials: {len(study.trials)}")

        if study.best_trial is not None:
            best = study.best_trial
            log.info("Best trial:")
            log.info(f"  Value: {best.value}")
            log.info("  Params:")
            for key, value in best.params.items():
                log.info(f"    {key}: {value}")
            save_yaml(
                {
                    "trial_number": best.number,
                    "val_loss": best.value,
                    "params": best.params,
                    "folder": _trial_folder_name(best.number, best.params),
                },
                study_dir / "best_trial.yaml",
            )
            return study_dir / _trial_folder_name(best.number, best.params)
        return study_dir
    else:
        _apply_model_parameter_defaults(args, stage_config.model_parameters)
        run_training(args)
    return args["model"]
