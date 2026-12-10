"""
Stage3: U-Net priors + raw channels -> temperature (modes train / test / hopt / finetune).

Outputs in results/<run>/stage3/: model.pt, info.yaml, measurements.yaml, plot specs (see `unet.stage.stage_cnn`).
"""

from pt_lgcnn.config.yaml_parser import AppConfig
from pt_lgcnn.data.run_data import RunData
from pt_lgcnn.unet.stage import stage_cnn


def run(config: AppConfig, mode: str) -> None:
    stage_cnn(
        config,
        config.general_configuration.stage3,
        "stage3",
        mode,
        RunData.from_config(config, mode),
        config.paths.results / config.run_configuration.run_name / "stage3",
    )
