import gc
import multiprocessing
from pt_lgcnn.data.datasets import DataPoint, SimulationDatasetCuts, construct_dataloader, init_data
from pt_lgcnn.data.run_data import RunData
from pt_lgcnn.unet.losses import get_train_loss
from pt_lgcnn.unet.model import Model
from pt_lgcnn.unet.networks import UNet, UNetNoPad2
from pt_lgcnn.unet.trainer import Trainer
from pt_lgcnn.utils import logging as log  # noqa: F401
from pt_lgcnn.utils.utils_args import check_model_avail, load_yaml, save_yaml
from pt_lgcnn.visualization import visualize_inputs, visualize_outputs
from datetime import datetime

import torch
from torch.utils.data import DataLoader


def build_model(args: dict, in_channels: int, out_channels: int) -> Model:
    """stage1: padded ``UNet`` (velocity, same size as the input); stage3: ``UNetNoPad2`` (temperature)."""
    network = UNet if args["stage"] == "stage1" else UNetNoPad2
    log.info(f"Using {network.__name__} for {args['stage']}")
    return network(
        in_channels=in_channels,
        out_channels=out_channels,
        depth=args["depth"],
        init_features=args["init_features"],
        kernel_size=args["kernel_size"],
        stride=args["stride"],
        dilation=args["dilation"],
        activation=args["activation_fct"],
        norm=args["norm"],
        repeat_inner=args["repeat_inner"],
    ).float()


def prepare_data(args: dict, data: RunData) -> tuple[dict, dict[str, tuple[list, list]]]:
    """(info, {split: (inputs, labels)}) normalized: train + val for train / finetune, only test for test.

    Training normalizes with min / max over train + val (the test split is never read); finetune and test use the
    model's info.yaml.
    """
    datapoints = args["datapoints"]
    inputs, outputs = list(args["inputs"]), list(args["outputs"])
    if args["case"] in ["test", "finetune"]:
        check_model_avail(args)
        info = load_yaml(args["model"] / "info.yaml")
    else:
        info = data.build_info(sorted(set(datapoints.train) | set(datapoints.validation)), inputs, outputs)
    split_ids = {"test": datapoints.test} if args["case"] == "test" else {
        "train": datapoints.train, "val": datapoints.validation
    }
    splits = {split: data.normalized(ids, inputs, outputs, info) for split, ids in split_ids.items()}
    return info, splits


def training(args: dict, info: dict, splits: dict[str, tuple[list, list]]):
    multiprocessing.set_start_method("spawn", force=True)
    datasetType = args["dataset_type"]
    if args["case"] in ["train", "finetune"]:
        save_yaml(info, args["destination"] / "info.yaml")

    datasets = init_data(args, splits, info)
    dataloaders = {}
    if args["case"] == "test":
        # measurements.yaml always uses batch size 1 (L∞ / per-sample metrics)
        dataloaders["test"] = construct_dataloader(1, datasets["test"], shuffle=False)
    else:
        dataloaders["train"] = construct_dataloader(args["batchsize"], datasets["train"], shuffle=True, seed=args.get("seed"))
        # val runs on full fields: batch size 1 (a 2560² batch of 4 overflows the 32-bit conv index math;
        # equal-sized fields, so the mean over batches is the same loss)
        dataloaders["val"] = construct_dataloader(1, datasets["val"], shuffle=False)
    plot_splits = ["test"] if args["case"] == "test" else ["val"]
    first = next(iter(datasets.values()))

    # visualize only inputs (plot specs always; images if render_images)
    for split in plot_splits:
        visualize_inputs(
            datasetType,
            dataloaders[split],
            args,
            plot_path=args["destination"] / split,
            amount_datapoints_to_visu=1,
            pic_format="png",
            render=args.get("render_images", True),
        )

    model = build_model(args, first.input_channels, first.output_channels)
    model.to(args["device"])
    if args["case"] in ["test", "finetune"]:
        model.load(args["model"], args["device"])

    is_pretrained = args["case"] in ["finetune", "test"]
    val_loss = 9e9
    loss = get_train_loss(args["train_loss"])
    trainer = Trainer(model, loss_func=loss, finetune=is_pretrained)
    if args["case"] in ["train", "finetune"]:
        training_time = datetime.now()
        val_loss = trainer.train(datasetType, dataloaders["train"], dataloaders["val"], args)
        log.info("Training finished")

        # save model
        training_time = datetime.now() - training_time
        model.save(args["destination"])
        # Evaluate the train split on full fields (not cutouts), like val; the test split follows in mode test
        eval_dataloaders = dict(dataloaders)
        if type(datasets["train"]) is SimulationDatasetCuts:
            eval_dataloaders["train"] = DataLoader(DataPoint(*splits["train"], info), batch_size=1)
        trainer.save_metrics_separate_yaml(
            eval_dataloaders,
            args["destination"],
            args["device"],
            {
                "best_epoch": trainer.best_model_params["epoch"] if trainer.best_model_params is not None else -1,
                "no_params": model.num_of_params(),
                "max_epochs": args["epochs"],
                "training_time": training_time.total_seconds(),
            },
        )
    else:  # test: only the test split
        model.eval()
        trainer.save_metrics_separate_yaml(dataloaders, args["destination"], args["device"], {}, merge=True)

    # postprocessing, visualize only outputs (plot specs always; images if render_images)
    for split in plot_splits:
        visualize_outputs(
            datasetType,
            model,
            dataloaders[split],
            args,
            plot_path=args["destination"] / split,
            amount_datapoints_to_visu=1,
            pic_format="png",
            render=args.get("render_images", True),
        )

    for key in list(dataloaders):
        if hasattr(dataloaders[key], "_iterator") and dataloaders[key]._iterator is not None:
            try:
                dataloaders[key]._iterator._shutdown_workers()
            except Exception:
                pass  # Prevent error masking if they are already dead
        del dataloaders[key]
    gc.collect()

    # Clear up memory
    del model
    del datasets
    torch.cuda.empty_cache()

    return val_loss
