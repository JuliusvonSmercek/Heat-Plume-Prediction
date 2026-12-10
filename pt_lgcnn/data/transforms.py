"""Min / max normalization of the channels, as described by an info.yaml dict (norm ``Rescale`` or ``None``)."""

from pt_lgcnn.utils import logging as log  # noqa: F401


class NormalizeTransform:
    def __init__(self, info: dict, out_range: tuple[float, float] = (0, 1)):
        self.info = info
        self.out_min, self.out_max = out_range

    def __call__(self, data, data_type="Inputs"):
        for _prop, stats in self.info[data_type].items():
            index = stats["index"]
            if index < data.shape[0]:
                self.__apply_norm(data, index, stats)
            else:
                log.warning(f"Index {index} might be in training data but not in this dataset")
        return data

    def reverse(self, data, data_type="Labels"):
        for _prop, stats in self.info[data_type].items():
            index = stats["index"]
            self.__reverse_norm(data, index, stats)
        return data

    def __apply_norm(self, data, index, stats):
        norm = stats["norm"]

        def rescale():
            delta = stats["max"] - stats["min"]
            if 0 == delta:
                raise ValueError("Cannot rescale data with zero range (max equals min).")
            data[index] = (data[index] - stats["min"]) / delta * (self.out_max - self.out_min) + self.out_min

        if norm == "Rescale":
            rescale()
        elif norm is None:
            pass
        else:
            raise ValueError(f"Normalization type '{stats['norm']}' not recognized")

    def __reverse_norm(self, data, index, stats):
        norm = stats["norm"]

        def rescale():
            delta = stats["max"] - stats["min"]
            data[index] = (data[index] - self.out_min) / (self.out_max - self.out_min) * delta + stats["min"]

        if norm == "Rescale":
            rescale()
        elif norm is None:
            pass
        else:
            raise ValueError(f"Normalization type '{stats['norm']}' not recognized")
