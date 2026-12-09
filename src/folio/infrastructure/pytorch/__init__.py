"""PyTorch DeepLabV3 inference, model registry, and segmentation loss adapters."""

from folio.infrastructure.pytorch.loss_metrics import (
    ComboSegmentationLoss,
    SegmentationMetric,
    convert_2_onehot,
    intermediate_metric_calculation,
)
from folio.infrastructure.pytorch.model_registry import (
    DEFAULT_BACKBONE,
    MODEL_SPECS,
    get_available_device,
    get_model_stats,
    load_segmentation_model,
    prepare_training_model,
)
from folio.infrastructure.pytorch.segmenter import (
    DATASET_MEAN,
    DATASET_STD,
    PyTorchSegmentationEngine,
    image_preprocess_transforms,
)

__all__ = [
    "DATASET_MEAN",
    "DATASET_STD",
    "DEFAULT_BACKBONE",
    "MODEL_SPECS",
    "ComboSegmentationLoss",
    "PyTorchSegmentationEngine",
    "SegmentationMetric",
    "convert_2_onehot",
    "get_available_device",
    "get_model_stats",
    "image_preprocess_transforms",
    "intermediate_metric_calculation",
    "load_segmentation_model",
    "prepare_training_model",
]
