"""YOLOX-Tiny Global + CN 1-class license plate detector (640x640, Apache-2.0).

Preserves 100% compatibility with existing ``vb-runtime`` YOLOX contract:
  - Input: ``images`` ``FLOAT32 [1, 3, 640, 640]``, BGR 0-255, top-left letterbox pad 114
  - Output: ``output`` ``FLOAT32 [1, 8400, 6]``, ``num_classes=1``, ``strides=[8, 16, 32]``
  - Export: opset 11, ``decode_in_inference=False``

Trained on CCPD (MIT, train-only) + Open Images V7 ``Vehicle registration plate``
(CC BY 2.0 images / CC BY 4.0 bbox annotations, train-only), warm-started from
Apache-2.0 ``plate_det_yolox_tiny_640`` weights (or official ``yolox_tiny.pth``).
"""
import os

from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self):
        super().__init__()

        # --- Model: YOLOX-Tiny, 1 class (plate) ---
        self.depth = 0.33
        self.width = 0.375
        self.num_classes = 1
        self.exp_name = os.environ.get("PLATE_DET_EXP_NAME", "yolox_tiny_plate_global")

        # --- Data (COCO layout built by training/build_global_det_dataset.py) ---
        self.data_dir = os.environ.get(
            "PLATE_DET_DATA_DIR",
            "/content/data/plate_det_global",
        )
        self.train_ann = "instances_train2017.json"
        self.val_ann = os.environ.get("PLATE_DET_VAL_ANN", "instances_val2017.json")
        self.test_ann = self.val_ann
        self.train_name = "train2017"
        self.val_name = "val2017"
        self.test_name = "val2017"
        self.data_num_workers = int(os.environ.get("PLATE_DET_WORKERS", 4))
        self.output_dir = os.environ.get(
            "PLATE_DET_OUTPUT_DIR",
            "/content/outputs",
        )

        # --- Input size: static 640x640 ---
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.multiscale_range = 0

        # --- Augmentations: preserve full color diversity (white/yellow/light/blue/green plates) ---
        self.mosaic_prob = float(os.environ.get("PLATE_DET_MOSAIC_PROB", 0.5))
        self.mixup_prob = float(os.environ.get("PLATE_DET_MIXUP_PROB", 0.0))
        self.hsv_prob = 1.0
        self.flip_prob = 0.5
        self.degrees = 10.0
        self.translate = 0.1
        self.mosaic_scale = (0.4, 1.6)
        self.mixup_scale = (0.5, 1.5)
        self.shear = 2.0
        self.enable_mixup = self.mixup_prob > 0.0

        # --- Fine-tuning schedule (warm-start from plate_det_yolox_tiny_640) ---
        self.max_epoch = int(os.environ.get("PLATE_DET_MAX_EPOCH", 24))
        self.no_aug_epochs = int(os.environ.get("PLATE_DET_NO_AUG_EPOCHS", 6))
        self.warmup_epochs = 2
        self.basic_lr_per_img = float(os.environ.get("PLATE_DET_LR_PER_IMG", 0.005 / 64.0))
        self.scheduler = "yoloxwarmcos"
        self.min_lr_ratio = 0.05
        self.weight_decay = 5e-4
        self.momentum = 0.9
        self.ema = True

        self.print_interval = 50
        self.eval_interval = int(os.environ.get("PLATE_DET_EVAL_INTERVAL", 3))
        self.save_history_ckpt = False

        # --- Evaluation ---
        self.test_conf = 0.01
        self.nmsthre = 0.65
