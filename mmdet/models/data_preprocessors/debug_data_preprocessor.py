'''wchong
@File    :   data_preprocessors.py
在数据预处理之后、模型前向之前可视化检查数据
'''

import os
import random

import cv2
import numpy as np
import torch
from mmengine.dist import get_rank

from mmdet.registry import MODELS
from .data_preprocessor import DetDataPreprocessor


@MODELS.register_module()
class DebugDetDataPreprocessor(DetDataPreprocessor):
    """DetDataPreprocessor with random bbox visualization.

    This saves images after the normal DetDataPreprocessor has processed them,
    which means the saved images are very close to the actual model input.
    """

    def __init__(
        self,
        *args,
        debug_enable=True,
        debug_out_dir='work_dirs/debug_model_input',
        debug_prob=0.001,
        debug_max_images=100,
        debug_crop_to_img_shape=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.debug_enable = debug_enable
        self.debug_out_dir = debug_out_dir
        self.debug_prob = debug_prob
        self.debug_max_images = debug_max_images
        self.debug_crop_to_img_shape = debug_crop_to_img_shape
        self.debug_save_idx = 0

        if self.debug_enable:
            os.makedirs(self.debug_out_dir, exist_ok=True)

    def forward(self, data, training=False):
        data = super().forward(data, training=training)

        if self.debug_enable:
            self._maybe_save_debug_image(data)

        return data

    def _maybe_save_debug_image(self, data):
        if get_rank() != 0:
            return

        if random.random() > self.debug_prob:
            return

        inputs = data.get('inputs', None)
        data_samples = data.get('data_samples', None)

        if inputs is None or data_samples is None:
            return

        if not isinstance(inputs, torch.Tensor):
            return

        if inputs.ndim != 4:
            return

        batch_size = inputs.shape[0]
        if batch_size == 0:
            return

        sample_idx = random.randint(0, batch_size - 1)

        img_tensor = inputs[sample_idx].detach().cpu()
        data_sample = data_samples[sample_idx]

        img = self._tensor_to_image(img_tensor)

        if self.debug_crop_to_img_shape:
            img_shape = data_sample.metainfo.get('img_shape', None)
            if img_shape is not None:
                img_h, img_w = img_shape[:2]
                img = img[:img_h, :img_w]

        gt_instances = getattr(data_sample, 'gt_instances', None)
        if gt_instances is not None and hasattr(gt_instances, 'bboxes'):
            bboxes = gt_instances.bboxes

            if hasattr(bboxes, 'tensor'):
                bboxes = bboxes.tensor

            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()

            labels = None
            if hasattr(gt_instances, 'labels'):
                labels = gt_instances.labels
                if isinstance(labels, torch.Tensor):
                    labels = labels.detach().cpu().numpy()

            self._draw_bboxes(img, bboxes, labels)

        self._draw_meta_info(img, data_sample)

        save_name = f'{self.debug_save_idx % self.debug_max_images:03d}.jpg'
        save_path = os.path.join(self.debug_out_dir, save_name)

        cv2.imwrite(save_path, img)

        self.debug_save_idx += 1

    def _tensor_to_image(self, img_tensor):
        """Convert normalized CHW tensor to uint8 HWC image."""

        img = img_tensor.float()

        mean = getattr(self, 'mean', None)
        std = getattr(self, 'std', None)

        if mean is not None and std is not None:
            mean = mean.detach().cpu()
            std = std.detach().cpu()
            img = img * std + mean

        img = img.permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 255).astype(np.uint8)

        # If bgr_to_rgb=True was used in preprocessing, convert RGB back to BGR
        # for cv2.imwrite.
        if getattr(self, '_channel_conversion', False):
            img = img[..., ::-1]

        img = np.ascontiguousarray(img)

        return img

    @staticmethod
    def _draw_bboxes(img, bboxes, labels=None):
        if bboxes is None or len(bboxes) == 0:
            return

        h, w = img.shape[:2]

        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox[:4]

            x1 = int(round(max(0, min(x1, w - 1))))
            y1 = int(round(max(0, min(y1, h - 1))))
            x2 = int(round(max(0, min(x2, w - 1))))
            y2 = int(round(max(0, min(y2, h - 1))))

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            if labels is not None:
                text = str(int(labels[i]))
                cv2.putText(
                    img,
                    text,
                    (x1, max(y1 - 4, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

    @staticmethod
    def _draw_meta_info(img, data_sample):
        img_path = data_sample.metainfo.get('img_path', '')
        ori_shape = data_sample.metainfo.get('ori_shape', None)
        img_shape = data_sample.metainfo.get('img_shape', None)
        pad_shape = data_sample.metainfo.get('pad_shape', None)

        text_lines = []

        if img_path:
            text_lines.append(os.path.basename(img_path))

        if ori_shape is not None:
            text_lines.append(f'ori: {ori_shape}')

        if img_shape is not None:
            text_lines.append(f'img: {img_shape}')

        if pad_shape is not None:
            text_lines.append(f'pad: {pad_shape}')

        y = 18
        for text in text_lines:
            cv2.putText(
                img,
                text,
                (5, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
            y += 18