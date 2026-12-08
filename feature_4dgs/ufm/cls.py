import contextlib

import torch
import torch.nn.functional as F
from uniception.models.prediction_heads.base import PredictionHeadInput
from uniflowmatch.models.ufm import UniFlowMatchClassificationRefinement

from feature_3dgs.uniception import UniCeptionExtractor

from .extractor import UFMSequenceExtractor


class UFMCLSSequenceExtractor(UFMSequenceExtractor):
    """Info-sharing features with the released classification map appended.

    Encoder and info sharing stay with :class:`UFMSequenceExtractor`. Each
    view then follows ``UniFlowMatchClassificationRefinement.forward``: the
    first returned encoder layer is concatenated with the final info-sharing
    map, ``classification_head`` pixel-shuffles that to the canvas, and the
    U-Net features of the same prepared RGB are fused with ``conv1``, ReLU,
    and ``conv2``. That dense map is ``pixel_unshuffle``d back onto the token
    grid and concatenated after the parent channels.
    """

    def __init__(self, encoder: UniCeptionExtractor, model: UniFlowMatchClassificationRefinement) -> None:
        if not model.use_unet_feature or model.feature_combine_method != "conv":
            raise ValueError(
                "UFMCLSSequenceExtractor requires the released conv fusion of "
                "classification features and U-Net features"
            )
        super().__init__(encoder, model.info_sharing)
        self.classification_head = model.classification_head
        self.unet_feature = model.unet_feature
        self.conv1 = model.conv1
        self.conv2 = model.conv2
        self.classification_head.eval()
        self.unet_feature.eval()
        self.conv1.eval()
        self.conv2.eval()
        self._feature_dim += int(self.conv2.out_channels) * self.patch_size * self.patch_size

    @torch.no_grad()
    def encode_image_pairs(self, image0: torch.Tensor, image1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return parent tokens with the unshuffled classification map appended."""
        shared0, shared1 = super().encode_image_pairs(image0, image1)
        encoder_dim = int(self.encoder.feature_dim)
        info_dim = int(self.info_sharing.dim)
        classification_input = torch.stack((
            torch.cat((shared0[:encoder_dim], shared0[-info_dim:])),
            torch.cat((shared1[:encoder_dim], shared1[-info_dim:])),
        ))
        prepared0 = self.encoder.prepare(image0)
        prepared1 = self.encoder.prepare(image1)
        if prepared1.shape[-2:] != prepared0.shape[-2:]:
            prepared1 = F.interpolate(prepared1, size=prepared0.shape[-2:], mode="bilinear", align_corners=False, antialias=True)
        images = torch.cat((prepared0, prepared1))
        if images.is_cuda:
            unet_context = torch.autocast("cuda", dtype=torch.bfloat16)
            head_context = torch.autocast("cuda", dtype=torch.float32)
        else:
            unet_context = contextlib.nullcontext()
            head_context = contextlib.nullcontext()
        with unet_context:
            unet_features = self.unet_feature(images)
        with head_context:
            classification_features = self.classification_head(
                PredictionHeadInput(last_feature=classification_input),
            ).decoded_channels
            classification_features = self.conv2(F.relu(self.conv1(
                torch.cat((classification_features, unet_features.float()), dim=1),
            )))
        classification_tokens = F.pixel_unshuffle(classification_features.float(), self.patch_size)
        return (
            torch.cat((shared0, classification_tokens[0]), dim=0).contiguous(),
            torch.cat((shared1, classification_tokens[1]), dim=0).contiguous(),
        )

    def to(self, device) -> "UFMCLSSequenceExtractor":
        super().to(device)
        self.classification_head = self.classification_head.to(device)
        self.unet_feature = self.unet_feature.to(device)
        self.conv1 = self.conv1.to(device)
        self.conv2 = self.conv2.to(device)
        self.classification_head.eval()
        self.unet_feature.eval()
        self.conv1.eval()
        self.conv2.eval()
        return self
