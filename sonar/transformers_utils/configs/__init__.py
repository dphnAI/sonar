# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model configs may be defined in this directory for the following reasons:

- There is no configuration file defined by HF Hub or Transformers library.
- There is a need to override the existing config to support Sonar.
- The HF model_type isn't recognized by the Transformers library but can
  be mapped to an existing Transformers config, such as
  deepseek-ai/DeepSeek-V3.2-Exp.
"""

from __future__ import annotations

import importlib

_CLASS_TO_MODULE: dict[str, str] = {
    "Alpamayo2SuperConfig": "sonar.transformers_utils.configs.alpamayo2_super",
    "BagelConfig": "sonar.transformers_utils.configs.bagel",
    "BailingMoeV3TextConfig": "sonar.transformers_utils.configs.bailing_moe_v3_vl",
    "BailingMoeV3VisionConfig": "sonar.transformers_utils.configs.bailing_moe_v3_vl",
    "BailingMoeV3VLConfig": "sonar.transformers_utils.configs.bailing_moe_v3_vl",
    "BeamConfig": "sonar.transformers_utils.configs.beam",
    "ChatGLMConfig": "sonar.transformers_utils.configs.chatglm",
    "ColUltraVBertConfig": "sonar.transformers_utils.configs.colultravbert",
    "ColQwen3Config": "sonar.transformers_utils.configs.colqwen3",
    "OpsColQwen3Config": "sonar.transformers_utils.configs.colqwen3",
    "Qwen3VLNemotronEmbedConfig": "sonar.transformers_utils.configs.colqwen3",
    "DeepseekVLV2Config": "sonar.transformers_utils.configs.deepseek_vl2",
    "DeepseekV41Config": "sonar.transformers_utils.configs.deepseek_v41",
    "DoryConfig": "sonar.transformers_utils.configs.dory",
    "Dots3NoteConfig": "sonar.transformers_utils.configs.dots3_note",
    "K3DSparkConfig": "sonar.transformers_utils.configs.k3_dspark",
    "DotsOCRConfig": "sonar.transformers_utils.configs.dotsocr",
    "EAGLEConfig": "sonar.transformers_utils.configs.eagle",
    "FunAudioChatConfig": "sonar.transformers_utils.configs.funaudiochat",
    "FunAudioChatAudioEncoderConfig": "sonar.transformers_utils.configs.funaudiochat",
    "HYV4Config": "sonar.transformers_utils.configs.hy_v4",
    "HYV4FlashConfig": "sonar.models.hy_v4_flash.configs",
    "HYV4FlashVLConfig": "sonar.models.hy_v4_flash.configs",
    "HYV4VLConfig": "sonar.transformers_utils.configs.hy_v4",
    "HYV4VLVisionConfig": "sonar.transformers_utils.configs.hy_v4",
    "IsaacConfig": "sonar.transformers_utils.configs.isaac",
    # RWConfig is for the original tiiuae/falcon-40b(-instruct) and
    # tiiuae/falcon-7b(-instruct) models. Newer Falcon models will use the
    # `FalconConfig` class from the official HuggingFace transformers library.
    "RWConfig": "sonar.transformers_utils.configs.falcon",
    "MiDashengLMConfig": "sonar.transformers_utils.configs.midashenglm",
    "MingV3ASRConfig": "sonar.transformers_utils.configs.ming_v3_asr",
    "MiniMaxM3MTPConfig": "sonar.transformers_utils.configs.minimax_m3",
    "Moondream3Config": "sonar.transformers_utils.configs.moondream3",
    "Moondream3TextConfig": "sonar.transformers_utils.configs.moondream3",
    "Moondream3VisionConfig": "sonar.transformers_utils.configs.moondream3",
    "Nemotron3_5TranscribeConfig": ("sonar.transformers_utils.configs.nemotron3_5_transcribe"),
    "MoonViTConfig": "sonar.transformers_utils.configs.moonvit",
    "KimiLinearConfig": "sonar.transformers_utils.configs.kimi_linear",
    "KimiVLConfig": "sonar.transformers_utils.configs.kimi_vl",
    "Lfm3Config": "sonar.transformers_utils.configs.lfm3",
    "Lfm3AudioConfig": "sonar.transformers_utils.configs.lfm3_audio",
    "Lfm3OmniConfig": "sonar.transformers_utils.configs.lfm3_omni",
    "Lfm3VlConfig": "sonar.transformers_utils.configs.lfm3_vl",
    "Lfm3VlVisionConfig": "sonar.transformers_utils.configs.lfm3_vl",
    "MuseSparkTextConfig": "sonar.transformers_utils.configs.muse_spark",
    "MuseSparkVisionConfig": "sonar.transformers_utils.configs.muse_spark",
    "MuseSparkAudioConfig": "sonar.transformers_utils.configs.muse_spark",
    "MuseSparkDSparkConfig": "sonar.transformers_utils.configs.muse_spark",
    "MuseSparkConfig": "sonar.transformers_utils.configs.muse_spark",
    "KimiK3Config": "sonar.transformers_utils.configs.kimi_k3",
    "KimiK3VisionConfig": "sonar.transformers_utils.configs.kimi_k3",
    "NemotronLabsDiffusionConfig": ("sonar.transformers_utils.configs.nemotron_labs_diffusion"),
    "OpenVLAConfig": "sonar.transformers_utils.configs.openvla",
    "OvisConfig": "sonar.transformers_utils.configs.ovis",
    "PixelShuffleSiglip2VisionConfig": "sonar.transformers_utils.configs.isaac",
    "RadioConfig": "sonar.transformers_utils.configs.radio",
    "RicursiveConfig": "sonar.transformers_utils.configs.ricursive",
    "SpeculatorsConfig": "sonar.transformers_utils.configs.speculators",
    "UltravoxConfig": "sonar.transformers_utils.configs.ultravox",
    "UnlimitedOCRConfig": "sonar.transformers_utils.configs.unlimited_ocr",
    "Step3VLConfig": "sonar.transformers_utils.configs.step3_vl",
    "Step3VisionEncoderConfig": "sonar.transformers_utils.configs.step3_vl",
    "Step3TextConfig": "sonar.transformers_utils.configs.step3_vl",
    "PerceptionEncoderConfig": "sonar.transformers_utils.configs.step5",
    "Step5Config": "sonar.transformers_utils.configs.step5",
    "Step5VLConfig": "sonar.transformers_utils.configs.step5",
    "FlintConfig": "sonar.models.flint.configs",
    "InklingModelConfig": "sonar.models.inkling.configs",
    "InklingAudioConfig": "sonar.models.inkling.configs",
    "InklingVisionConfig": "sonar.models.inkling.configs",
    "InklingMMConfig": "sonar.models.inkling.configs",
    "Inkling2ModelConfig": "sonar.models.inkling2.configs",
    "Inkling2MMConfig": "sonar.models.inkling2.configs",
    # Upstream Transformers classes registered in _CONFIG_REGISTRY
    "DeepseekV3Config": "transformers",
    "HyperCLOVAXConfig": "transformers",
    "Kimi_K25Config": "transformers",
    "MiniMaxM3VLConfig": "transformers",
    "Step3p7TextConfig": "transformers",
}

__all__ = [
    "Alpamayo2SuperConfig",
    "BagelConfig",
    "BailingMoeV3TextConfig",
    "BailingMoeV3VisionConfig",
    "BailingMoeV3VLConfig",
    "BeamConfig",
    "ChatGLMConfig",
    "ColUltraVBertConfig",
    "ColQwen3Config",
    "OpsColQwen3Config",
    "Qwen3VLNemotronEmbedConfig",
    "DeepseekVLV2Config",
    "DeepseekV3Config",
    "DoryConfig",
    "Dots3NoteConfig",
    "K3DSparkConfig",
    "DotsOCRConfig",
    "EAGLEConfig",
    "FunAudioChatConfig",
    "FunAudioChatAudioEncoderConfig",
    "HYV4Config",
    "HyperCLOVAXConfig",
    "IsaacConfig",
    "RWConfig",
    "MiDashengLMConfig",
    "MingV3ASRConfig",
    "MiniMaxM3MTPConfig",
    "MiniMaxM3VLConfig",
    "NemotronLabsDiffusionConfig",
    "Moondream3Config",
    "Moondream3TextConfig",
    "Moondream3VisionConfig",
    "Nemotron3_5TranscribeConfig",
    "MoonViTConfig",
    "KimiLinearConfig",
    "KimiVLConfig",
    "Kimi_K25Config",
    "Lfm3Config",
    "Lfm3AudioConfig",
    "Lfm3OmniConfig",
    "Lfm3VlConfig",
    "Lfm3VlVisionConfig",
    "MuseSparkTextConfig",
    "MuseSparkVisionConfig",
    "MuseSparkAudioConfig",
    "MuseSparkDSparkConfig",
    "MuseSparkConfig",
    "KimiK3Config",
    "KimiK3VisionConfig",
    "OpenVLAConfig",
    "OvisConfig",
    "PixelShuffleSiglip2VisionConfig",
    "RadioConfig",
    "RicursiveConfig",
    "SpeculatorsConfig",
    "UltravoxConfig",
    "UnlimitedOCRConfig",
    "Step3VLConfig",
    "Step3VisionEncoderConfig",
    "Step3TextConfig",
    "Step3p7TextConfig",
    "PerceptionEncoderConfig",
    "Step5Config",
    "Step5VLConfig",
    "FlintConfig",
    "InklingModelConfig",
    "InklingAudioConfig",
    "InklingVisionConfig",
    "InklingMMConfig",
    "Inkling2ModelConfig",
    "Inkling2MMConfig",
]


def __getattr__(name: str):
    if name in _CLASS_TO_MODULE:
        module_name = _CLASS_TO_MODULE[name]
        module = importlib.import_module(module_name)
        return getattr(module, name)

    raise AttributeError(f"module 'configs' has no attribute '{name}'")


def __dir__():
    return sorted(list(__all__))
