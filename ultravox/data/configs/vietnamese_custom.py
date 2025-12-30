"""
Vietnamese Custom Dataset Configuration for Ultravox.

This module provides dataset configurations for custom Vietnamese long audio
datasets used with ChunkFormer + Qwen3 training.

To use your own dataset, update the `path` field with your HuggingFace dataset ID.
"""

from ultravox.data import types

# User templates for Vietnamese
VIETNAMESE_CONTINUATION_USER_TEMPLATE = f"Continue the following Vietnamese text using less than 50 words:\n\n{types.AUDIO_PLACEHOLDER}"
VIETNAMESE_TRANSCRIPTION_USER_TEMPLATE = f"Repeat the following Vietnamese text without any explanation: {types.AUDIO_PLACEHOLDER}"

# QA/Instruction-following templates (Audio + Question → Answer)
VIETNAMESE_QA_USER_TEMPLATE = f"{types.AUDIO_PLACEHOLDER}\n\n{{{{question}}}}"
VIETNAMESE_INSTRUCTION_USER_TEMPLATE = f"{types.AUDIO_PLACEHOLDER}\n\n{{{{instruction}}}}"

# Base configuration for Vietnamese custom datasets
VIETNAMESE_CUSTOM_BASE = types.DatasetConfig(
    name="vietnamese-custom-base",
    path=None,  # User should set this to their HuggingFace dataset ID
    subset=None,
    splits=[],
    audio_field="audio",  # Default audio column name
    transcript_template="{{transcription}}",  # Default transcription column
    user_template_args={"transcript_language": "Vietnamese"},
)


# Vietnamese custom long audio continuation dataset
# This is the main dataset for training with ChunkFormer + Qwen3
VIETNAMESE_CUSTOM_CONTINUATION = types.DatasetConfig(
    name="vietnamese-custom-continuation",
    base="vietnamese-custom-base",
    path="YOUR_HUGGINGFACE_DATASET_ID",  # CHANGE THIS to your dataset
    subset=None,
    splits=[
        types.DatasetSplitConfig(name="train", num_samples=-1),  # -1 = use all
        types.DatasetSplitConfig(name="validation", num_samples=500),
    ],
    user_template=VIETNAMESE_CONTINUATION_USER_TEMPLATE,
    assistant_template="{{transcription}}",  # Column containing text to continue
    audio_field="audio",  # Column containing audio
    transcript_template="{{transcription}}",
    user_template_args={"transcript_language": "Vietnamese"},
)


# Vietnamese custom transcription dataset (if you need transcription task)
VIETNAMESE_CUSTOM_TRANSCRIPTION = types.DatasetConfig(
    name="vietnamese-custom-transcription",
    base="vietnamese-custom-base",
    path="YOUR_HUGGINGFACE_DATASET_ID",  # CHANGE THIS to your dataset
    subset=None,
    splits=[
        types.DatasetSplitConfig(name="train", num_samples=-1),
        types.DatasetSplitConfig(name="validation", num_samples=500),
        types.DatasetSplitConfig(name="test", num_samples=500),
    ],
    user_template=VIETNAMESE_TRANSCRIPTION_USER_TEMPLATE,
    assistant_template="{{transcription}}",
    audio_field="audio",
    transcript_template="{{transcription}}",
    user_template_args={"transcript_language": "Vietnamese"},
    eval_config=types.EvalConfig(
        metric="wer",
        args={"filter_non_vietnamese": True},
    ),
)


# Vietnamese QA dataset (Audio + Question → Answer)
# This is for instruction-following / question-answering tasks
VIETNAMESE_CUSTOM_QA = types.DatasetConfig(
    name="vietnamese-custom-qa",
    base="vietnamese-custom-base",
    path="./dataset/vietnamese_qa_hf_dataset",  # Local HuggingFace dataset
    subset=None,
    splits=[
        types.DatasetSplitConfig(name="train", num_samples=50293),
        types.DatasetSplitConfig(name="validation", num_samples=2647, split=types.DatasetSplit.VALIDATION),
        types.DatasetSplitConfig(name="test", num_samples=2647, split=types.DatasetSplit.TEST),
    ],
    user_template=VIETNAMESE_QA_USER_TEMPLATE,
    assistant_template="{{answer}}",  # Column containing the answer
    audio_field="audio",  # Column containing audio
    transcript_template="{{sentence}}",  # Full transcription for reference
    user_template_args={"transcript_language": "Vietnamese"},
)


# Vietnamese Instruction-following dataset (Audio + Instruction → Response)
VIETNAMESE_CUSTOM_INSTRUCTION = types.DatasetConfig(
    name="vietnamese-custom-instruction",
    base="vietnamese-custom-base",
    path="YOUR_HUGGINGFACE_DATASET_ID",  # CHANGE THIS to your dataset
    subset=None,
    splits=[
        types.DatasetSplitConfig(name="train", num_samples=-1),
        types.DatasetSplitConfig(name="validation", num_samples=500),
        types.DatasetSplitConfig(name="test", num_samples=500),
    ],
    user_template=VIETNAMESE_INSTRUCTION_USER_TEMPLATE,
    assistant_template="{{response}}",  # Column containing the response
    audio_field="audio",  # Column containing audio
    transcript_template="{{instruction}}",  # For reference
    user_template_args={"transcript_language": "Vietnamese"},
)


# All configs to register
configs = [
    VIETNAMESE_CUSTOM_BASE,
    VIETNAMESE_CUSTOM_CONTINUATION,
    VIETNAMESE_CUSTOM_TRANSCRIPTION,
    VIETNAMESE_CUSTOM_QA,
    VIETNAMESE_CUSTOM_INSTRUCTION,
]
