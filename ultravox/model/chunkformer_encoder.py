"""
ChunkFormer Encoder Wrapper for Ultravox.

This module provides a wrapper around the ChunkFormer Vietnamese ASR encoder
to make it compatible with Ultravox's audio tower interface.

ChunkFormer is a Masked Chunking Conformer model designed for long-form
speech transcription, introduced at ICASSP 2025.

Reference: https://huggingface.co/khanhld/chunkformer-rnnt-large-vie
"""

import dataclasses
import logging
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import transformers.modeling_outputs

try:
    from chunkformer import ChunkFormerModel
except ImportError:
    ChunkFormerModel = None
    logging.warning(
        "chunkformer package not installed. Install with: pip install chunkformer"
    )


@dataclasses.dataclass
class ChunkFormerConfig:
    """Configuration for ChunkFormer encoder."""

    # Model ID on HuggingFace Hub
    model_id: str = "khanhld/chunkformer-rnnt-large-vie"

    # Encoder output dimension (hidden size)
    hidden_size: int = 512

    # Input feature dimension (mel filterbank bins)
    input_size: int = 80

    # Number of encoder layers
    num_blocks: int = 12

    # Number of attention heads
    attention_heads: int = 4

    # Chunk processing parameters
    chunk_size: int = 64
    left_context_size: int = 128
    right_context_size: int = 128

    # Audio parameters
    sample_rate: int = 16000
    frame_length_ms: int = 25
    frame_shift_ms: int = 10
    num_mel_bins: int = 80

    # Subsampling factor of the encoder (conv layers downsample by 8x)
    subsampling_rate: int = 8

    # For compatibility with Ultravox
    _name_or_path: str = ""

    def __post_init__(self):
        if not self._name_or_path:
            self._name_or_path = self.model_id


class ChunkFormerEncoderWrapper(nn.Module):
    """
    Wrapper for ChunkFormer encoder to make it compatible with Ultravox's audio tower.

    This wrapper:
    1. Loads the ChunkFormer model from HuggingFace
    2. Extracts only the encoder component
    3. Provides a forward() method that returns BaseModelOutput
    4. Exposes hidden_size, max_context_length, and dtype properties

    The encoder expects mel-spectrogram features as input (80 bins) and outputs
    hidden states with dimension 512.

    Args:
        config: ChunkFormerConfig with model configuration
        model_id: HuggingFace model ID (overrides config.model_id if provided)
    """

    base_model_prefix = "encoder"
    _no_split_modules = ["ChunkFormerEncoderLayer"]

    def __init__(
        self,
        config: Optional[ChunkFormerConfig] = None,
        model_id: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()

        if ChunkFormerModel is None:
            raise ImportError(
                "chunkformer package is required. Install with: pip install chunkformer"
            )

        self.config = config or ChunkFormerConfig()
        if model_id:
            self.config.model_id = model_id
            self.config._name_or_path = model_id

        # Load ChunkFormer model
        logging.info(f"Loading ChunkFormer model from {self.config.model_id}")
        self._chunkformer = ChunkFormerModel.from_pretrained(self.config.model_id)

        # Extract encoder
        self._encoder = self._chunkformer.model.encoder

        # Update config from loaded model
        self.config.hidden_size = self._encoder.output_size()
        self.config.input_size = self._encoder.input_size
        self.config.num_blocks = self._encoder.num_blocks
        self.config.attention_heads = self._encoder.attention_heads

        # Set to eval mode by default (will be set to train during training)
        self._encoder.eval()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        *model_args,
        **kwargs,
    ) -> "ChunkFormerEncoderWrapper":
        """Load pretrained ChunkFormer encoder wrapper."""
        config = ChunkFormerConfig(model_id=pretrained_model_name_or_path)
        return cls(config=config, model_id=pretrained_model_name_or_path, **kwargs)

    @property
    def hidden_size(self) -> int:
        """Return the encoder output dimension."""
        return self.config.hidden_size

    @property
    def max_context_length(self) -> int:
        """
        Return the maximum context length in frames.

        ChunkFormer can handle very long audio via chunking, but we set a
        practical limit for memory management. This value represents frames
        after feature extraction (before encoder downsampling).

        For 10 minutes of audio at 16kHz with 10ms frame shift:
        10 * 60 * 1000 / 10 = 60000 frames

        After 8x subsampling: 60000 / 8 = 7500 frames
        """
        # Allow up to 10 minutes of audio (60000 frames before subsampling)
        return 60000

    @property
    def dtype(self) -> torch.dtype:
        """Return the model's dtype dynamically from parameters."""
        return next(self._encoder.parameters()).dtype

    def _get_feat_extract_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """
        Calculate output lengths after encoder processing.

        The ChunkFormer encoder uses depthwise striding convolutions that
        downsample the input by a factor of 8.
        """
        # Subsampling factor is 8 (three conv layers with stride 2)
        return (input_lengths + self.config.subsampling_rate - 1) // self.config.subsampling_rate

    def forward(
        self,
        input_features: torch.Tensor,
        audio_len: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = True,
        **kwargs,
    ) -> Union[Tuple, transformers.modeling_outputs.BaseModelOutput]:
        """
        Forward pass through the ChunkFormer encoder.

        Args:
            input_features: Mel-spectrogram features of shape (batch, time, n_mels)
                           or (batch, n_mels, time) - will be transposed if needed.
            audio_len: Audio lengths in frames (before subsampling).
            attention_mask: Not directly used; audio_len is used instead.
            output_attentions: Whether to output attention weights (not supported).
            output_hidden_states: Whether to output hidden states from all layers.
            return_dict: Whether to return BaseModelOutput or tuple.

        Returns:
            BaseModelOutput with last_hidden_state of shape (batch, time/8, 512)
        """
        # Ensure input is in (batch, time, features) format
        if input_features.dim() == 3:
            # Check if features are in (batch, features, time) format
            if input_features.shape[1] == self.config.num_mel_bins:
                # Transpose from (batch, n_mels, time) to (batch, time, n_mels)
                input_features = input_features.transpose(1, 2)
        elif input_features.dim() == 2:
            # Single sample: (time, features) -> (1, time, features)
            input_features = input_features.unsqueeze(0)

        batch_size = input_features.shape[0]
        seq_len = input_features.shape[1]

        # Compute input lengths if not provided
        if audio_len is None:
            if attention_mask is not None:
                audio_len = attention_mask.sum(dim=-1)
            else:
                audio_len = torch.full(
                    (batch_size,), seq_len, device=input_features.device, dtype=torch.long
                )

        # Move to correct device and dtype
        input_features = input_features.to(device=next(self._encoder.parameters()).device, dtype=self.dtype)

        # Ensure audio_len is on the same device
        audio_len = audio_len.to(device=input_features.device)

        # Use ChunkFormer's encode method which wraps forward_encoder
        hidden_states, output_lengths = self._chunkformer.encode(
            xs=input_features,
            xs_lens=audio_len,
            chunk_size=self.config.chunk_size,
            left_context_size=self.config.left_context_size,
            right_context_size=self.config.right_context_size,
        )

        if not return_dict:
            return (hidden_states,)

        return transformers.modeling_outputs.BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=None,  # Could be implemented if needed
            attentions=None,  # ChunkFormer doesn't expose attention weights easily
        )

    def train(self, mode: bool = True):
        """Set training mode for the encoder."""
        super().train(mode)
        self._encoder.train(mode)
        return self

    def eval(self):
        """Set evaluation mode for the encoder."""
        return self.train(False)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing for memory efficiency."""
        if hasattr(self._encoder, "gradient_checkpointing"):
            self._encoder.gradient_checkpointing = True
        else:
            logging.warning("ChunkFormer encoder does not support gradient checkpointing")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        if hasattr(self._encoder, "gradient_checkpointing"):
            self._encoder.gradient_checkpointing = False
