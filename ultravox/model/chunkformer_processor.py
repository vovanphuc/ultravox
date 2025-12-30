"""
ChunkFormer Audio Processor for Ultravox.

This module provides an audio processor for ChunkFormer that extracts
mel-spectrogram features compatible with the ChunkFormer encoder.

The processor uses the same feature extraction parameters as ChunkFormer:
- Sample rate: 16kHz
- Frame length: 25ms
- Frame shift: 10ms
- Mel bins: 80
- Global CMVN normalization
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi
from huggingface_hub import hf_hub_download


class ChunkFormerFeatureExtractor:
    """
    Feature extractor for ChunkFormer that produces 80-bin mel filterbank features.

    This matches the feature extraction used by ChunkFormer during training:
    - 80 mel filterbank coefficients
    - 25ms frame length
    - 10ms frame shift
    - 16kHz sample rate
    - Global CMVN normalization
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        frame_length_ms: int = 25,
        frame_shift_ms: int = 10,
        dither: float = 0.0,  # Set to 0 for inference, 1.0 for training
        preemphasis_coefficient: float = 0.97,
        remove_dc_offset: bool = True,
        window_type: str = "povey",
        model_id: str = "khanhld/chunkformer-rnnt-large-vie",
    ):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.frame_length_ms = frame_length_ms
        self.frame_shift_ms = frame_shift_ms
        self.dither = dither
        self.preemphasis_coefficient = preemphasis_coefficient
        self.remove_dc_offset = remove_dc_offset
        self.window_type = window_type
        self.model_id = model_id

        # Calculate hop length in samples (for compatibility with Ultravox)
        self.hop_length = int(sample_rate * frame_shift_ms / 1000)
        self.win_length = int(sample_rate * frame_length_ms / 1000)

        # Load CMVN statistics
        self._load_cmvn_stats()

    def _load_cmvn_stats(self):
        """Load global CMVN statistics from the model."""
        try:
            cmvn_path = hf_hub_download(
                repo_id=self.model_id,
                filename="global_cmvn",
            )
            with open(cmvn_path, 'r') as f:
                cmvn_data = json.load(f)

            frame_num = cmvn_data['frame_num']
            mean_stat = np.array(cmvn_data['mean_stat'], dtype=np.float32)
            var_stat = np.array(cmvn_data['var_stat'], dtype=np.float32)

            # Compute mean and std
            self.cmvn_mean = mean_stat / frame_num
            variance = var_stat / frame_num - self.cmvn_mean ** 2
            self.cmvn_std = np.sqrt(np.maximum(variance, 1e-10))

            logging.info(f"Loaded CMVN stats from {cmvn_path}")
        except Exception as e:
            logging.warning(f"Could not load CMVN stats: {e}. Using no normalization.")
            self.cmvn_mean = None
            self.cmvn_std = None

    def apply_cmvn(self, features: torch.Tensor) -> torch.Tensor:
        """Apply global CMVN normalization to features.

        Args:
            features: Tensor of shape (time, n_mels) or (batch, time, n_mels)

        Returns:
            CMVN-normalized features
        """
        if self.cmvn_mean is None or self.cmvn_std is None:
            return features

        mean = torch.tensor(self.cmvn_mean, dtype=features.dtype, device=features.device)
        std = torch.tensor(self.cmvn_std, dtype=features.dtype, device=features.device)

        return (features - mean) / std

    def __call__(
        self,
        raw_speech: Union[np.ndarray, List[np.ndarray], torch.Tensor, List[torch.Tensor]],
        sampling_rate: Optional[int] = None,
        padding: str = "longest",
        pad_to_multiple_of: Optional[int] = None,
        truncation: bool = False,
        max_length: Optional[int] = None,
        return_attention_mask: bool = True,
        return_tensors: str = "pt",
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Extract mel filterbank features from raw audio.

        Args:
            raw_speech: Raw audio waveform(s) as numpy array or torch tensor.
                       Can be a single audio or a list of audios.
            sampling_rate: The sampling rate of the input audio.
            padding: Padding strategy - "longest" pads to longest in batch.
            pad_to_multiple_of: Pad to a multiple of this value.
            truncation: Whether to truncate long sequences.
            max_length: Maximum length for truncation.
            return_attention_mask: Whether to return attention mask.
            return_tensors: Return type - "pt" for PyTorch tensors.

        Returns:
            Dictionary with:
                - input_features: Mel filterbank features [batch, time, n_mels]
                - attention_mask: Mask indicating valid positions
        """
        # Handle single audio vs batch
        if isinstance(raw_speech, (np.ndarray, torch.Tensor)):
            if isinstance(raw_speech, np.ndarray):
                raw_speech = torch.from_numpy(raw_speech)
            if raw_speech.dim() == 1:
                raw_speech = [raw_speech]
            else:
                raw_speech = [raw_speech[i] for i in range(raw_speech.shape[0])]
        else:
            raw_speech = [
                torch.from_numpy(s) if isinstance(s, np.ndarray) else s
                for s in raw_speech
            ]

        # Resample if needed
        if sampling_rate is not None and sampling_rate != self.sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sampling_rate, new_freq=self.sample_rate
            )
            raw_speech = [resampler(s.float()) for s in raw_speech]

        # Extract features for each audio
        features_list = []
        lengths = []

        for waveform in raw_speech:
            # Ensure float and correct shape
            waveform = waveform.float()
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)  # [1, time]

            # Extract mel filterbank features using Kaldi-compatible method
            # This matches ChunkFormer's feature extraction
            fbank = kaldi.fbank(
                waveform,
                sample_frequency=self.sample_rate,
                frame_length=self.frame_length_ms,
                frame_shift=self.frame_shift_ms,
                num_mel_bins=self.n_mels,
                dither=self.dither,
                preemphasis_coefficient=self.preemphasis_coefficient,
                remove_dc_offset=self.remove_dc_offset,
                window_type=self.window_type,
            )

            # Apply global CMVN normalization (critical for ChunkFormer!)
            fbank = self.apply_cmvn(fbank)

            features_list.append(fbank)
            lengths.append(fbank.shape[0])

        # Pad to longest
        max_len = max(lengths)
        if pad_to_multiple_of is not None:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

        # Pad features and create attention mask
        padded_features = []
        attention_mask = []

        for fbank, length in zip(features_list, lengths):
            if fbank.shape[0] < max_len:
                padding_size = max_len - fbank.shape[0]
                fbank = torch.nn.functional.pad(fbank, (0, 0, 0, padding_size))

            padded_features.append(fbank)

            # Create attention mask
            mask = torch.zeros(max_len, dtype=torch.long)
            mask[:length] = 1
            attention_mask.append(mask)

        # Stack into batch
        input_features = torch.stack(padded_features, dim=0)  # [batch, time, n_mels]
        # Transpose to [batch, n_mels, time] to match Whisper format expected by Ultravox
        input_features = input_features.transpose(1, 2)  # [batch, n_mels, time]
        attention_mask = torch.stack(attention_mask, dim=0)  # [batch, time]

        result = {
            "input_features": input_features,
        }

        if return_attention_mask:
            result["attention_mask"] = attention_mask

        return result

    @property
    def model_input_names(self) -> List[str]:
        """Return the names of the model inputs."""
        return ["input_features", "attention_mask"]


class ChunkFormerProcessor:
    """
    Processor for ChunkFormer that combines feature extraction with tokenization.

    This is compatible with Ultravox's processor interface.
    """

    def __init__(
        self,
        feature_extractor: Optional[ChunkFormerFeatureExtractor] = None,
        sample_rate: int = 16000,
    ):
        self.feature_extractor = feature_extractor or ChunkFormerFeatureExtractor(
            sample_rate=sample_rate
        )
        self.sample_rate = sample_rate

        # For compatibility with Ultravox's UltravoxProcessor
        # This mimics the structure of WhisperProcessor
        self.hop_length = self.feature_extractor.hop_length

        # Alias for compatibility with code that accesses audio_processor.feature_extractor
        # This is needed because UltravoxProcessor accesses audio_processor.feature_extractor.hop_length
        self._feature_extractor_alias = self.feature_extractor

    @property
    def audio_processor(self):
        """Alias for compatibility."""
        return self

    # Make it behave like it has a feature_extractor attribute at module level
    def __getattr__(self, name):
        # This is called when attribute is not found normally
        if name == "feature_extractor":
            return self._feature_extractor_alias
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __call__(
        self,
        audio: Optional[Union[np.ndarray, List[np.ndarray], torch.Tensor]] = None,
        sampling_rate: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Process audio input.

        Args:
            audio: Raw audio waveform(s).
            sampling_rate: Sample rate of the input audio.
            **kwargs: Additional arguments passed to feature extractor.

        Returns:
            Dictionary with extracted features.
        """
        if audio is None:
            return {}

        return self.feature_extractor(
            raw_speech=audio,
            sampling_rate=sampling_rate or self.sample_rate,
            **kwargs,
        )

    @property
    def model_input_names(self) -> List[str]:
        """Return the names of the model inputs."""
        return self.feature_extractor.model_input_names

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        """Create processor (no pretrained weights needed, uses fixed parameters)."""
        return cls(**kwargs)

    def save_pretrained(self, save_directory: str, **kwargs):
        """
        Save processor configuration to directory.

        Since ChunkFormerProcessor uses fixed parameters (no learned weights),
        we just save a config file for reproducibility.
        """
        import json
        import os

        os.makedirs(save_directory, exist_ok=True)

        config = {
            "processor_class": "ChunkFormerProcessor",
            "sample_rate": self.sample_rate,
            "n_mels": self.feature_extractor.n_mels,
            "frame_length_ms": self.feature_extractor.frame_length_ms,
            "frame_shift_ms": self.feature_extractor.frame_shift_ms,
            "hop_length": self.hop_length,
        }

        config_path = os.path.join(save_directory, "preprocessor_config.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

        return [config_path]
