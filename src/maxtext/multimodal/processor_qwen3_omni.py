# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen3-Omni-specific preprocessing utilities for multimodal features.

Original implementation from HuggingFace: Qwen/Qwen3-Omni-30B-A3B-Instruct.
"""

import logging
import math
import os
import tempfile
from dataclasses import dataclass

import numpy as np
import jax
import jax.numpy as jnp
from PIL import Image

try:
  import decord  # pytype: disable=import-error
except ImportError:
  decord = None

from maxtext.multimodal import utils as mm_utils
from maxtext.utils import gcs_utils
from maxtext.utils import max_logging

# Image constants.
IMAGE_MEAN = 127.5  # Mean value for image normalization.
IMAGE_STD = 127.5  # Standard deviation for image normalization.
IMAGE_FACTOR = 28  # Resize factor for image dimensions (patch_size).
MIN_PIXELS = 4 * 28 * 28  # Minimum image pixels: 4 patches × patch_size².
MAX_PIXELS = 16384 * 28 * 28  # Maximum image pixels: 16384 patches × patch_size².
MAX_RATIO = 200  # Maximum allowed aspect ratio for images.

# Video constants.
VIDEO_MIN_PIXELS = 128 * 28 * 28  # Minimum video pixels: 128 patches × patch_size².
VIDEO_MAX_PIXELS = 768 * 28 * 28  # Maximum video pixels: 768 patches × patch_size².
VIDEO_TOTAL_PIXELS = 128000 * 28 * 28 * 0.9  # Total video pixels budget: 128000 patches × patch_size² × 0.9.
FRAME_FACTOR = 2  # Frame count must be divisible by this factor.
FPS = 2.0  # Default frames per second for video sampling.
FPS_MIN_FRAMES = 4  # Minimum number of frames to extract from video.
FPS_MAX_FRAMES = 768  # Maximum number of frames to extract from video.

# Audio constants.
SAMPLE_RATE = 16000  # Audio sampling rate in Hz.
N_FFT = 400  # Number of FFT points for spectrogram computation.
HOP_LENGTH = 160  # Number of samples between successive frames.
DITHER = 0.0  # Amount of dithering to apply to audio signal.

QWEN3_TEMPORAL_PATCH_SIZE = 2
QWEN3_OMNI_IMAGE_SIZE = 768


QWEN_SPECIAL_TOKEN_CONFIGS = {
    "qwen3-omni-30b-a3b": {
        "vision_start": 151652,  # <|vision_start|>
        "vision_end": 151653,  # <|vision_end|>
        "image_pad": 151655,  # <|image_pad|>
        "video_pad": 151656,  # <|video_pad|>
        "audio_start": 151669,  # <|audio_start|>
        "audio_end": 151670,  # <|audio_end|>
        "audio_pad": 151675,  # <|audio_pad|>
    },
    "qwen3.5": {
        "vision_start": 248053,  # <|vision_start|>
        "vision_end": 248054,  # <|vision_end|>
        "image_pad": 248056,  # <|image_pad|>
        "video_pad": 248057,  # <|video_pad|>
        "audio_start": 248070,  # <|audio_start|>
        "audio_end": 248071,  # <|audio_end|>
        "audio_pad": 248076,  # <|audio_pad|>
    },
}


class QwenTokens:
  """Helper class to manage special token IDs for Qwen models.

  Token attributes are set dynamically from QWEN_SPECIAL_TOKEN_CONFIGS, so adding a new
  token type only requires updating that dict — no changes here needed.
  """

  _DEFAULT_MODEL = "qwen3-omni-30b-a3b"

  vision_start: int | None = None
  vision_end: int | None = None
  image_pad: int | None = None
  video_pad: int | None = None
  audio_start: int | None = None
  audio_end: int | None = None
  audio_pad: int | None = None

  def __init__(self, config=None):
    # If config is None, will fall back to default Qwen3-Omni tokens.
    self.model_name = getattr(config, "model_name", None) or self._DEFAULT_MODEL
    # Match by prefix (e.g. "qwen3.5" covers qwen3.5 family), fall back to default.
    token_config = next(
        (v for k, v in QWEN_SPECIAL_TOKEN_CONFIGS.items() if self.model_name.startswith(k)),
        QWEN_SPECIAL_TOKEN_CONFIGS[self._DEFAULT_MODEL],
    )
    # Sets model-specific token attributes from QWEN_SPECIAL_TOKEN_CONFIGS above.
    self.__dict__.update(token_config)


@dataclass
class Qwen3OmniPreprocessorOutput(mm_utils.PreprocessorOutput):
  """Holds the output of Qwen3-Omni image preprocessor.

  Attributes:
    Inherited from `mm_utils.PreprocessorOutput`.
  """

  # Image attributes.
  num_images: int = 0
  pixel_values: None | np.ndarray = None
  pixel_grid_thw: None | np.ndarray = None
  # Video attributes.
  num_videos: int = 0
  video_values: None | np.ndarray = None
  video_grid_thw: None | np.ndarray = None
  video_second_per_grid: None | np.ndarray = None
  video_mask: None | np.ndarray = None
  # Audio attributes.
  num_audios: int = 0
  audio_values: None | np.ndarray = None
  audio_mask: None | np.ndarray = None
  audio_lengths: None | np.ndarray = None


def maybe_pad_video_values_to_max_grid(
    video_values: np.ndarray,
    video_grid_thw: np.ndarray,
    config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
  """Pad Qwen3-Omni video pixels to configured static grid limits when enabled.

  Args:
    video_values: Video pixels of shape (batch, channels, T*tps, H*patch, W*patch).
    video_grid_thw: Actual video grid with shape (1, 3), in Qwen grid units.
    config: Config carrying video_max_grid_t/h/w and ViT patch sizes.

  Returns:
    Tuple of:
    - padded video pixels, or the input when no max grid is configured
    - input grid_thw
    - pixel-level mask of shape (batch, 1, max_T*tps, max_H*patch, max_W*patch), or None
  """
  max_grid = (
      getattr(config, "video_max_grid_t", None),
      getattr(config, "video_max_grid_h", None),
      getattr(config, "video_max_grid_w", None),
  )
  if all(dim is None for dim in max_grid):
    return video_values, video_grid_thw, None
  if any(dim is None for dim in max_grid):
    raise ValueError("video_max_grid_t, video_max_grid_h, and video_max_grid_w must be set together.")
  if video_values.ndim != 5:
    raise ValueError(f"video_values must have shape (batch, channels, time, height, width), got {video_values.shape}.")

  max_t, max_h, max_w = (int(dim) for dim in max_grid)  # pyrefly: ignore[bad-argument-type]
  actual_t, actual_h, actual_w = (int(dim) for dim in video_grid_thw[0])
  if actual_t > max_t or actual_h > max_h or actual_w > max_w:
    raise ValueError(
        f"video grid {video_grid_thw[0].tolist()} exceeds max grid {(max_t, max_h, max_w)}. "
        "Scale or resize the video before padding."
    )

  temporal_patch_size = config.temporal_patch_size_for_vit
  patch_size = config.patch_size_for_vit
  max_t_px = max_t * temporal_patch_size
  max_h_px = max_h * patch_size
  max_w_px = max_w * patch_size

  padded_video_values = np.zeros(
      (video_values.shape[0], video_values.shape[1], max_t_px, max_h_px, max_w_px),
      dtype=video_values.dtype,
  )
  patch_elements = video_values.shape[1] * temporal_patch_size * patch_size * patch_size
  valid_patches = actual_t * actual_h * actual_w
  padded_video_values.reshape((video_values.shape[0], -1, patch_elements))[:, :valid_patches] = video_values.reshape(
      (video_values.shape[0], valid_patches, patch_elements)
  )

  video_mask = np.zeros((video_values.shape[0], 1, max_t_px, max_h_px, max_w_px), dtype=np.int32)
  mask_patch_elements = temporal_patch_size * patch_size * patch_size
  video_mask.reshape((video_values.shape[0], -1, mask_patch_elements))[:, :valid_patches] = 1

  return padded_video_values, video_grid_thw, video_mask


def downsample_video_mask_to_tokens(video_mask, config):
  """Reduces a Qwen3 pixel mask to the post-projector video-token mask.

  Example: with patch size `(2, 16, 16)`, spatial merge size `2`, and padded
  grid `(3, 4, 4)`, a pixel mask `[1, 1, 6, 64, 64]` becomes 48 patch-mask
  values and then 12 projected-token-mask values. A valid grid `(2, 2, 4)`
  marks the first `2 * 2 * 4 / 2**2 = 4` projected tokens as valid.
  """
  if video_mask is None:
    return None

  patch_elements = config.temporal_patch_size_for_vit * config.patch_size_for_vit**2
  patch_mask = video_mask.reshape(video_mask.shape[0], -1, patch_elements).max(axis=-1)
  merge_elements = config.spatial_merge_size_for_vit**2
  if patch_mask.shape[-1] % merge_elements:
    raise ValueError(
        f"Video patch-mask length {patch_mask.shape[-1]} must be divisible by spatial merge area {merge_elements}."
    )
  return patch_mask.reshape(patch_mask.shape[0], -1, merge_elements).max(axis=-1).astype(jnp.int32)


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 56 * 56,
    max_pixels: int = 14 * 14 * 4 * 1280,
    max_h_pixels: int | None = None,
    max_w_pixels: int | None = None,
):
  """Rescales the image so that the following conditions are met:

  1. Both dimensions (height and width) are divisible by 'factor'.

  2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].

  3. The aspect ratio of the image is maintained as closely as possible.

  4. (Optional) Neither dimension exceeds max_h_pixels / max_w_pixels. When either
     cap is exceeded, both dimensions are scaled down proportionally and re-aligned
     to 'factor'.

  """
  if max(height, width) / min(height, width) > MAX_RATIO:
    raise ValueError(
        f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}"
    )
  h_bar = round(height / factor) * factor
  w_bar = round(width / factor) * factor
  if h_bar * w_bar > max_pixels:
    beta = math.sqrt((height * width) / max_pixels)
    h_bar = max(factor, math.floor(height / beta / factor) * factor)
    w_bar = max(factor, math.floor(width / beta / factor) * factor)
  elif h_bar * w_bar < min_pixels:
    beta = math.sqrt(min_pixels / (height * width))
    h_bar = math.ceil(height * beta / factor) * factor
    w_bar = math.ceil(width * beta / factor) * factor
  # Apply per-dimension pixel caps, scaling down proportionally if either is exceeded.
  if (max_h_pixels is not None and h_bar > max_h_pixels) or (max_w_pixels is not None and w_bar > max_w_pixels):
    cap_h = max_h_pixels if max_h_pixels is not None else h_bar
    cap_w = max_w_pixels if max_w_pixels is not None else w_bar
    scale = min(cap_h / h_bar, cap_w / w_bar)
    h_bar = min(max(factor, round(h_bar * scale / factor) * factor), (cap_h // factor) * factor)
    w_bar = min(max(factor, round(w_bar * scale / factor) * factor), (cap_w // factor) * factor)
  return h_bar, w_bar


def pre_process_qwen3_image(image: np.ndarray | list[np.ndarray], config, force_resize=None):
  """Performs a bi-linear resize (with anti-aliasing) and normalizes the image."""
  patch_size = config.patch_size_for_vit
  merge_size = config.spatial_merge_size_for_vit
  temporal_patch_size = config.temporal_patch_size_for_vit
  resample_method = Image.BICUBIC

  images_in = [image] if isinstance(image, np.ndarray) else image
  images_out = []
  grids_thw = []

  for img in images_in:
    pil_img = Image.fromarray(img)
    if force_resize is not None:
      resized_height_2, resized_width_2 = force_resize
      resized_img_pil = pil_img.resize((resized_width_2, resized_height_2), resample=resample_method)
    else:
      # Qwen3-Omni performs one resize during fetch_image and another resize before patchify.
      resized_height_1, resized_width_1 = smart_resize(
          height=img.shape[0],
          width=img.shape[1],
          factor=IMAGE_FACTOR,
          min_pixels=MIN_PIXELS,
          max_pixels=MAX_PIXELS,
      )
      pil_img = pil_img.resize((resized_width_1, resized_height_1))
      resized_height_2, resized_width_2 = smart_resize(
          height=resized_height_1,
          width=resized_width_1,
          factor=patch_size * merge_size,
          min_pixels=MIN_PIXELS,
          max_pixels=MAX_PIXELS,
      )
      resized_img_pil = pil_img.resize((resized_width_2, resized_height_2), resample=resample_method)
    resized_img_np = np.array(resized_img_pil).astype(np.float32)

    img_np = mm_utils.normalize_images(resized_img_np, mean=IMAGE_MEAN, std=IMAGE_STD)
    img_np = np.permute_dims(img_np, (2, 0, 1))  # HWC to NCHW
    img_np = np.expand_dims(img_np, axis=(0, 1))  # add batch dimension
    img_np = np.repeat(img_np, temporal_patch_size, axis=1)  # add temporal dimension

    grid_t = 2 // temporal_patch_size
    grid_h, grid_w = resized_height_2 // patch_size, resized_width_2 // patch_size
    batch_size = img_np.shape[0]
    channel = img_np.shape[2]

    img_np = np.reshape(
        img_np,
        (
            batch_size,
            grid_t,
            temporal_patch_size,
            channel,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
        ),
    )
    img_np = np.permute_dims(img_np, (0, 1, 4, 7, 5, 8, 3, 2, 6, 9))  # HWC to CHW
    img_np = np.reshape(
        img_np, (batch_size, grid_t * grid_h * grid_w, channel * temporal_patch_size * patch_size * patch_size)
    )
    img_grid_thw = np.asarray([grid_t, grid_h, grid_w], dtype=np.int32)
    images_out.append(img_np)
    grids_thw.append(img_grid_thw)

  # Images are concatenated along the sequence dimension e.g. (seq1 + seq2, 1536)
  concatenated_images = np.concatenate([img[0] for img in images_out], axis=0)
  return concatenated_images, np.stack(grids_thw)


def calculate_video_frame_range(
    ele: dict,
    total_frames: int,
    video_fps: float,
) -> tuple[int, int, int]:
  """
  Calculate the start and end frame indices based on the given time range.

  Args:
      ele (dict): A dictionary containing optional 'video_start' and 'video_end' keys (in seconds).
      total_frames (int): Total number of frames in the video.
      video_fps (float): Frames per second of the video.

  Returns:
      tuple: A tuple containing (start_frame, end_frame, frame_count).

  Raises:
      ValueError: If input parameters are invalid or the time range is inconsistent.
  """
  if video_fps <= 0:
    raise ValueError("video_fps must be a positive number")
  if total_frames <= 0:
    raise ValueError("total_frames must be a positive integer")

  video_start = ele.get("video_start", None)
  video_end = ele.get("video_end", None)
  if video_start is None and video_end is None:
    return 0, total_frames - 1, total_frames

  max_duration = total_frames / video_fps
  # Process start frame
  if video_start is not None:
    video_start_clamped = max(0.0, min(video_start, max_duration))
    start_frame = math.ceil(video_start_clamped * video_fps)
  else:
    start_frame = 0
  # Process end frame
  if video_end is not None:
    video_end_clamped = max(0.0, min(video_end, max_duration))
    end_frame = math.floor(video_end_clamped * video_fps)
    end_frame = min(end_frame, total_frames - 1)
  else:
    end_frame = total_frames - 1

  # Validate frame order
  if start_frame >= end_frame:
    raise ValueError(
        # pyrefly: ignore[unbound-name]
        f"Invalid time range: Start frame {start_frame} (at {video_start_clamped if video_start is not None else 0}s) "
        f"exceeds end frame {end_frame} (at {video_end_clamped if video_end is not None else max_duration}s). "
        f"Video duration: {max_duration:.2f}s ({total_frames} frames @ {video_fps}fps)"
    )

  return start_frame, end_frame, end_frame - start_frame + 1


def smart_nframes(
    ele: dict,
    total_frames: int,
    video_fps: int | float,
) -> int:
  """Calculate the number of frames for video used for model inputs.

  Args:
      ele (dict): a dict contains the configuration of video.
          support either `fps` or `nframes`:
              - nframes: the number of frames to extract for model inputs.
              - fps: the fps to extract frames for model inputs.
                  - min_frames: the minimum number of frames of the video, only used when fps is provided.
                  - max_frames: the maximum number of frames of the video, only used when fps is provided.
      total_frames (int): the original total number of frames of the video.
      video_fps (int | float): the original fps of the video.

  Returns:
      int: the number of frames for video used for model inputs.
  """

  def round_by_factor(number: int, factor: int) -> int:
    """Returns the closest integer to 'number' that is divisible by 'factor'."""
    return round(number / factor) * factor

  def ceil_by_factor(number: int, factor: int) -> int:
    """Returns the smallest integer greater than or equal to 'number' that is divisible by 'factor'."""
    return math.ceil(number / factor) * factor

  def floor_by_factor(number: int, factor: int) -> int:
    """Returns the largest integer less than or equal to 'number' that is divisible by 'factor'."""
    return math.floor(number / factor) * factor

  assert not ("fps" in ele and "nframes" in ele), "Only accept either `fps` or `nframes`"
  if "nframes" in ele:
    nframes = round_by_factor(ele["nframes"], FRAME_FACTOR)
  else:
    fps = ele.get("fps", FPS)
    min_frames = ceil_by_factor(ele.get("min_frames", FPS_MIN_FRAMES), FRAME_FACTOR)
    max_frames = floor_by_factor(ele.get("max_frames", min(FPS_MAX_FRAMES, total_frames)), FRAME_FACTOR)
    nframes = total_frames / video_fps * fps
    if nframes > total_frames:
      max_logging.log(f"smart_nframes: nframes[{nframes}] > total_frames[{total_frames}]")
    nframes = min(max(nframes, min_frames), max_frames, total_frames)
    nframes = floor_by_factor(nframes, FRAME_FACTOR)
  if not FRAME_FACTOR <= nframes <= total_frames:
    raise ValueError(f"nframes should in interval [{FRAME_FACTOR}, {total_frames}], but got {nframes}.")
  return nframes


def _read_video_decord(video_path, video_start=0.0, video_end=None) -> tuple[np.ndarray, float]:
  """Read video using decord.VideoReader (torch-free version)

  Args:
    video: the path of video. support "file://", "http://", "https://" and local path.
    video_start: the start time of video.
    video_end: the end time of video.

  Returns:
      tuple: (numpy.ndarray with shape (T, C, H, W), sample_fps as float)

  Raises:
      FileNotFoundError: If the video file does not exist.
      RuntimeError: If the video file cannot be read.
  """
  if decord is None:
    raise ImportError("decord is required for video processing but not installed.")
  if not os.path.isfile(video_path):
    raise FileNotFoundError(f"Video file not found at path {video_path}. Please specify a valid video file path")
  video_config = {
      "video": video_path,
      "video_start": video_start,
      "video_end": video_end,
  }
  try:
    vr = decord.VideoReader(video_path)
    total_frames, video_fps = len(vr), vr.get_avg_fps()
    start_frame, end_frame, total_frames = calculate_video_frame_range(
        video_config,
        total_frames,
        video_fps,
    )
    nframes = smart_nframes(video_config, total_frames=total_frames, video_fps=video_fps)

    # Use numpy linspace instead of torch.linspace
    idx = np.linspace(start_frame, end_frame, nframes).round().astype(int).tolist()

    video = vr.get_batch(idx).asnumpy()
    # Convert from THWC to TCHW format using numpy
    video = np.transpose(video, (0, 3, 1, 2))

    sample_fps = nframes / max(total_frames, 1e-6) * video_fps
    return video, sample_fps
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.warning("Failed to read/decode video %s: %s. Using dummy video.", video_path, e)
    # Return dummy video: 4 frames of 224x224 black pixels
    # 224 is a multiple of 28 (patch_size * merge_size = 14 * 2 = 28)
    dummy_video = np.zeros((4, 3, 224, 224), dtype=np.uint8)
    return dummy_video, 2.0


def get_video_second_per_grid(sample_fps: float, temporal_patch_size: int) -> float:
  """Return elapsed seconds represented by one temporal video grid step."""
  if sample_fps <= 0:
    raise ValueError(f"sample_fps must be positive, got {sample_fps}.")
  return temporal_patch_size / sample_fps


def preprocess_video(video, config):
  """Preprocess the video for Qwen3-Omni model."""
  patch_size = config.patch_size_for_vit
  merge_size = config.spatial_merge_size_for_vit
  temporal_patch_size = config.temporal_patch_size_for_vit

  nframes, channel, height, width = video.shape
  max_pixels = max(min(VIDEO_MAX_PIXELS, VIDEO_TOTAL_PIXELS / nframes * FRAME_FACTOR), int(VIDEO_MIN_PIXELS * 1.05))
  max_grid_h = getattr(config, "video_max_grid_h", None)
  max_grid_w = getattr(config, "video_max_grid_w", None)
  max_h_pixels = int(max_grid_h) * patch_size if max_grid_h is not None else None
  max_w_pixels = int(max_grid_w) * patch_size if max_grid_w is not None else None
  resized_height_1, resized_width_1 = smart_resize(
      height,
      width,
      factor=IMAGE_FACTOR,
      min_pixels=VIDEO_MIN_PIXELS,
      max_pixels=max_pixels,
  )

  # First resize - using PIL to match HuggingFace behavior
  resized_frames = []
  for frame_idx in range(nframes):
    # Convert from CHW to HWC for PIL
    frame = np.transpose(video[frame_idx], (1, 2, 0))
    pil_frame = Image.fromarray(frame.astype(np.uint8))
    pil_frame = pil_frame.resize((resized_width_1, resized_height_1), Image.BICUBIC)
    # Keep as float32 to preserve values outside [0, 255] from interpolation
    resized_frames.append(np.array(pil_frame, dtype=np.float32))

  resized_video = np.stack(resized_frames)

  # Second resize
  resized_height_2, resized_width_2 = smart_resize(
      resized_height_1,
      resized_width_1,
      factor=patch_size * merge_size,
      min_pixels=VIDEO_MIN_PIXELS,
      max_pixels=VIDEO_MAX_PIXELS,
      max_h_pixels=max_h_pixels,
      max_w_pixels=max_w_pixels,
  )

  # Second resize - process each channel separately to preserve float values
  final_frames = []
  for frame in resized_video:
    channels = []
    for c in range(frame.shape[2]):
      # Process each channel separately using PIL 'F' mode (float32)
      channel_data = frame[:, :, c]
      pil_frame = Image.fromarray(channel_data, mode="F")
      pil_frame = pil_frame.resize((resized_width_2, resized_height_2), Image.BICUBIC)
      channels.append(np.array(pil_frame, dtype=np.float32))
    final_frames.append(np.stack(channels, axis=2))

  resized_video = np.stack(final_frames)
  # Convert back to TCHW format
  resized_video = np.transpose(resized_video, (0, 3, 1, 2))

  resized_height, resized_width = resized_height_2, resized_width_2
  resized_video = mm_utils.normalize_images(
      resized_video,
      mean=127.5,
      std=127.5,
  )
  resized_video = np.expand_dims(resized_video, axis=0)  # Add batch dimension
  batch_size, grid_t, channel = resized_video.shape[:3]
  grid_t = grid_t // temporal_patch_size
  grid_h, grid_w = resized_height // patch_size, resized_width // patch_size

  resized_video = np.reshape(
      resized_video,
      (
          batch_size,
          grid_t,
          temporal_patch_size,
          channel,
          grid_h // merge_size,
          merge_size,
          patch_size,
          grid_w // merge_size,
          merge_size,
          patch_size,
      ),
  )
  resized_video = np.permute_dims(resized_video, (0, 1, 4, 7, 5, 8, 3, 2, 6, 9))  # HWC to CHW
  resized_video = np.reshape(
      resized_video, (batch_size, grid_t * grid_h * grid_w, channel * temporal_patch_size * patch_size * patch_size)
  )
  processed_grid = np.asarray([[grid_t, grid_h, grid_w]], dtype=np.int32)

  return resized_video[0, :, :], processed_grid


def _np_extract_fbank_features(waveform_batch: np.ndarray) -> np.ndarray:
  """
  Compute the log-mel spectrogram of the provided audio, gives similar results to Whisper's original torch
  implementation with 1e-5 tolerance.
  """
  log_spec_batch = []
  mel_filters = mm_utils.mel_filter_bank(
      num_frequency_bins=1 + N_FFT // 2,
      num_mel_filters=128,
      min_frequency=0.0,
      max_frequency=8000.0,
      sampling_rate=SAMPLE_RATE,
      norm="slaney",
      mel_scale="slaney",
  )
  for waveform in waveform_batch:
    log_spec = mm_utils.spectrogram(
        waveform,
        mm_utils.window_function(N_FFT, "hann"),
        frame_length=N_FFT,
        hop_length=HOP_LENGTH,
        power=2.0,
        dither=0.0,
        mel_filters=mel_filters,
        log_mel="log10",
    )
    log_spec = log_spec[:, :-1]
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    log_spec_batch.append(log_spec)
  log_spec_batch = np.array(log_spec_batch)
  return log_spec_batch


def pre_process_audio_qwen3_omni(audio_array):
  """Preprocess audio for Qwen3-Omni model."""
  chunk_samples = 16000  # hop_length (160) * chunk_size (100)
  remainder = len(audio_array) % chunk_samples
  if remainder > 0:
    padding_size = chunk_samples - remainder
    audio_array = np.pad(audio_array, (0, padding_size), mode="constant")

  audio_features = np.expand_dims(audio_array, axis=0)  # Add batch dimension
  audio_features = _np_extract_fbank_features(audio_features)
  audio_features_mask = np.ones((audio_features.shape[0], audio_features.shape[2]), dtype=np.int32)
  return audio_features, audio_features_mask


def is_video_file(path):
  if not isinstance(path, str):
    return False
  video_extensions = (".mp4", ".avi", ".mkv", ".webm", ".mov", ".gif")
  return path.lower().endswith(video_extensions)


def preprocess_mm_data_qwen3_omni_for_training(images, config):
  """Preprocesses image(s) or video for Qwen3-Omni SFT training using model config constants."""
  is_video = False
  if isinstance(images, str) and is_video_file(images):
    is_video = True
  elif isinstance(images, list) and len(images) > 0 and isinstance(images[0], str) and is_video_file(images[0]):
    is_video = True

  if is_video:
    video_path = images
    if isinstance(video_path, list):
      if len(video_path) > 1:
        raise ValueError("Only 1 video per example is supported for now.")
      video_path = video_path[0]

    # Auto-assemble video directory from train or eval files
    video_dir = None
    if config.hf_train_files:
      video_dir = os.path.dirname(config.hf_train_files)
    elif config.hf_eval_files:
      video_dir = os.path.dirname(config.hf_eval_files)

    if video_dir:
      video_path = os.path.join(video_dir, video_path)

    is_gcs_video = video_path.startswith("gs://")
    temp_local_path = None

    if is_gcs_video:
      ext = os.path.splitext(video_path)[1]
      with tempfile.NamedTemporaryFile(suffix=ext, prefix="maxtext_video_sft_", delete=False) as temp_file:
        temp_local_path = temp_file.name

      max_logging.log(f"Downloading remote video {video_path} to temp local path {temp_local_path}...")
      try:
        bucket_name, prefix_name = gcs_utils.parse_gcs_bucket_and_prefix(video_path)
        storage_client = gcs_utils.storage.Client()
        bucket = storage_client.get_bucket(bucket_name)
        blob = bucket.blob(prefix_name)
        blob.download_to_filename(temp_local_path)
        video_path = temp_local_path
      except Exception as e:
        if os.path.exists(temp_local_path):
          os.remove(temp_local_path)
        raise RuntimeError(f"Failed to download video from GCS: {e}") from e
    else:
      if not os.path.exists(video_path):
        raw_path = images if isinstance(images, str) else images[0]
        if os.path.exists(raw_path):
          video_path = raw_path
        else:
          raise FileNotFoundError(f"Video file not found: {video_path} (original: {raw_path})")

    try:
      video_array, sample_fps = _read_video_decord(video_path)
    finally:
      if temp_local_path and os.path.exists(temp_local_path):
        max_logging.log(f"Cleaning up temp local video file {temp_local_path}...")
        os.remove(temp_local_path)
    video_processed, video_grid_thw = preprocess_video(video_array, config)
    video_values = np.reshape(
        video_processed,
        (
            1,
            config.num_channels_for_vit,
            config.temporal_patch_size_for_vit * video_grid_thw[0, 0],
            config.patch_size_for_vit * video_grid_thw[0, 1],
            config.patch_size_for_vit * video_grid_thw[0, 2],
        ),
    )
    video_values, video_grid_thw, video_mask = maybe_pad_video_values_to_max_grid(video_values, video_grid_thw, config)
    return Qwen3OmniPreprocessorOutput(
        num_videos=1,
        video_values=video_values,
        video_grid_thw=video_grid_thw,
        video_second_per_grid=np.asarray(
            [get_video_second_per_grid(sample_fps, config.temporal_patch_size_for_vit)], dtype=np.float32
        ),
        video_mask=video_mask,
    )
  else:
    images_in = [images] if isinstance(images, np.ndarray) else images
    if config.image_size_for_vit is None:
      force_resize = None
    elif isinstance(config.image_size_for_vit, (list, tuple)):
      force_resize = tuple(config.image_size_for_vit)
    else:
      force_resize = (config.image_size_for_vit, config.image_size_for_vit)
    pixel_values, pixel_grid_thw = pre_process_qwen3_image(images_in, config, force_resize=force_resize)
    pixel_values = np.reshape(
        pixel_values,
        (
            len(images_in),
            config.num_channels_for_vit,
            config.temporal_patch_size_for_vit * pixel_grid_thw[0, 0],
            config.patch_size_for_vit * pixel_grid_thw[0, 1],
            config.patch_size_for_vit * pixel_grid_thw[0, 2],
        ),
    )
    return Qwen3OmniPreprocessorOutput(
        num_images=len(images_in),
        pixel_values=pixel_values,
        pixel_grid_thw=pixel_grid_thw,
    )


def preprocess_mm_data_qwen3_omni(config):
  """Placeholder for multimodal data preprocessing."""
  processor_outputs = Qwen3OmniPreprocessorOutput()

  if config.image_path:
    images = [mm_utils.load_image_from_path(p) for p in config.image_path.split(",")]
    pixel_values, pixel_grid_thw = pre_process_qwen3_image(images, config)
    # Reshape to align with current Qwen3OmniMoeVisionEncoder, which carries grid_thw information
    pixel_values = np.reshape(
        pixel_values,
        (
            1,
            config.num_channels_for_vit,
            config.temporal_patch_size_for_vit * pixel_grid_thw[0, 0],
            config.patch_size_for_vit * pixel_grid_thw[0, 1],
            config.patch_size_for_vit * pixel_grid_thw[0, 2],
        ),
    )
    processor_outputs.pixel_values = pixel_values
    processor_outputs.pixel_grid_thw = pixel_grid_thw
    processor_outputs.num_images = len(images)

  if config.video_path:
    video_array, sample_fps = _read_video_decord(config.video_path)
    video_processed, video_grid_thw = preprocess_video(video_array, config)
    video_values = np.reshape(
        video_processed,
        (
            1,
            config.num_channels_for_vit,
            config.temporal_patch_size_for_vit * video_grid_thw[0, 0],
            config.patch_size_for_vit * video_grid_thw[0, 1],
            config.patch_size_for_vit * video_grid_thw[0, 2],
        ),
    )
    video_values, video_grid_thw, video_mask = maybe_pad_video_values_to_max_grid(video_values, video_grid_thw, config)
    processor_outputs.video_values = video_values
    processor_outputs.video_grid_thw = video_grid_thw
    processor_outputs.video_mask = video_mask
    processor_outputs.video_second_per_grid = np.asarray(
        [get_video_second_per_grid(sample_fps, config.temporal_patch_size_for_vit)], dtype=np.float32
    )
    processor_outputs.num_videos = 1  # Only one video for now.

  if config.video_path and config.use_audio_in_video:
    # TODO(hengtaoguo): add support for separate audio files. Now only extract audio from video files.
    mt_audio = mm_utils.load_audio(config.video_path, sample_rate=SAMPLE_RATE)
    mt_audio, mt_audio_mask = pre_process_audio_qwen3_omni(mt_audio)
    processor_outputs.audio_values = mt_audio
    processor_outputs.audio_mask = mt_audio_mask
    # Compute audio_lengths from audio_mask
    audio_mask_sum = np.sum(mt_audio_mask, axis=-1)
    audio_lengths = _get_feat_extract_output_lengths(audio_mask_sum)
    processor_outputs.audio_lengths = np.array(audio_lengths, dtype=np.int32)

  return processor_outputs


def add_extra_tokens_for_qwen3_omni(tokens, config, processor_output):
  """Add extra tokens for Qwen3-Omni multimodal sequences.

  Expands special tokens (<|image_pad|>, <|video_pad|>, <|audio_pad|>) into
  the correct number of placeholder tokens based on grid dimensions and merge size.

  For audio-in-video mode, interleaves audio and video tokens based on temporal ordering.

  Args:
    tokens: Input token sequence (1D array or list).
    image_grid_thw: Image dimensions (num_images, 3) with [temporal, height, width].
    video_grid_thw: Video dimensions (num_videos, 3) with [temporal, height, width].
    audio_lengths: Pre-computed audio token counts (num_audios,).
    spatial_merge_size: Number of patches merged spatially (e.g., 2 for 2x2→1).
    use_audio_in_video: If True, interleave audio and video tokens.
    second_per_grids: Time interval per temporal grid (num_videos,).
    position_id_per_seconds: Temporal granularity (tokens per second).

  Returns:
    Expanded token sequence with correct number of image/video/audio tokens.
  """
  image_grid_thw = getattr(processor_output, "pixel_grid_thw", None)
  video_grid_thw = getattr(processor_output, "video_grid_thw", None)
  audio_lengths = getattr(processor_output, "audio_lengths", None)
  second_per_grids = getattr(processor_output, "video_second_per_grid", None)
  spatial_merge_size = config.spatial_merge_size_for_vit
  position_id_per_seconds = config.position_id_per_seconds

  if not isinstance(tokens, np.ndarray):
    tokens = np.asarray(tokens)

  tokens = tokens.flatten()  # Ensure 1D

  # Get dynamic tokens based on config
  qwen_tokens = QwenTokens(config)

  # Merge lengths for computing number of tokens
  merge_length = spatial_merge_size**2

  # Convert to list for easier manipulation
  token_list = tokens.tolist()
  new_tokens = []

  image_idx = 0
  video_idx = 0
  audio_idx = 0

  i = 0
  while i < len(token_list):
    token = token_list[i]

    # Handle image tokens
    if token == qwen_tokens.image_pad and image_grid_thw is not None and image_idx < len(image_grid_thw):
      grid = image_grid_thw[image_idx]
      num_image_tokens = int((grid[0] * grid[1] * grid[2]) // merge_length)
      new_tokens.extend([qwen_tokens.image_pad] * num_image_tokens)
      image_idx += 1

    # Handle audio-in-video: <|vision_start|><|video_pad|><|vision_end|>
    elif (
        config.use_audio_in_video
        and token == qwen_tokens.vision_start
        and i + 2 < len(token_list)
        and token_list[i + 1] == qwen_tokens.video_pad
        and token_list[i + 2] == qwen_tokens.vision_end
        and video_grid_thw is not None
        and video_idx < len(video_grid_thw)
    ):

      if audio_lengths is None or audio_idx >= len(audio_lengths):
        raise ValueError("audio_lengths required for audio-in-video mode")
      if second_per_grids is None or video_idx >= len(second_per_grids):
        raise ValueError("second_per_grids required for audio-in-video mode")

      audio_length = audio_lengths[audio_idx]
      audio_token_indices = np.arange(audio_length)

      curr_video_grid = video_grid_thw[video_idx]
      height = curr_video_grid[1] // spatial_merge_size
      width = curr_video_grid[2] // spatial_merge_size
      num_frames = curr_video_grid[0]

      video_token_indices = np.arange(num_frames).reshape(-1, 1, 1)
      video_token_indices = np.broadcast_to(video_token_indices, (num_frames, height, width)).flatten()
      video_token_indices = video_token_indices * second_per_grids[video_idx] * position_id_per_seconds

      new_tokens.append(qwen_tokens.vision_start)
      new_tokens.append(qwen_tokens.audio_start)

      video_data_idx = 0
      audio_data_idx = 0

      while video_data_idx < len(video_token_indices) and audio_data_idx < len(audio_token_indices):
        if video_token_indices[video_data_idx] <= audio_token_indices[audio_data_idx]:
          new_tokens.append(qwen_tokens.video_pad)
          video_data_idx += 1
        else:
          new_tokens.append(qwen_tokens.audio_pad)
          audio_data_idx += 1

      while video_data_idx < len(video_token_indices):
        new_tokens.append(qwen_tokens.video_pad)
        video_data_idx += 1

      while audio_data_idx < len(audio_token_indices):
        new_tokens.append(qwen_tokens.audio_pad)
        audio_data_idx += 1

      new_tokens.append(qwen_tokens.audio_end)
      new_tokens.append(qwen_tokens.vision_end)

      video_idx += 1
      audio_idx += 1
      i += 2

    # Handle video tokens (without audio-in-video)
    elif token == qwen_tokens.video_pad and video_grid_thw is not None and video_idx < len(video_grid_thw):
      grid = video_grid_thw[video_idx]
      num_video_tokens = int((grid[0] * grid[1] * grid[2]) // merge_length)
      new_tokens.extend([qwen_tokens.video_pad] * num_video_tokens)
      video_idx += 1

    # Handle audio tokens (standalone, not in video)
    elif token == qwen_tokens.audio_pad and audio_lengths is not None and audio_idx < len(audio_lengths):
      num_audio_tokens = int(audio_lengths[audio_idx])
      new_tokens.extend([qwen_tokens.audio_pad] * num_audio_tokens)
      audio_idx += 1

    # All other tokens pass through unchanged
    else:
      new_tokens.append(token)

    i += 1

  return np.array(new_tokens, dtype=np.int32)


def get_dummy_image_shape_for_init_qwen3_omni(batch_size):
  """Return the shape of the dummy image for Qwen3-Omni model's initialization."""
  image_shape = (
      batch_size,
      mm_utils.NUM_IMAGE_CHANNELS,
      QWEN3_TEMPORAL_PATCH_SIZE,
      QWEN3_OMNI_IMAGE_SIZE,  # image_size_for_vit (height)
      QWEN3_OMNI_IMAGE_SIZE,  # video_num_frames
  )
  return image_shape


def get_dummy_audio_shape_for_init_qwen3_omni(config, batch_size: int | None = None):
  """Return the shape of the dummy audio for Qwen3-Omni model's initialization."""
  # Audio shape: (batch, num_mel_bins, audio_length)
  # audio_length must be divisible by n_window * 2
  chunk_size = config.n_window_for_audio * 2
  audio_length = chunk_size * 4  # 4 chunks
  bsz = config.micro_batch_size_to_train_on if batch_size is None else batch_size
  audio_shape = (bsz, config.num_mel_bins_for_audio, audio_length)
  return audio_shape


# ==============================================================================
# Qwen3-Omni Multimodal Position ID Utilities
# ==============================================================================
def _get_feat_extract_output_lengths(input_lengths: jax.Array) -> jax.Array:
  """Computes the output length of the audio encoder convolutional layers.

  The audio encoder processes audio in chunks of 100 samples, applying
  multiple convolutional layers with stride 2. Each full 100-sample chunk
  produces 13 output tokens, and remaining samples are processed separately.

  Args:
    input_lengths: Input audio sequence lengths. Shape: (batch,) or scalar.

  Returns:
    Output sequence lengths after audio encoding. Same shape as input.
  """
  input_lengths_leave = input_lengths % 100
  feat_lengths = (input_lengths_leave - 1) // 2 + 1
  output_lengths = ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13
  return output_lengths


def get_llm_pos_ids_for_vision(
    start_idx: int | jax.Array,
    vision_idx: int,
    spatial_merge_size: int,
    t_index: jax.Array,
    grid_hs: jax.Array,
    grid_ws: jax.Array,
) -> jax.Array:
  """Computes 3D position IDs (temporal, height, width) for vision tokens.

  Creates position embeddings for a grid of vision tokens representing an
  image or video. For each temporal frame, generates a spatial grid of
  (height, width) positions.

  Args:
    start_idx: Starting position ID value to add as offset.
    vision_idx: Index of the current image/video being processed.
    spatial_merge_size: Number of patches merged spatially (e.g., 2 means 2x2 patches → 1 token).
    t_index: Temporal position for each frame. Shape: (num_frames,).
    grid_hs: Height dimensions for all images/videos. Shape: (num_images,).
    grid_ws: Width dimensions for all images/videos. Shape: (num_images,).

  Returns:
    3D position IDs with shape (3, num_vision_tokens) where:
      - dim 0: temporal positions
      - dim 1: height positions
      - dim 2: width positions

  Example:
    If spatial_merge_size=2, grid_h=4, grid_w=4, num_frames=2:
      - After merge: 2x2 grid per frame
      - Total tokens: 2 frames x 2 x 2 = 8 tokens
      - Output shape: (3, 8)
      - t_index: [0, 0, 0, 0, 50, 50, 50, 50]
      - h_index: [0, 0, 1, 1, 0, 0, 1, 1]
      - w_index: [0, 1, 0, 1, 0, 1, 0, 1]
  """
  # Calculate effective spatial dimensions after merging patches
  llm_grid_h = grid_hs[vision_idx] // spatial_merge_size
  llm_grid_w = grid_ws[vision_idx] // spatial_merge_size

  # Create height indices: [0, 0, ..., 0 (W times), 1, 1, ..., 1 (W times), ...]
  # Shape: (num_frames, llm_grid_h, 1) -> expand -> (num_frames, llm_grid_h, llm_grid_w) -> flatten
  h_index = np.arange(llm_grid_h).reshape(1, -1, 1).repeat(len(t_index), axis=0).repeat(llm_grid_w, axis=2).flatten()

  # Create width indices: [0, 1, 2, ..., W-1, 0, 1, 2, ..., W-1, ...]
  # Shape: (num_frames, 1, llm_grid_w) -> expand -> (num_frames, llm_grid_h, llm_grid_w) -> flatten
  w_index = np.arange(llm_grid_w).reshape(1, 1, -1).repeat(len(t_index), axis=0).repeat(llm_grid_h, axis=1).flatten()

  # Create temporal indices: [t0, t0, ..., t0 (HxW times), t1, t1, ..., t1 (HxW times), ...]
  # Shape: (num_frames, 1) -> expand -> (num_frames, llm_grid_h * llm_grid_w) -> flatten
  t_index_expanded = t_index.reshape(-1, 1).repeat(llm_grid_h * llm_grid_w, axis=1).flatten()

  # Stack all three dimensions and add starting offset
  _llm_pos_ids = np.stack([t_index_expanded, h_index, w_index])
  llm_pos_ids = _llm_pos_ids + start_idx

  return llm_pos_ids


def get_chunked_index(token_indices: jax.Array, tokens_per_chunk: int, remove_index: int) -> list[tuple[int, int]]:
  """Splits token index list into chunks based on token value ranges.

  Given a list of monotonically increasing token indices, returns a list of
  (start, end) index tuples representing slices where token values fall within
  successive ranges of `tokens_per_chunk`.

  Args:
    token_indices: Monotonically increasing array of token index values. Shape: (seq_len,).
    tokens_per_chunk: Chunk size threshold (e.g., 100 means first chunk has values < 100).
    remove_index: Offset to subtract from token_indices before chunking.

  Returns:
    List of (start_idx, end_idx) tuples, each representing a chunk.

  Example:
    token_indices = [5, 10, 52, 105, 150, 250]
    tokens_per_chunk = 100
    remove_index = 0

    Result: [(0, 3), (3, 5), (5, 6)]
      - Chunk 0: indices 0-3 (values 5, 10, 52 are < 100)
      - Chunk 1: indices 3-5 (values 105, 150 are >= 100 and < 200)
      - Chunk 2: indices 5-6 (value 250 is >= 200)
  """
  chunks = []
  i = 0
  start_idx = 0
  current_chunk = 1

  while i < len(token_indices):
    if token_indices[i] - remove_index >= current_chunk * tokens_per_chunk:
      chunks.append((start_idx, i))
      start_idx = i
      current_chunk += 1
    i += 1

  # Append final chunk
  chunks.append((start_idx, len(token_indices)))

  return chunks


def _next_vision_block_start(input_tokens: list[int], start: int, qwen_tokens: QwenTokens) -> int:
  """Returns the index of the next <|vision_start|> that opens an image, video or audio-in-video block.

  The HF Qwen3-VL processor expands only the <|video_pad|> of the chat template's
  <|vision_start|><|video_pad|><|vision_end|> into one timestamped <|vision_start|>...<|vision_end|> block per
  temporal step, so the prompt carries an outer wrapper pair around those blocks. HF gives the wrapper tokens plain
  sequential positions; they must not be read as an (empty) vision block here.

  Returns:
    The index of the block-opening <|vision_start|>, or len(input_tokens) + 1 when there is none.
  """
  block_openers = (qwen_tokens.image_pad, qwen_tokens.video_pad, qwen_tokens.audio_start)
  idx = start
  while True:
    try:
      idx = input_tokens.index(qwen_tokens.vision_start, idx)
    except ValueError:
      return len(input_tokens) + 1
    if idx + 1 < len(input_tokens) and input_tokens[idx + 1] in block_openers:
      return idx
    idx += 1


def get_rope_index(
    input_ids: np.ndarray,
    image_grid_thw: np.ndarray | None = None,
    video_grid_thw: np.ndarray | None = None,
    attention_mask: np.ndarray | None = None,
    use_audio_in_video: bool = False,
    audio_lengths: np.ndarray | None = None,
    second_per_grids: np.ndarray | None = None,
    spatial_merge_size: int = 2,
    position_id_per_seconds: int = 25,
    config=None,  # None defaults to Qwen3-Omni special tokens
) -> tuple[np.ndarray, np.ndarray]:
  """Calculate 3D RoPE position indices for multimodal sequences.

  This function computes position IDs that encode both sequential (text) and
  spatial-temporal (vision/audio) structure for Qwen3-Omni multimodal inputs.

  For pure text sequences:
    - All 3 dimensions receive the same sequential positions: [0, 1, 2, 3, 4]

  For multimodal sequences with vision:
    - Vision tokens get 3D positions (temporal, height, width)
    - Text tokens continue sequentially from max(vision_pos) + 1
    - Example with video (3 temporal patches, 2x2 spatial):
        Vision temporal: [0, 0, 0, 0, 50, 50, 50, 50, 100, 100, 100, 100]
        Vision height:   [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]
        Vision width:    [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        Text positions:  [101, 102, 103, 104, 105]

  Args:
    input_ids: Input token IDs. Shape: (batch, seq_len).
    image_grid_thw: Image dimensions (temporal, height, width). Shape: (num_images, 3).
    video_grid_thw: Video dimensions (temporal, height, width). Shape: (num_videos, 3).
    attention_mask: Padding mask (1 = real token, 0 = padding). Shape: (batch, seq_len).
    use_audio_in_video: If True, audio tokens are interleaved with video tokens.
    audio_lengths: Audio sequence lengths. Shape: (num_audios,).
    second_per_grids: Time interval per temporal grid (for videos). Shape: (num_videos,).
    spatial_merge_size: Number of patches merged spatially (e.g., 2 for 2x2→1).
    position_id_per_seconds: Temporal granularity (tokens per second, typically 25).

  Returns:
    A tuple of:
      - position_ids: 3D position IDs. Shape: (batch, seq_len, 3)
      - mrope_position_deltas: Position offset for each sequence. Shape: (batch, 1).

  Raises:
    ValueError: If multimodal tokens are present but grid info is missing.
  """
  qwen_tokens = QwenTokens(config)
  batch_size, seq_len = input_ids.shape

  # Handle text-only case (no multimodal content)
  if image_grid_thw is None and video_grid_thw is None:
    if attention_mask is None:
      attention_mask = np.ones_like(input_ids)

    # Create sequential 1D positions
    position_ids = np.cumsum(attention_mask.astype(np.float32), axis=-1) - 1
    position_ids = np.where(attention_mask == 0, 1.0, position_ids)

    # Expand to 3D (same value in all dimensions for text-only)
    position_ids = np.stack([position_ids, position_ids, position_ids], axis=-1)

    # Calculate deltas for each sequence
    max_position_ids = np.max(position_ids, axis=(1, 2), keepdims=True)  # (batch, 1, 1)
    mrope_position_deltas = max_position_ids.squeeze(-1) + 1 - np.sum(attention_mask, axis=-1, keepdims=True)

    return position_ids, mrope_position_deltas

  # Multimodal case: process each sequence in batch
  if attention_mask is None:
    attention_mask = np.ones_like(input_ids)

  attention_mask_bool = attention_mask == 1
  # Internally still build (3, batch, seq) then transpose to (batch, seq, 3).
  position_ids = np.zeros((3, batch_size, seq_len), dtype=np.float32)
  mrope_position_deltas = []

  # Process each sequence in the batch
  for i in range(batch_size):
    # Get valid tokens (non-padding)
    valid_input_ids = input_ids[i][attention_mask_bool[i]]

    # Count multimodal elements in this sequence
    vision_start_indices = np.where(valid_input_ids == qwen_tokens.vision_start)[0]
    vision_tokens = valid_input_ids[vision_start_indices + 1] if len(vision_start_indices) > 0 else np.array([])

    audio_nums = np.sum(valid_input_ids == qwen_tokens.audio_start).item()
    image_nums = np.sum(vision_tokens == qwen_tokens.image_pad).item() if len(vision_tokens) > 0 else 0
    video_nums = (
        (
            np.sum(vision_tokens == qwen_tokens.audio_start).item()
            if use_audio_in_video
            else np.sum(vision_tokens == qwen_tokens.video_pad).item()
        )
        if len(vision_tokens) > 0
        else 0
    )

    if image_grid_thw is not None:
      if image_grid_thw.ndim == 3 and image_grid_thw.shape[0] == batch_size:
        curr_image_grid_thw = image_grid_thw[i]
      elif image_grid_thw.ndim == 2 and image_grid_thw.shape[0] == batch_size and image_nums <= 1:
        curr_image_grid_thw = image_grid_thw[i : i + 1]
      else:
        curr_image_grid_thw = image_grid_thw
    else:
      curr_image_grid_thw = None

    if video_grid_thw is not None:
      if video_grid_thw.ndim == 3 and video_grid_thw.shape[0] == batch_size:
        curr_video_grid_thw = video_grid_thw[i]
      elif video_grid_thw.ndim == 2 and video_grid_thw.shape[0] == batch_size and (batch_size > 1 or video_nums <= 1):
        curr_video_grid_thw = video_grid_thw[i : i + 1]
      else:
        curr_video_grid_thw = video_grid_thw
    else:
      curr_video_grid_thw = None

    if second_per_grids is not None:
      if second_per_grids.ndim == 2 and second_per_grids.shape[0] == batch_size:
        curr_second_per_grids = second_per_grids[i]
      elif second_per_grids.ndim == 1 and len(second_per_grids) == batch_size and (batch_size > 1 or video_nums <= 1):
        curr_second_per_grids = second_per_grids[i : i + 1]
      else:
        curr_second_per_grids = second_per_grids
    else:
      curr_second_per_grids = None

    input_tokens = valid_input_ids.tolist()
    llm_pos_ids_list = []
    st = 0
    remain_images = image_nums
    remain_videos = video_nums
    remain_audios = audio_nums
    image_idx = 0
    video_idx = 0
    audio_idx = 0

    multimodal_nums = image_nums + audio_nums if use_audio_in_video else image_nums + video_nums + audio_nums

    # Process each multimodal element
    for _ in range(multimodal_nums):
      st_idx = llm_pos_ids_list[-1].max().item() + 1 if len(llm_pos_ids_list) > 0 else 0

      # Find next vision or audio start token
      if (qwen_tokens.image_pad in input_tokens or qwen_tokens.video_pad in input_tokens) and (
          remain_videos > 0 or remain_images > 0
      ):
        ed_vision_start = _next_vision_block_start(input_tokens, st, qwen_tokens)
      else:
        ed_vision_start = len(input_tokens) + 1

      if qwen_tokens.audio_pad in input_tokens and remain_audios > 0:
        try:
          ed_audio_start = input_tokens.index(qwen_tokens.audio_start, st)
        except ValueError:
          ed_audio_start = len(input_tokens) + 1
      else:
        ed_audio_start = len(input_tokens) + 1

      min_ed = min(ed_vision_start, ed_audio_start)

      # Add text tokens before multimodal element
      text_len = min_ed - st
      if text_len > 0:
        text_pos = np.arange(text_len).reshape(1, -1).repeat(3, axis=0) + st_idx
        llm_pos_ids_list.append(text_pos)
        st_idx += text_len

      # Determine BOS/EOS token lengths
      if min_ed == ed_vision_start and ed_vision_start + 1 == ed_audio_start:
        bos_len, eos_len = 2, 2  # Audio in video
      else:
        bos_len, eos_len = 1, 1

      # Add BOS token(s)
      bos_pos = np.arange(bos_len).reshape(1, -1).repeat(3, axis=0) + st_idx
      llm_pos_ids_list.append(bos_pos)
      st_idx += bos_len

      # Process modality-specific content
      # Audio Only
      if min_ed == ed_audio_start:
        audio_len = _get_feat_extract_output_lengths(
            audio_lengths[audio_idx]  # pyrefly: ignore[unsupported-operation]
        ).item()  # pyrefly: ignore[unsupported-operation]
        audio_pos = np.arange(audio_len).reshape(1, -1).repeat(3, axis=0) + st_idx
        llm_pos_ids_list.append(audio_pos)

        st += int(text_len + bos_len + audio_len + eos_len)
        audio_idx += 1
        remain_audios -= 1

      # Image Only
      elif min_ed == ed_vision_start and input_tokens[ed_vision_start + 1] == qwen_tokens.image_pad:
        grid_t = curr_image_grid_thw[image_idx, 0].item()  # pyrefly: ignore[unsupported-operation]
        grid_hs = curr_image_grid_thw[:, 1]  # pyrefly: ignore[unsupported-operation]
        grid_ws = curr_image_grid_thw[:, 2]  # pyrefly: ignore[unsupported-operation]
        t_index = np.arange(grid_t, dtype=np.float32) * 1 * position_id_per_seconds

        image_pos = get_llm_pos_ids_for_vision(
            st_idx, image_idx, spatial_merge_size, t_index, grid_hs, grid_ws  # pyrefly: ignore[bad-argument-type]
        )  # pyrefly: ignore[bad-argument-type]
        llm_pos_ids_list.append(image_pos)

        image_len = int(
            np.prod(curr_image_grid_thw[image_idx]).item()
            // (spatial_merge_size**2)  # pyrefly: ignore[unsupported-operation]
        )  # pyrefly: ignore[unsupported-operation]
        st += int(text_len + bos_len + image_len + eos_len)
        image_idx += 1
        remain_images -= 1

      # Video Only
      elif min_ed == ed_vision_start and input_tokens[ed_vision_start + 1] == qwen_tokens.video_pad:
        grid_t = curr_video_grid_thw[video_idx, 0].item()  # pyrefly: ignore[unsupported-operation]
        grid_hs = curr_video_grid_thw[:, 1]  # pyrefly: ignore[unsupported-operation]
        grid_ws = curr_video_grid_thw[:, 2]  # pyrefly: ignore[unsupported-operation]
        second_per_grid = (
            curr_second_per_grids[video_idx].item()
            if curr_second_per_grids is not None
            else (float(config.temporal_patch_size_for_vit) if config is not None else 1.0)
        )
        t_index = np.arange(grid_t, dtype=np.float32) * second_per_grid * position_id_per_seconds

        video_pos = get_llm_pos_ids_for_vision(
            st_idx, video_idx, spatial_merge_size, t_index, grid_hs, grid_ws  # pyrefly: ignore[bad-argument-type]
        )  # pyrefly: ignore[bad-argument-type]
        llm_pos_ids_list.append(video_pos)

        video_len = int(
            np.prod(curr_video_grid_thw[video_idx]).item()
            // (spatial_merge_size**2)  # pyrefly: ignore[unsupported-operation]
        )  # pyrefly: ignore[unsupported-operation]
        st += int(text_len + bos_len + video_len + eos_len)
        video_idx += 1
        remain_videos -= 1

      # Audio in Video (interleaved)
      elif min_ed == ed_vision_start and ed_vision_start + 1 == ed_audio_start:
        audio_len = _get_feat_extract_output_lengths(
            audio_lengths[audio_idx]  # pyrefly: ignore[unsupported-operation]
        ).item()  # pyrefly: ignore[unsupported-operation]
        audio_llm_pos_ids = np.arange(audio_len).reshape(1, -1).repeat(3, axis=0) + st_idx

        grid_t = curr_video_grid_thw[video_idx, 0].item()  # pyrefly: ignore[unsupported-operation]
        grid_hs = curr_video_grid_thw[:, 1]  # pyrefly: ignore[unsupported-operation]
        grid_ws = curr_video_grid_thw[:, 2]  # pyrefly: ignore[unsupported-operation]
        second_per_grid = (
            curr_second_per_grids[video_idx].item()
            if curr_second_per_grids is not None
            else (float(config.temporal_patch_size_for_vit) if config is not None else 1.0)
        )
        t_index = np.arange(grid_t, dtype=np.float32) * second_per_grid * position_id_per_seconds

        video_llm_pos_ids = get_llm_pos_ids_for_vision(
            st_idx, video_idx, spatial_merge_size, t_index, grid_hs, grid_ws  # pyrefly: ignore[bad-argument-type]
        )  # pyrefly: ignore[bad-argument-type]

        # Interleave audio and video based on temporal ordering
        video_data_index = 0
        audio_data_index = 0
        while video_data_index < video_llm_pos_ids.shape[1] and audio_data_index < audio_llm_pos_ids.shape[1]:
          if video_llm_pos_ids[0, video_data_index] <= audio_llm_pos_ids[0, audio_data_index]:
            llm_pos_ids_list.append(video_llm_pos_ids[:, video_data_index : video_data_index + 1])
            video_data_index += 1
          else:
            llm_pos_ids_list.append(audio_llm_pos_ids[:, audio_data_index : audio_data_index + 1])
            audio_data_index += 1

        # Append remaining tokens
        if video_data_index < video_llm_pos_ids.shape[1]:
          llm_pos_ids_list.append(video_llm_pos_ids[:, video_data_index:])
        if audio_data_index < audio_llm_pos_ids.shape[1]:
          llm_pos_ids_list.append(audio_llm_pos_ids[:, audio_data_index:])

        video_len = int(
            np.prod(video_grid_thw[video_idx]).item() // (spatial_merge_size**2)  # pyrefly: ignore[unsupported-operation]
        )  # pyrefly: ignore[unsupported-operation]
        st += int(text_len + bos_len + audio_len + video_len + eos_len)

        audio_idx += 1
        video_idx += 1
        remain_videos -= 1
        remain_audios -= 1

      # Add EOS token(s)
      st_idx = llm_pos_ids_list[-1].max().item() + 1 if len(llm_pos_ids_list) > 0 else 0
      eos_pos = np.arange(eos_len).reshape(1, -1).repeat(3, axis=0) + st_idx
      llm_pos_ids_list.append(eos_pos)

    # Add any remaining text tokens
    if st < len(input_tokens):
      st_idx = llm_pos_ids_list[-1].max().item() + 1 if len(llm_pos_ids_list) > 0 else 0
      text_len = len(input_tokens) - st
      remaining_text_pos = np.arange(text_len).reshape(1, -1).repeat(3, axis=0) + st_idx
      llm_pos_ids_list.append(remaining_text_pos)

    # Concatenate all position IDs for this sequence
    llm_positions = np.concatenate(llm_pos_ids_list, axis=1)

    # Place into position_ids tensor at valid positions
    valid_positions = np.where(attention_mask_bool[i])[0]
    position_ids[:, i, valid_positions] = llm_positions

    # Calculate delta for this sequence
    mrope_position_deltas.append(llm_positions.max().item() + 1 - len(valid_input_ids))

  mrope_position_deltas = np.array(mrope_position_deltas).reshape(batch_size, 1)
  position_ids = np.transpose(position_ids, (1, 2, 0))  # (3, batch, seq) -> (batch, seq, 3)

  return position_ids, mrope_position_deltas


def reformat_prompt_qwen3_omni(
    prompt,
    image_placeholder="<|image|>",
    num_images=0,
    video_placeholder="<|video|>",
    num_videos=0,
):
  """Reformat the prompt for Qwen3-Omni model."""
  # Qwen3-Omni vision format: <|vision_start|><|image_pad|><|vision_end|>
  # Qwen3-Omni mm token order: image_pad, video_pad, audio_pad (standalone audios), then text tokens.
  # use_audio_in_video mode: such audio tokens are interleaved within video tokens.
  qwen3_image_placeholder = "<|vision_start|><|image_pad|><|vision_end|>"
  qwen3_video_placeholder = "<|vision_start|><|video_pad|><|vision_end|>"

  if video_placeholder in prompt:
    prompt = prompt.replace(video_placeholder, qwen3_video_placeholder)
  video_placeholder_count = prompt.count(qwen3_video_placeholder)
  if video_placeholder_count < num_videos:
    prompt = qwen3_video_placeholder * (num_videos - video_placeholder_count) + prompt

  if image_placeholder in prompt:
    prompt = prompt.replace(image_placeholder, qwen3_image_placeholder)
  image_placeholder_count = prompt.count(qwen3_image_placeholder)
  if image_placeholder_count < num_images:
    prompt = qwen3_image_placeholder * (num_images - image_placeholder_count) + prompt

  # Qwen chat template
  formatted_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
  return formatted_prompt


def get_mm_offsets_qwen3_omni(config, processor_output):
  """Calculate the token offsets for multimodal tokens in Qwen3-Omni model."""
  # Calculate token expansion for Qwen3-Omni multimodal inputs
  if processor_output is None:
    return 0

  total_offset = 0
  spatial_merge_size = config.spatial_merge_size_for_vit  # Default 2 for Qwen3-Omni
  merge_length = spatial_merge_size**2

  # Image tokens: <|image_pad|> expands to multiple image tokens
  if processor_output.pixel_grid_thw is not None:
    image_grid_thw = processor_output.pixel_grid_thw
    for grid in image_grid_thw:
      num_image_tokens = int((grid[0] * grid[1] * grid[2]) // merge_length)
      total_offset += num_image_tokens - 1  # -1 for the original <|image_pad|> token

  # Video tokens: <|video_pad|> expands to multiple video tokens
  if processor_output.video_grid_thw is not None:
    video_grid_thw = processor_output.video_grid_thw
    for grid in video_grid_thw:
      num_video_tokens = int((grid[0] * grid[1] * grid[2]) // merge_length)
      total_offset += num_video_tokens - 1  # -1 for the original <|video_pad|> token

  # Audio tokens: <|audio_pad|> expands based on audio_lengths
  if processor_output.audio_lengths is not None:
    audio_lengths = processor_output.audio_lengths
    for audio_len in audio_lengths:
      if getattr(config, "use_audio_in_video", False):
        total_offset += int(audio_len) + 2  # +2 for <|audio_start|> and <|audio_end|>, no <|audio_pad|> to remove
      else:
        total_offset += int(audio_len) - 1  # -1 for the original <|audio_pad|> token

  return total_offset
