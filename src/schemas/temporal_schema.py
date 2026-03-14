"""
Temporal Sequence Data Schema
=============================

This module defines the strict Pydantic models for the action sequences
extracted by the OCTANE NLE Tool. 

It ensures that any downstream temporal model (Graph Convolutional Networks,
Transformers, RNNs) receives perfectly formatted, unbroken matrices of 
skeleton data, completely eliminating dimension mismatch errors during 
PyTorch dataloading.

Key Models:
-----------
* **TemporalSequence**: The root object representing a single exported video clip.
* **ClipMetadata**: Technical constraints (fps, resolution, target fighter) and YOLO linkage.
* **ActionTaxonomy**: The labeled ground truth (e.g., Strike -> Roundhouse).
* **FramePose**: The 17-point skeletal array for a specific temporal frame.
"""
from __future__ import annotations

import re
import uuid
from enum import IntEnum
from typing import List, Tuple, Optional
from datetime import datetime
from pydantic import BaseModel, Field, field_validator, model_validator


class CocoJoint(IntEnum):
    """Standard COCO 17-Point Skeleton mapping for reference and extraction."""
    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16


class ClipMetadata(BaseModel):
    source_video: str = Field(..., description="Original video filename or path")
    fps: float = Field(..., description="Frames per second of the source video")
    resolution: Optional[Tuple[int, int]] = Field(None, description="(width, height) of the extracted frames")
    target_fighter_id: int = Field(..., description="0 or 1, indicating which fighter this sequence represents")
    extracted_at: datetime = Field(default_factory=datetime.now)
    
    start_frame_global: int = Field(0, description="Global start frame index in the source video")
    end_frame_global: int = Field(0, description="Global end frame index in the source video")
    start_time_sec: float = Field(0.0, description="Start time in seconds")
    end_time_sec: float = Field(0.0, description="End time in seconds")
    
    yolo_export_enabled: bool = Field(False, description="Whether raw YOLO frames were also exported")
    yolo_frame_prefix: Optional[str] = Field(None, description="Prefix used for YOLO dataset frames (Master Sequence ID)")
    
class ExchangeTaxonomy(BaseModel):
    """
    Defines the 'Atomic Exchange' story of the sequence from the perspective of the target fighter.
    """
    peak_frame_idx: Optional[int] = Field(None, description="The local frame index (0-N) of maximum extension or impact for this specific fighter.")
    reaction_frame_idx: Optional[int] = Field(None, description="The local frame index (0-N) where the defending fighter began their reaction.")
    is_simultaneous: bool = Field(False, description="True if both fighters are attacking simultaneously.")
    initiator_id: Optional[int] = Field(None, description="Fighter ID (0 or 1) who initiated the exchange.")
    
    offense_action: str = Field(..., description="The primary strike or action (e.g., Jab, Lead Hook, Double Leg).")
    offense_limb: str = Field(..., description="The limb used (e.g., Lead Arm, Rear Arm, Lead Leg, Rear Leg, N/A).")
    offense_target: str = Field(..., description="Target area (e.g., Head, Body, Leg).")
    
    defense_reaction: str = Field(..., description="How the opponent reacted (e.g., Absorbed, Guarded, Checked, Evaded, No Reaction).")
    exchange_outcome: str = Field(..., description="Result of the strike (e.g., Clean, Glancing, Blocked, Whiffed-Evasion, Whiffed-Range).")


class FramePose(BaseModel):
    """Temporal skeletal data for a single frame."""
    frame_idx: int = Field(..., description="The local index of this frame within the isolated clip (e.g., 0 to 39).")
    
    # We use Tuple[float, float, float] for maximum serialization speed and memory efficiency.
    # Format: [X_pixel, Y_pixel, Confidence]
    keypoints: List[Tuple[float, float, float]] = Field(
        ..., 
        description="List of exactly 17 COCO keypoints."
    )

    @field_validator("keypoints")
    @classmethod
    def check_keypoint_count(cls, v: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        """Ensures the tensor shape is completely uniform for PyTorch."""
        if len(v) != 17:
            raise ValueError(f"Corrupted skeleton: Expected 17 keypoints, got {len(v)}.")
        return v


class TemporalSequence(BaseModel):
    """Root container for a single, isolated temporal training example."""
    sequence_id: str = Field(..., description="Unique identifier/filename hash for this clip, linking it to YOLO frames.")
    
    metadata: ClipMetadata = Field(default_factory=dict, description="Clip context and technical data.")
    taxonomy: ExchangeTaxonomy = Field(..., description="The supervised classification labels.")
    
    total_frames: int = Field(..., description="The expected number of frames in this temporal sequence.")
    sequence_data: List[FramePose] = Field(..., description="The temporal array of skeletons.")

    @model_validator(mode="after")
    def verify_temporal_integrity(self) -> TemporalSequence:
        """Validates that the sequence has no missing frames and matches the stated length."""
        if len(self.sequence_data) != self.total_frames:
            raise ValueError(
                f"Temporal Mismatch: total_frames is {self.total_frames}, "
                f"but sequence_data contains {len(self.sequence_data)} frames."
            )
        
        # Ensure sequential order (0, 1, 2, 3...)
        for i, frame in enumerate(self.sequence_data):
            if frame.frame_idx != i:
                raise ValueError(f"Temporal Tear: Expected frame_idx {i}, found {frame.frame_idx}.")
                
        return self

    def to_tensor(self) -> list:
        """
        Utility method to strip metadata and export purely the (T, V, C) matrix 
        expected by temporal neural networks.
        Returns shape: [Frames, 17, 3]
        """
        return [
            [list(kpt) for kpt in frame.keypoints]
            for frame in self.sequence_data
        ]

    @classmethod
    def generate_sequence_id(cls, source_video: str, specific_class: str) -> str:
        """
        Generates a standard sequence ID linking the temporal JSON and the YOLO frames.
        Attempts to parse '{hash}_roundX' from standard naming formats.
        Includes a short random hash to prevent collisions if the same action occurs multiple times in one round.
        """
        specific_safe = specific_class.replace(' ', '_').lower()
        uid_hash = uuid.uuid4().hex[:4] # 4-char hash to prevent identical action collisions in the same round
        
        if not source_video:
            return f"unknown_{specific_safe}_{uid_hash}"
            
        # Strip extension
        base_name = source_video.rsplit('.', 1)[0]
        
        # Regex to find standard pattern: e.g. "lopes_volkanovski_e733f148060bef2a_round1" -> extracts "e733f148060bef2a_round1"
        match = re.search(r'([a-fA-F0-9]+_round\d+)', base_name)
        
        if match:
            core_id = match.group(1)
            return f"{core_id}_{specific_safe}_{uid_hash}"
        
        # Fallback for non-standard filenames (e.g. "test_clip.mp4" -> "test_clip_jab_1a2b")
        return f"{base_name}_{specific_safe}_{uid_hash}"