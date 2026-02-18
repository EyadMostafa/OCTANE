"""
Fights Data Manifest Schema
===========================

This module defines the Pydantic models that serve as the strict data contract
for the Fights used to train the models pipeline.

It structures raw scraped data from UFCStats into a validated, type-safe hierarchy,
ensuring that downstream Machine Learning modules receive consistent inputs for
training and inference.

Key Models:
-----------
* **FightsManifest**: The root container for the entire dataset validation and skip logic.
* **FightEntry**: A single fight record linking local video files to remote ground-truth stats.
* **RoundData**: Temporal container for per-round performance metrics.
* **FighterRoundPerformance**: Granular breakdown of Striking and Grappling stats.

Usage:
------
    from src.schemas.fights_manifest import FightsManifest

    # Validating raw JSON data
    manifest = FightsManifest.model_validate(raw_data)

    # Accessing specific stats
    accuracy = manifest.fights[0].rounds[0].fighter_a_stats.striking.head.accuracy
"""
from __future__ import annotations

from enum import Enum
from typing import List, Optional, Dict
from datetime import datetime
from pydantic import BaseModel, Field, HttpUrl, field_validator, model_validator

class StatPair(BaseModel):
    """Represents a 'Landed of Attempted' statistic (e.g., 24 of 50)."""
    landed: int = Field(..., description="Number of successful strikes/attempts.")
    attempted: int = Field(..., description="Total number of strikes/attempts thrown.")

    @property
    def accuracy(self) -> float:
        """Calculates the percentage accuracy."""
        if self.attempted == 0:
            return 0.0
        return round(self.landed / self.attempted, 2)

class StrikingStats(BaseModel):
    """Granular striking statistics based on target and position."""
    # General
    total_strikes: StatPair = Field(..., description="Overall strikes landed vs attempted.")
    significant_strikes: StatPair = Field(..., description="Overall 'significant' strikes landed vs attempted.")
    
    # By Target
    head: StatPair = Field(..., description="Strikes targeting the head.")
    body: StatPair = Field(..., description="Strikes targeting the body.")
    leg: StatPair = Field(..., description="Strikes targeting the legs.")
    
    # By Position
    distance: StatPair = Field(..., description="Strikes landed from a standing distance.")
    clinch: StatPair = Field(..., description="Strikes landed while in a clinch.")
    ground: StatPair = Field(..., description="Strikes landed while on the ground.")

class GrapplingStats(BaseModel):
    """Grappling and control statistics."""
    takedowns: StatPair = Field(..., description="Takedowns landed vs attempted.")
    submission_attempts: int = Field(..., description="Number of submission attempts.")
    reversals: int = Field(..., description="Number of reversals/sweeps.")
    control_time: str = Field(..., description="Total control time in 'MM:SS' format.")

class FighterRoundPerformance(BaseModel):
    """The complete performance of a single fighter in a specific context (Round or Total)."""
    fighter_name: str = Field(..., description="Name of the fighter.")
    knockdowns: int = Field(default=0, description="Number of knockdowns scored.")
    striking: StrikingStats = Field(..., description="Detailed breakdown of striking stats.")
    grappling: GrapplingStats = Field(..., description="Detailed breakdown of grappling stats.")

class RoundData(BaseModel):
    """Container for stats occurring in a specific round."""
    round_number: int = Field(..., description="The ordinal number of the round (1, 2, 3...).")
    duration: str = Field(..., description="Official duration of the round in 'MM:SS' (usually 5:00).")
    round_start: Optional[str] = Field(None, description="Round start timestamp, populated by the extract_rounds script")
    round_end: Optional[str] = Field(None, description="Round end timestamp, populated by the extract_rounds script")
    round_path: Optional[str] = Field(None, description="Relative path to the video file in the data directory, populated by the extract_rounds script")
    fighter_a_stats: FighterRoundPerformance = Field(..., description="Stats for the first fighter (usually left column/red corner).")
    fighter_b_stats: FighterRoundPerformance = Field(..., description="Stats for the second fighter (usually right column/blue corner).")

class FightMetadata(BaseModel):
    """Contextual metadata about the event and officiating."""
    fighter_a: str = Field(..., description="Full name of fighter a.")
    fighter_b: str = Field(..., description="Full name of fighter a.")
    event_name: str = Field(..., description="Official name of the UFC event.")
    weight_class: str = Field(..., description="Weight class of the bout (e.g., 'Featherweight').")
    referee: str = Field(..., description="Name of the referee inside the octagon.")
    winner: Optional[str] = Field(None, description="Name of the winner. None if Draw/No Contest.")
    method: str = Field(..., description="Method of victory (e.g., 'Decision - Unanimous', 'KO/TKO').")
    final_round: int = Field(..., description="The round at which the fight ended.")
    judges_scores: Optional[List[str]] = Field(None, description="List of judges scores eg. ['Sal D'amato:46 - 49', 'Chris Lee:46 - 49', 'Derek Cleary:47 - 48']")
    time_format: str = Field(..., description="Scheduled duration (e.g., '5 Rnd (5-5-5-5-5)').")

class ValidationError(BaseModel):
    """Results from the internal health check process."""
    fight_name: str = Field(..., description="The name of the file.")
    extension: str = Field(..., description="The extension of the file.")
    issue: str = Field(default_factory=list, description="The detected issue that led to a failed validation")

class SegmentationError(BaseModel):
    """Results from the internal health check process."""
    fight_id: str = Field(..., description="The ID of the fight.")
    issue: str = Field(default_factory=list, description="The detected issue that led to a failed segmentation")

class FightEntry(BaseModel):
    """Root object representing a fully hydrated fight record."""
    fight_id: str = Field(..., description="Unique slug for the fight (e.g., 'volkanovski_lopes_ufc314').")
    local_path: str = Field(..., description="Relative path to the video file in the data directory.")
    ufc_stats_url: HttpUrl = Field(..., description="Source URL for the ground truth data.")
    
    metadata: FightMetadata = Field(..., description="Event and result details.")
    
    # We store totals separately for quick lookup
    total_stats: Dict[str, FighterRoundPerformance] = Field(..., description="Aggregate stats for the entire fight. Keys are fighter names or IDs.")
    
    rounds: List[RoundData] = Field(..., description="List of round-by-round statistics.")

    @field_validator("rounds")
    @classmethod
    def check_round_order(cls, v: List[RoundData]) -> List[RoundData]:
        """Ensures rounds are sorted sequentially."""
        return sorted(v, key=lambda x: x.round_number)
    
    def get_round_duration(self, round_number: int) -> int | None:
        if round_number > self.metadata.final_round: return None

        duration = next((r.duration for r in self.rounds if r.round_number == round_number))
        m, s = map(int, duration.split(':'))

        return (60 * m) + s

class FightsManifest(BaseModel):
    """The master manifest file containing all fights in the dataset."""
    version: str = Field("1.0", description="Schema version of the manifest.")
    generated_at: datetime = Field(default_factory=datetime.now, description="Timestamp when the manifest was built.")
    fights: List[FightEntry] = Field(..., description="Collection of all processed fights.")
    validation_log: List[ValidationError | SegmentationError] = Field(default_factory=list, description="Contains the details of all fights that couldn't be validated. Failed fights won't be preprocessed")
    skip_files: List[str] = Field(default_factory=list, description="Files in this list won't be preprocessed.")

    def get_fight(self, fight_id: str) -> FightEntry | None:
        return next ((f for f in self.fights if f.fight_id == fight_id), None)
    
    def get_fight_by_hash(self, hash: str) -> FightEntry | None:
        return next ((f for f in self.fights if (f.fight_id).split('_')[2] == hash), None)


    # @model_validator(mode="after")
    # def create_skip_list(self):
    #     if not self.validation_log: return self

    #     for v in self.validation_log:
    #         file_identifier = f"{v.fight_name}{v.extension}"
    #         if file_identifier not in self.skip_files:
    #             self.skip_files.append(v.fight_name + v.extension)
    #     return self