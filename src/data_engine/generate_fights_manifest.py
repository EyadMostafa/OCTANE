from __future__ import annotations

import re
import requests
import logging
from typing import Any, Tuple
from enum import IntEnum, StrEnum

import pandas as pd
from bs4 import BeautifulSoup
from pathlib import Path
from tqdm import tqdm

from config.config import config
from schemas.fights_manifest import * 

logger = logging.getLogger(__name__)

current_script_dir = Path(__file__).resolve().parent

SUPPORTED_EXTENSIONS = ['.webm']

EXISTING_FILES = [
    p for p in config.dataset_settings.fights.iterdir()
    if p.suffix.lower() in SUPPORTED_EXTENSIONS
]
MAPPING = pd.read_excel(config.dataset_settings.fights_metadata/"mapping.xlsx", usecols=['name', 'link'], index_col=False)


WEIGHT_CLASSES = [
    "strawweight", "flyweight", "bantamweight",
    "featherweight", "lightweight", "welterweight",
    "middleweight", "light heavyweight", "heavyweight"
    ]

class TargetTotalColumns(IntEnum):
    KnockDowns=1
    TotalStrikes=4
    TakeDowns=5
    SubmissionAttempts=7
    Reversals=8
    ControlTime=9

class TargetStrikingColumn(IntEnum):
    Significant = 1
    Head = 3
    Body = 4
    Leg = 5
    Distance = 6
    Clinch = 7
    Ground = 8

class MetadataKeys(StrEnum):
    WeightClass = 'weight_class'
    Method = 'method'
    FinalRound = 'final_round'
    EndTime = 'end_time'
    TimeFormat = 'time_format'
    Referee = 'referee'
    JudgeScores = 'judges_scores'

class GrapplingStatsKeys(StrEnum):
    KnockDowns = 'kd'
    TotalStrikes = 'total_strikes'
    TakeDowns = 'td'
    SubmissionAtts = 'submission_att'
    Reversals = 'reversals'
    TotalCtrl = 'total_control_time'

class StrikingStatsKeys(StrEnum):
    Significant = 'significant_strikes'
    Head = 'head_strikes'
    Body = 'body_strikes'
    Leg = 'leg_strikes'
    Distance = 'distance_strikes'
    Clinch = 'clinch_strikes'
    Ground = 'ground_strikes'

def _file_has_mapping(name: str) -> bool:
    return name in MAPPING['name'].values

def _check_file_health(name: str, fighter_a: str, fighter_b: str, event_name: str) -> str | None:
    try:
        parts = name.split(sep="_")
        
        provided_event_name = f"{parts[2]}: {parts[3]}" if len(parts) == 4 else parts[2]
        name1 = parts[0]
        name2 = parts[1]

        if name1.lower() not in fighter_a.lower():
            return f"Fighter name mismatch, provided: {name1},  found: {fighter_a}"
        if name2.lower() not in fighter_b.lower():
            return f"Fighter name mismatch, provided: {name2},  found: {fighter_b}"
        
        if provided_event_name != event_name:
            return f"provided event name doesn't match the scraped data!"
        
        return None
    except Exception as e:
        return str(e)
    
def _get_fighters_names(fight_details: BeautifulSoup) -> tuple[str, str, str]:
    try:
        fighters = (
            fight_details
            .find('div', class_='b-fight-details__persons')
            .find_all('div', class_='b-fight-details__person')
        )
        fighter_a = "" 
        fighter_b = "" 
        winner = None
        for i in range(2):
            status = fighters[i].find('i').get_text(strip=True)
            name = fighters[i].find('div').find('h3').find('a').get_text(strip=True)
            if i == 0:
                 fighter_a = name
                 if status == 'W': winner = name
            else:
                fighter_b = name
                if status == 'W': winner = name
        return fighter_a, fighter_b, winner
    except Exception as e:
        raise ValueError(f"Failed to fetch fighters' names! Reason: {e}")

def _get_fight_metadata(fight_details: BeautifulSoup) -> Dict[str, str | int]:
    """
    Returns:
        {
            'weight_class': str,
            'method': str,
            'final_round': int,
            'end_time': M:SS,
            'time_format': str,
            'referee': str,
            'judges_scores': [str, str, str]
        }
    """
    
    pattern = r'\b(' + '|'.join(map(re.escape, WEIGHT_CLASSES)) + r')\b'
    def extract_weight_class(text):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        return match.group(0).lower() if match else None

    try:
        raw_weight_class_str = (
            fight_details
            .find('div', class_='b-fight-details__fight-head')
            .find('i')
            .get_text(strip=True)
        )
        weight_class = extract_weight_class(raw_weight_class_str)
        details = fight_details.find('div', class_='b-fight-details__content').find_all('p')
        row0 = details[0].find_all('i', recursive=False)
        row1 = details[1].find_all('i', recursive=False)
        method = row0[0].find_all('i')[1].get_text(strip=True)
        final_round = int(row0[1].get_text(strip=True).split(':')[1])
        end_time = row0[2].get_text(strip=True).split(':', 1)[1]
        time_format = row0[3].get_text(strip=True).split(':', 1)[1]
        referee = row0[4].find('span').get_text(strip=True)
        judges_scores = [(i.find('span').extract().get_text(strip=True) + f":{i.get_text(strip=True)}").rstrip('.')
                         for i in row1[1:4]]

        return {
            MetadataKeys.WeightClass: weight_class,
            MetadataKeys.Method: method,
            MetadataKeys.FinalRound: final_round,
            MetadataKeys.EndTime: end_time,
            MetadataKeys.TimeFormat: time_format,
            MetadataKeys.Referee: referee,
            MetadataKeys.JudgeScores: judges_scores
        }
    except Exception as e:
        raise ValueError(f"Failed to fetch metadata! Reason: {e}")

def _get_int_counts(table: BeautifulSoup, index: TargetTotalColumns | TargetStrikingColumn) -> Tuple[int, int]:
    return tuple([int(count.get_text(strip=True)) for count in table[index].find_all('p')])

def _get_attempted_stats(table: BeautifulSoup, index: TargetTotalColumns | TargetStrikingColumn) -> Tuple[str, str]:
    return tuple(['/'.join(count.get_text(strip=True).split('of')) for count in table[index].find_all('p')])

def _get_grappling_stats(fight_stats: BeautifulSoup, final_round: int) -> Dict[str, Any]:
    """
    Returns:
        {
            'fighter_a': {
                'kd': int,
                'total_strikes': 'landed / attempted',
                'td': 'landed / attempted',
                'submission_att': int,
                'reversals': int,
                'total_control_time': 'M:SS'
            },
            'fighter_b': {
                'kd': int,
                'total_strikes': 'landed / attempted',
                'td': 'landed / attempted',
                'submission_att': int,
                'reversals': int,
                'total_control_time': 'M:SS'
            },
            'per_round': {
                 1: {....},
                 2: {....},
                 ....   
            }
        }
    """
    try:
        grappling_stats = {}

        overall_table = fight_stats[1].find('tbody').find('tr').find_all('td')

        def parse_totals_table(table: BeautifulSoup) -> Dict[str, Dict[str, str | int]]:

            # Total knockdowns per fighter (int)
            kd_1, kd_2 = _get_int_counts(table, TargetTotalColumns.KnockDowns)

            # Total strikes per fighter 'landed / attempted'
            total_strikes_1, total_strikes_2 = _get_attempted_stats(table, TargetTotalColumns.TotalStrikes)

            # Total takedowns per fighter 'landed / attempted'
            td_1, td_2 = _get_attempted_stats(table, TargetTotalColumns.TakeDowns)

            # Total submission attempts per fighter (int)
            submission_att_1, submission_att_2 = _get_int_counts(table, TargetTotalColumns.SubmissionAttempts)

            # Total reversals per fighter (int)
            reversals_1, reversals_2 = _get_int_counts(table, TargetTotalColumns.Reversals)

            # Total control time per fighter 'M:SS'
            total_control_time_1, total_control_time_2 = [count.get_text(strip=True) for count in table[TargetTotalColumns.ControlTime].find_all('p')]

            return {
                'fighter_a': {
                    GrapplingStatsKeys.KnockDowns: kd_1,
                    GrapplingStatsKeys.TotalStrikes: total_strikes_1,
                    GrapplingStatsKeys.TakeDowns: td_1,
                    GrapplingStatsKeys.SubmissionAtts: submission_att_1,
                    GrapplingStatsKeys.Reversals: reversals_1,
                    GrapplingStatsKeys.TotalCtrl: total_control_time_1
                },
                'fighter_b': {
                    GrapplingStatsKeys.KnockDowns: kd_2,
                    GrapplingStatsKeys.TotalStrikes: total_strikes_2,
                    GrapplingStatsKeys.TakeDowns: td_2,
                    GrapplingStatsKeys.SubmissionAtts: submission_att_2,
                    GrapplingStatsKeys.Reversals: reversals_2,
                    GrapplingStatsKeys.TotalCtrl: total_control_time_2
                }
            }

        overall_stats = parse_totals_table(overall_table)

        rounds_tables = fight_stats[2].find('table').find_all('tr')
        per_round = {i: parse_totals_table(rounds_tables[i].find_all('td')) for i in range(1, final_round+1)}

        grappling_stats.update(overall_stats) 
        grappling_stats['per_round'] = per_round

        return grappling_stats
    
    except Exception as e:
        raise ValueError(f"Failed to fetch grappling stats! Reason: {e}")


def _get_striking_stats(fight_details: BeautifulSoup, fight_stats: BeautifulSoup, final_round: int) -> Dict[str, Any]:
    """
    Returns:
        {
            'fighter_a': {
                'significant_strikes: 'landed / attempted',
                'head_strikes': 'landed / attempted',
                'body_strikes': 'landed / attempted',
                'leg_strikes': 'landed / attempted',
                'distance_strikes': 'landed / attempted',
                'clinch_strikes': 'landed / attempted',
                'ground_strikes': 'landed / attempted'
            },
            'fighter_b': {
                'significant_strikes': 'landed / attempted',
                'head_strikes': 'landed / attempted',
                'body_strikes': 'landed / attempted',
                'leg_strikes': 'landed / attempted',
                'distance_strikes': 'landed / attempted',
                'clinch_strikes': 'landed / attempted',
                'ground_strikes': 'landed / attempted'
            },
            'per_round': {
                 1: {....},
                 2: {....},
                 ....   
            }
        }
    """
    try:
        striking_stats = {}

        overall_table = fight_details.find_all('table')[2].find_all('td')

        def parse_striking_table(table: BeautifulSoup):
            # Total significant strikes 'landed / attempted'
            significant_strikes_1, significant_strikes_2 = _get_attempted_stats(table, TargetStrikingColumn.Significant)

            # Total head strikes 'landed / attempted'
            head_strikes_1, head_strikes_2 = _get_attempted_stats(table, TargetStrikingColumn.Head)

            # Total body strikes 'landed / attempted'
            body_strikes_1, body_strikes_2 = _get_attempted_stats(table, TargetStrikingColumn.Body)

            # Total leg strikes 'landed / attempted'
            leg_strikes_1, leg_strikes_2 = _get_attempted_stats(table, TargetStrikingColumn.Leg)

            # Total distance strikes 'landed / attempted'        
            distance_strikes_1, distance_strikes_2 = _get_attempted_stats(table, TargetStrikingColumn.Distance)

            # Total clinch strikes 'landed / attempted'        
            clinch_strikes_1, clinch_strikes_2 = _get_attempted_stats(table, TargetStrikingColumn.Clinch)

            # Total ground strikes 'landed / attempted'  
            ground_strikes_1, ground_strikes_2 = _get_attempted_stats(table, TargetStrikingColumn.Ground)

            return {
                'fighter_a': {
                    'significant_strikes': significant_strikes_1,
                    'head_strikes': head_strikes_1,
                    'body_strikes': body_strikes_1,
                    'leg_strikes': leg_strikes_1,
                    'distance_strikes': distance_strikes_1,
                    'clinch_strikes': clinch_strikes_1,
                    'ground_strikes': ground_strikes_1
                },
                'fighter_b': {
                    'significant_strikes': significant_strikes_2,
                    'head_strikes': head_strikes_2,
                    'body_strikes': body_strikes_2,
                    'leg_strikes': leg_strikes_2,
                    'distance_strikes': distance_strikes_2,
                    'clinch_strikes': clinch_strikes_2,
                    'ground_strikes': ground_strikes_2
                }
            }

        overall_stats = parse_striking_table(overall_table)

        rounds_tables = fight_stats[4].find('table').find_all('tr')
        per_round = {i: parse_striking_table(rounds_tables[i].find_all('td')) for i in range(1, final_round+1)}

        striking_stats.update(overall_stats)  
        striking_stats['per_round'] = per_round

        return striking_stats
    
    except Exception as e:
        raise ValueError(f"Failed to fetch striking stats! Reason: {e}")

def _scrape_fight_data(url: str, fight_path: Path) -> FightEntry:
    try:
        response = requests.get(url)
        html_content = response.text
        soup = BeautifulSoup(html_content, 'html.parser')

        stats_container = soup.find('section', class_='b-statistics__section_details').find('div', class_='l-page__container')

        # Get event name
        event_name = (
        stats_container
        .find('h2', class_='b-content__title')
        .find('a')
        .get_text(strip=True)
        )

        fight_details = stats_container.find('div', class_='b-fight-details')
        fight_stats = fight_details.find_all('section', class_='b-fight-details__section')

        fighter_a, fighter_b, winner = _get_fighters_names(fight_details)
        metadata = _get_fight_metadata(fight_details)
        grappling_stats = _get_grappling_stats(fight_stats, metadata[MetadataKeys.FinalRound])
        striking_stats = _get_striking_stats(fight_details, fight_stats, metadata[MetadataKeys.FinalRound])

        set_rounds_time = metadata[MetadataKeys.TimeFormat].split(' ')[2].strip("()").split('-')
        actual_rounds_time = [f"{set_rounds_time[i]}:00" for i in range(metadata[MetadataKeys.FinalRound]-1)]
        actual_rounds_time.append(metadata[MetadataKeys.EndTime])

        def create_stat_pair(entry: str) -> Tuple[int, int]:
            landed, attempted = [int(s.strip()) for s in entry.split('/')]
            pair = StatPair(landed=landed, attempted=attempted)
            return pair

        def create_round_performances(round: Optional[int] = None) -> Tuple[FighterRoundPerformance, FighterRoundPerformance]:
            stats = {'fighter_a': None, 'fighter_b': None}

            for fighter in {'fighter_a', 'fighter_b'}:
                if round:
                    grappling_subset = grappling_stats['per_round'][round][fighter]
                    striking_subset = striking_stats['per_round'][round][fighter]
                else:
                    grappling_subset = grappling_stats[fighter]
                    striking_subset = striking_stats[fighter]


                grappling = GrapplingStats(
                    takedowns=create_stat_pair(grappling_subset[GrapplingStatsKeys.TakeDowns]),
                    submission_attempts=grappling_subset[GrapplingStatsKeys.SubmissionAtts],
                    reversals=grappling_subset[GrapplingStatsKeys.Reversals],
                    control_time=grappling_subset[GrapplingStatsKeys.TotalCtrl]
                )
                striking = StrikingStats(
                    total_strikes=create_stat_pair(grappling_subset[GrapplingStatsKeys.TotalStrikes]),
                    significant_strikes=create_stat_pair(striking_subset[StrikingStatsKeys.Significant]),
                    head=create_stat_pair(striking_subset[StrikingStatsKeys.Head]),
                    body=create_stat_pair(striking_subset[StrikingStatsKeys.Body]),
                    leg=create_stat_pair(striking_subset[StrikingStatsKeys.Leg]),
                    distance=create_stat_pair(striking_subset[StrikingStatsKeys.Distance]),
                    clinch=create_stat_pair(striking_subset[StrikingStatsKeys.Clinch]),
                    ground=create_stat_pair(striking_subset[StrikingStatsKeys.Ground]),
                )

                knockdowns = grappling_subset[GrapplingStatsKeys.KnockDowns]

                round_performance = FighterRoundPerformance(
                    fighter_name=fighter_a if fighter == "fighter_a" else fighter_b,
                    knockdowns=knockdowns,
                    striking=striking,
                    grappling=grappling
                )

                stats[fighter] = round_performance

            return stats['fighter_a'], stats['fighter_b']

        def construct_stats_schemas() -> Tuple[Dict[str, FighterRoundPerformance], List[RoundData]]:

            fighter_a_stats, fighter_b_stats = create_round_performances()
            total_stats = {'fighter_a': fighter_a_stats, 'fighter_b': fighter_b_stats}
            rounds = []

            for i in range(1, metadata[MetadataKeys.FinalRound]+1):
                fighter_a_stats, fighter_b_stats = create_round_performances(i)

                round_data = RoundData(
                    round_number=i,
                    duration=actual_rounds_time[i-1],
                    fighter_a_stats=fighter_a_stats,
                    fighter_b_stats=fighter_b_stats,
                )

                rounds.append(round_data)

            return total_stats, rounds

        fight_metadata = FightMetadata(
            fighter_a=fighter_a,
            fighter_b=fighter_b,
            event_name=event_name,
            weight_class=metadata[MetadataKeys.WeightClass],
            referee=metadata[MetadataKeys.Referee],
            winner=winner,
            method=metadata[MetadataKeys.Method],
            final_round=metadata[MetadataKeys.FinalRound],
            judges_scores=metadata[MetadataKeys.JudgeScores],
            time_format=metadata[MetadataKeys.TimeFormat]
        )

        total_stats, rounds = construct_stats_schemas()

        def create_id() -> str:
            hash = url.split('/')[-1]
            last_name_a = fighter_a.split(' ')[-1].strip().lower()
            last_name_b = fighter_b.split(' ')[-1].strip().lower()
            sorted_names = sorted([last_name_a, last_name_b])
            return f"{sorted_names[0]}_{sorted_names[1]}_{hash}"

        fight_entry = FightEntry(
            fight_id=create_id(),
            local_path=str(fight_path),
            ufc_stats_url=url,
            metadata=fight_metadata,
            total_stats=total_stats,
            rounds=rounds
        )

        return fight_entry

    except Exception as e:
        raise ValueError(f"Failed to scrape fight data! Reason: {e}")

def generate_manifest(process_skipped_files: bool = False):
    fights = []
    validation_log = []
    skip_files = []

    fights_manifest = None
    manifest_path = config.dataset_settings.fights_metadata / "manifest.json"
    manifest_exists = manifest_path.exists()

    if manifest_exists:
        try:
            fights_manifest = FightsManifest.model_validate_json(manifest_path.read_text()) 
        except Exception as e:
            raise ValueError(f"Existing manifest is corrupted, delete it for a new one to be created. Reason: {e}")            

    def create_validation_error(file: Path, issue: str):
        validation_error = ValidationError(
            fight_name=file.stem,
            extension=file.suffix,
            issue=issue
        )
        validation_log.append(validation_error)
        skip_files.append(str(file))

    for file in tqdm(EXISTING_FILES, desc="Generating manifest..."):

        if not process_skipped_files and manifest_exists and str(file) in fights_manifest.skip_files: continue

        try:
            file_name, file_stem, file_extension = file.name, file.stem, file.suffix

            if file_extension.lower() not in SUPPORTED_EXTENSIONS:
                create_validation_error(file, f"File {file} has an unsupported extension ({file_extension}).")
                continue

            if not _file_has_mapping(file_stem):
                create_validation_error(file, f"File {file} does not have a mapping.")
                continue

            url = MAPPING[MAPPING['name'] == file_stem].iloc[0].link
            url_hash = url.split('/')[-1] 

            if manifest_exists and fights_manifest.get_fight_by_hash(url_hash): 
                continue

            fight_entry = _scrape_fight_data(url, file)

            metadata = fight_entry.metadata
            health_check = _check_file_health(file_stem, metadata.fighter_a, metadata.fighter_b, metadata.event_name)

            if health_check:
                create_validation_error(file, f"File didn't pass the health check. Reason: {health_check}")
                continue

            fights.append(fight_entry)

        except Exception as e:
            create_validation_error(file, f"Failed to generate manifest for {file}! Reason: {e}")

    try:
        if manifest_exists:
            fights_manifest.fights += fights
            fights_manifest.validation_log += validation_log
            fights_manifest.skip_files += skip_files
        else:
            fights_manifest = FightsManifest(
                fights=fights,
                validation_log=validation_log,
                skip_files=skip_files
            )

        manifest_json = fights_manifest.model_dump_json(indent=2)
        manifest_path.write_text(manifest_json)

    except Exception as e:
        raise ValueError(f"Failed to generate fights manifest! Reason: {e}")


if __name__ == '__main__':
    generate_manifest(process_skipped_files=False)