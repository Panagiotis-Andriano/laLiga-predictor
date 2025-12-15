"""
Data processing module for LaLiga prediction system
Transforms raw match data into team season statistics for machine learning
Handles data parsing, calculation of team metrics and season standings
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass

@dataclass
class TeamSeasonStats:
    team: str
    points: int
    wins: int
    draws: int
    losses: int
    goals_for: int
    goals_against: int
    goal_diff: int
    position: int

class LaLigaDataProcessor:
    @staticmethod
    def parse_match_results(df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepares raw match data for processing

        Adds match result Home win(H), Draw(D) and Away win(A) if is missing
        Renames columns to match expected format
        Returns standarized DataFrame for further processing
        
        :param df: Raw match data with HomeTeam, AwayTEam, Full Time Home Goals(FTHG) and Full Time Away Goals(FTAG)
        :return: Processed data with standarized column names
        """
        df_processed = df.copy()

        #Calculate match result if not existing
        if 'FTR' not in df_processed.columns:
            df_processed['FTR'] = df_processed.apply(
                lambda row: 'H' if row['FTHG'] > row['FTAG'] else
                            'A' if row['FTHG'] < row['FTAG'] else 'D',
                axis = 1
            )

        #Standarize column names
        df_processed = df_processed.rename(columns={
            'HomeTeam': 'Team 1',
            'AwayTeam': 'Team 2',
            'FTHG': 'home_goals',
            'FTAG': 'away_goals'
        })

        return df_processed
    
    @staticmethod
    def calculate_season_stats(matches: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms match results into team season statistics

        Aggregate match results for each team. Calculate points, wins, draws and losses
        Sum goals scored and conceded. Compute goal difference
        Determine final league positions
        
        :param matches: Processed match data from parse_match results
        :return: DataFrame with team statistics and final predictions
        """

        from collections import defaultdict

        teams_stats = defaultdict(lambda: {
            "points": 0,
            "wins": 0, 
            "draws": 0,
            "losses": 0,
            "goals_for": 0,
            "goals_against": 0,
        })

        #Process each match and update team statistics
        for _, row in matches.iterrows():
            home, away = row['Team 1'], row['Team 2']
            hg, ag = row['home_goals'], row['away_goals']

            teams_stats[home]['goals_for'] += hg
            teams_stats[home]['goals_against'] += ag
            teams_stats[away]['goals_for'] += ag
            teams_stats[away]['goals_against'] += hg

            if hg > ag:
                teams_stats[home]['points'] += 3
                teams_stats[home]['wins'] += 1
                teams_stats[away]['losses'] += 1
            elif hg < ag:
                teams_stats[away]['points'] += 3
                teams_stats[away]['wins'] += 1
                teams_stats[home]['losses'] += 1
            else: 
                teams_stats[home]['points'] += 1
                teams_stats[home]['draws'] += 1
                teams_stats[away]['points'] += 1
                teams_stats[away]['draws'] += 1
        
        #Convert aggregated statistics to DataFrame
        data = []
        for team, stats in teams_stats.items():
            goal_diff = stats["goals_for"] - stats["goals_against"]
            data.append({
                "team": team,
                "points": stats["points"],
                "wins": stats["wins"],
                "draws": stats["draws"],
                "losses": stats["losses"],
                "goals_for": stats["goals_for"],
                "goals_against": stats["goals_against"],
                "goal_diff": goal_diff,
            })

        df = pd.DataFrame(data)

        #Sort teams to determine final positions
        df = df.sort_values(
            ["points", "goal_diff", "goals_for"],
            ascending=[False, False, False]
        ).reset_index(drop=True)

        df["position"] = df.index + 1

        return df
            
