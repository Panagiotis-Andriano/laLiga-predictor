"""
Configuration file for LaLiga prediction system
Contains paths to data files, model parameters and feature defininitions
"""

#List of season data files in chronological order
SEASON_FILES = [
    "clean_data/la_liga_2020_2021_clean.csv",
    "clean_data/la_liga_2021_2022_clean.csv",
    "clean_data/la_liga_2022_2023_clean.csv", 
    "clean_data/la_liga_2023_2024_clean.csv",
    "clean_data/la_liga_2024_2025_clean.csv"
]

#Random Forest parameters
RANDOM_FOREST_PARAMS = {
    'n_estimators': 150,
    'max_depth': 10,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'random_state': 42,
    'class_weight': 'balanced_subsample',
    'n_jobs': -1
}

#Features extracted from each season statistics
FEATURES_COLUMNS = [
    'points', 
    'wins', 
    'draws', 
    'losses',
    'goals_for', 
    'goals_against', 
    'goal_diff'
]

