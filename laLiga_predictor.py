"""
LaLiga Predictor

Main module for predicting LaLiga 2025/2026 final standings
Uses Random Forest Classifier trained on historical season data

Usage
-----
Run the script from a terminal with Python 3. Ensure that
pandas, numpy and scikit-learn are installed. All required
CSV files should reside in the same directory as this script.

Example:

```
python laLiga_predictor.py
```

The script outputs a predicted ranking of the 20 clubs for the
2025/26 La Liga season.
"""
import os
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from config import SEASON_FILES, RANDOM_FOREST_PARAMS, FEATURES_COLUMNS
from data_processor import LaLigaDataProcessor

class LaLigaPredictor:

    def __init__(self, use_grid_search: bool = False):
        self.processor = LaLigaDataProcessor()
        self.model: Optional[Pipeline] = None
        self.use_grid_search = use_grid_search
        self.season_summaries: Dict[str, pd.DataFrame] = {}

    def load_and_process_seasons(self) -> None:
        """
        Load and process all seasons data form CSV files

        Read each season file, processes match results and calculates team statistics for that season
        """
        print("Loading and processing seasons...")
        for file_path in SEASON_FILES:
            season_name = os.path.basename(file_path).replace('la_liga_', '').replace('_clean.csv', '')

            try:
                raw_data = pd.read_csv(file_path)
                processed_matches = self.processor.parse_match_results(raw_data)
                season_stats = self.processor.calculate_season_stats(processed_matches)
                self.season_summaries[season_name] = season_stats

                print(f"{season_name}: {len(season_stats)} teams")
            except Exception as e:
                print(f"Error processing {season_name}: {e}")
                raise
    
    def prepare_training_data(self) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """
        Prepares training data from processed seasons

        Creates feature-target pairs using season N to predict season N+1
        For promoted teams uses statistics from the bottom 3 temas of previous season

        :return: X_train, y_train for training, latest_features for prediction
        """
        print("Preparing training data...")
        features_rows = []
        targets_rows = []

        # Sort seasons chronologically
        seasons_sorted = sorted(self.season_summaries.keys())

        for i in range(len(seasons_sorted) - 1):
            prev_season = seasons_sorted[i]
            curr_season = seasons_sorted[i+1]

            prev_season_stats = self.season_summaries[prev_season].set_index('team')
            curr_season_stats = self.season_summaries[curr_season].set_index('team')

            #Calculate default features for promoted teams (bottom 3 average)
            bottom_three = prev_season_stats.sort_values(
                ["points", "goal_diff", "goals_for"],
                ascending=[True, True, True]
            ).head(3)
            default_features = bottom_three[FEATURES_COLUMNS].mean().to_dict()

            # For each team in next season, get features from current season
            for team in curr_season_stats.index:
                # Team existed in previous season
                if team in prev_season_stats.index:
                    features = prev_season_stats.loc[team][FEATURES_COLUMNS].to_dict()
                else:
                    # New team (promoted) - use default features
                    features = {k: default_features[k] for k in FEATURES_COLUMNS}
                
                features_rows.append(features)
                targets_rows.append(curr_season_stats.loc[team, 'position'])
            
        X_train = pd.DataFrame(features_rows)
        y_train = pd.Series(targets_rows)

        #Prepare features for prediction
        latest_season = seasons_sorted[-1]
        latest_stats = self.season_summaries[latest_season].set_index("team")

        latest_features_rows = []
        for team in latest_stats.index:
            features = latest_stats.loc[team][FEATURES_COLUMNS].to_dict()
            latest_features_rows.append((team, features))
        latest_df_features = pd.DataFrame(
            [feats for _, feats in latest_features_rows], 
            index=[team for team, _ in latest_features_rows]
        )

        print(f"Training samples: {len(X_train)}")
        print(f"Features per sample: {len(FEATURES_COLUMNS)}")
        
        return X_train, y_train, latest_df_features
    
    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Train the Random Forest Model

        Standard training with predefined parameters
        Grid search for hyperparameter optimazation
        
        :param X_train: Training features
        :param y_train: Target positions
        """
        print("Training model...")
        if self.use_grid_search:
            #Hyperparameter tuning with grid search
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('rf', RandomForestClassifier(random_state=42))
            ])

            param_grid = {
                'rf__n_estimators': [100, 150, 200],
                'rf__max_depth': [8, 10, 12],
                'rf__min_samples_split': [2, 5, 10]
            }

            grid_search = GridSearchCV(
                pipeline, param_grid,
                cv=3, scoring='accuracy',
                n_jobs=-1, verbose=1
            )

            grid_search.fit(X_train, y_train)
            self.model = grid_search.best_estimator_

            print(f"Best parameters: {grid_search.best_params_}")
            print(f"Best CV accuracy: {grid_search.best_score_:.3f}")

        else: 
            #Standard training with predefined parameters
            self.model = Pipeline([
                ('scaler', StandardScaler()),
                ('rf', RandomForestClassifier(**RANDOM_FOREST_PARAMS))
            ])

            self.model.fit(X_train, y_train)

        #Cross-validation score
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=3, scoring='accuracy')
        print(f"Cross-validation accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

    def predict_standings(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Predict final standings for the next season
        
        :param features: Team features from most recent season
        :return: DataFrame with predicted standings
        """

        if self.model is None:
            raise ValueError("Model must be trained before prediction")
        
        #Predict positions for each team
        predicted_positions = self.model.predict(features)

        predictions = pd.DataFrame({
            "team": features.index,
            "expected_position": predicted_positions
        })
        
        #Sort and rank predictions
        predictions = predictions.sort_values("expected_position").reset_index(drop=True)
        predictions["predicted_rank"] = predictions.index + 1

        return predictions[["predicted_rank", "team", "expected_position"]]
    
    def evaluate_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Evaluate model performance on training data

        Prints classification report and overall accuracy
        
        :param X_train: Training features
        :param y_train: True positions
        """
        print("\nModel evaluation")
        y_pred = self.model.predict(X_train)
        print("\nClassification Report: ")
        print(classification_report(y_train, y_pred, zero_division=0))

        #Calculate accuracy from confusion matrix
        cm = confusion_matrix(y_train, y_pred)
        accuracy = np.trace(cm) / np.sum(cm)
        print(f"Overall accuracy: {accuracy:.3f}")

    def run(self) -> pd.DataFrame:
        """
        Execute the complete prediction pipeline

        Load and process data, prepare training data, train model
        Evaluate model and make predictions
        
        :return: DataFrame with predicted standings
        """
        print("La Liga Predictor 2025/2026")

        #Load data 
        self.load_and_process_seasons()
        if len(self.season_summaries) < 2:
            raise ValueError("Need at least 2 seasons for training!")

        #Prepare training data
        X_train, y_train, latest_features = self.prepare_training_data()

        #Train model
        self.train_model(X_train, y_train)

        #Evaluate model
        self.evaluate_model(X_train, y_train)

        #Predict the outcome
        print("\nPredicting 2025/2026 standings...")
        predictions = self.predict_standings(latest_features)

        print("Predicted La Liga 2025/2026 standings")
        for _, row in predictions.iterrows():
            print(f"{row['predicted_rank']:2}. {row['team']:<20} (expected: {row['expected_position']:.1f})") 

        return predictions
    

def main():
    try:
        predictor = LaLigaPredictor(use_grid_search=False)
        predictions = predictor.run()

        print("\nTop 4 Champions League spots:")
        top_4 = predictions.head(4)
        for _, row in top_4.iterrows():
            print(f"{row['predicted_rank']}. {row['team']}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()