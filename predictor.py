import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
from typing import Dict, List, Optional, Tuple
import logging
import timesfm
from sklearn.model_selection import train_test_split
import time
import json

logger = logging.getLogger(__name__)

class TimesFMPredictor:
    def __init__(self, dataset_path: str):
        """
        Initialize TimesFM-based resource predictor
        
        Args:
            dataset_path: Path to dataset directory containing synthetic data
        """
        self.dataset_path = dataset_path
        # self.synthetic_data_path = os.path.join(dataset_path, 'synthetic_data')  # Commented out
        self.bitbrains_path = os.path.join(dataset_path, 'bitbrains')
        
        # TimesFM model parameters
        self.context_len = 288  # 24 hours of 5-minute intervals
        self.horizon_len = 6   # Predict next 6 intervals (30 minutes)
        
        # Initialize TimesFM model
        self.model = None
        self.dataset_processed = False
        self.df_predictions = None
        self.current_predictions = None
        
        # Updated core mapping for local cluster (1, 2, 4 cores)
        self.core_mapping = {1: 0.1, 2: 0.2, 4: 0.4}
        
        # Prediction caching for 30-minute windows
        self.cached_predictions = {}  # {core_count: {'timestamp': datetime, 'predictions': [...]}}
        self.prediction_logs = []  # Store actual vs predicted for future training
        
        # Historical data for model training
        self.historical_data = None
        
        self._initialize_model()
        self._load_prediction_logs()
        
    def _load_prediction_logs(self):
        """Load existing prediction logs if available"""
        try:
            log_file = os.path.join(self.dataset_path, 'prediction_logs.json')
            if os.path.exists(log_file):
                with open(log_file, 'r') as f:
                    self.prediction_logs = json.load(f)
            else:
                self.prediction_logs = []
        except Exception as e:
            logger.error(f"Error loading prediction logs: {str(e)}")
            self.prediction_logs = []
    
    def _save_prediction_logs(self):
        """Save prediction logs to file"""
        try:
            log_file = os.path.join(self.dataset_path, 'prediction_logs.json')
            with open(log_file, 'w') as f:
                json.dump(self.prediction_logs, f, default=str)
        except Exception as e:
            logger.error(f"Error saving prediction logs: {str(e)}")
    
    def log_prediction_result(self, node_id: str, predicted_data: Dict, actual_values: List[float]):
        """
        Log prediction results for future model improvement
        
        Args:
            node_id: Node identifier
            predicted_data: Dict containing 'timestamps' and 'predictions'
            actual_values: Actual measured values
        """
        try:
            log_entry = {
                'timestamp': datetime.now().isoformat(),
                'node_id': node_id,
                'predicted': predicted_data['predictions'],
                'predicted_timestamps': predicted_data['timestamps'],
                'actual': actual_values,
                'core_count': int(node_id) if node_id.isdigit() else 1
            }
            self.prediction_logs.append(log_entry)
            
            # Keep only last 1000 entries to manage memory
            if len(self.prediction_logs) > 1000:
                self.prediction_logs = self.prediction_logs[-1000:]
            
            self._save_prediction_logs()
            
        except Exception as e:
            logger.error(f"Error logging prediction result: {str(e)}")
    
    def _combine_training_data(self) -> Optional[pd.DataFrame]:
        """
        Combine historical data with prediction logs for training
        
        Returns:
            Combined DataFrame for model training
        """
        try:
            combined_data = []
            
            # Load historical data
            if self.historical_data is None:
                try:
                    # Since ResourcePredictor is removed, we'll just create an empty dataframe.
                    # A more sophisticated implementation would be needed for a real-world scenario.
                    self.historical_data = pd.DataFrame()
                except Exception as e:
                    logger.warning(f"Could not load historical data: {str(e)}")
                    self.historical_data = pd.DataFrame()  # Empty dataframe as fallback
            
            # Convert historical data to training format (limit for faster processing)
            if not self.historical_data.empty:
                # Take only the last 500 records per core for faster processing
                historical_limited = self.historical_data.groupby('unique_id').tail(500).reset_index(drop=True)
                
                for _, row in historical_limited.iterrows():
                    combined_data.append({
                        'timestamp': row['ds'],
                        'unique_id': row['unique_id'],
                        'cpu_usage': row['cpu_usage'],
                        'source': 'historical'
                    })
            
            # Add prediction logs as actual measurements
            for log_entry in self.prediction_logs:
                if 'actual' in log_entry and log_entry['actual']:
                    timestamp = datetime.fromisoformat(log_entry['timestamp'])
                    for i, actual_val in enumerate(log_entry['actual']):
                        combined_data.append({
                            'timestamp': timestamp + timedelta(minutes=i*5),
                            'unique_id': log_entry['core_count'],
                            'cpu_usage': actual_val,
                            'source': 'real_measurements'
                        })
            
            if combined_data:
                df = pd.DataFrame(combined_data)
                df = df.sort_values('timestamp').drop_duplicates(subset=['timestamp', 'unique_id'])
                
                # Rename columns for TimesFM compatibility
                df.rename(columns={
                    'timestamp': 'ds',
                    'cpu_usage': 'target'
                }, inplace=True)
                
                return df
            else:
                logger.warning("No training data available")
                return None
                
        except Exception as e:
            logger.error(f"Error combining training data: {str(e)}")
            return None
        
    def _initialize_model(self):
        """Initialize the TimesFM model"""
        try:
            self.model = timesfm.TimesFm(
                            hparams=timesfm.TimesFmHparams(
                                context_len=self.context_len,  # 24 hours of 5-minute intervals
                                horizon_len=self.horizon_len,  # recommended to be <= context_len
                                num_layers=50,
                            ),
                            checkpoint=timesfm.TimesFmCheckpoint(
                                huggingface_repo_id="google/timesfm-2.0-500m-pytorch"),
                        )
            logger.info("TimesFM model initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize TimesFM model: {str(e)}")
            logger.info("Model will be unavailable - predictions will return None")
            self.model = None
    
    # def load_synthetic_data(self) -> pd.DataFrame:
    #     """
    #     Load synthetic data from CSV files for different core configurations
    #     COMMENTED OUT - Using historical + real data instead
    #     """
    #     # Commented out as per requirements
    #     pass

    def train_model(self, core_count: int) -> Optional[pd.DataFrame]:
        """
        Train TimesFM model on combined historical + real data and return predictions
        
        Returns:
            DataFrame containing predictions if successful, None otherwise
        """
        try:
            if self.model is None:
                logger.warning("TimesFM model not available, cannot make predictions")
                return None
                
            # Get combined training data
            df = self._combine_training_data()
            if df is None or len(df) == 0:
                logger.warning("No training data available")
                return None
            
            # Split data for training and testing
            # df_train, df_test = train_test_split(df, test_size=0.2, shuffle=False)
            df_train = df[df['unique_id'] == core_count].copy()
            # Make predictions
            predictions = self._make_timesfm_predictions(df_train)
            
            # Store predictions
            self.df_predictions = predictions
            self.dataset_processed = True
            
            return predictions
            
        except Exception as e:
            logger.error(f"Error training TimesFM model: {str(e)}")
            return None
    
    def _make_timesfm_predictions(self, df_train: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions using TimesFM model
        
        Args:
            df_train: Training data
            df_test: Test data
            
        Returns:
            DataFrame with predictions
        """
        try:
            # For efficiency, make predictions only once instead of iterating
            # Use only a subset of training data to speed up predictions
            
            # Limit training data to last 1000 records per unique_id for faster processing
            # df_train_limited = df_train.groupby('unique_id').tail(1000).reset_index(drop=True)
            
            start_time = time.time()
            
            # Make single prediction
            predictions = self.model.forecast_on_df(
                inputs=df_train,
                freq='5min',
                value_name="target"
            )
            
            return predictions
            
        except Exception as e:
            logger.error(f"Error making TimesFM predictions: {str(e)}")
            raise
    
    def get_node_predictions(self, node_id: str) -> Optional[Dict]:
        """
        Get CPU usage predictions for a specific node
        
        Args:
            node_id: Node identifier (should correspond to core count: 1, 2, or 4)
            
        Returns:
            Dict with 'timestamps' and 'predictions' keys, or None if no predictions available
        """
        try:
            # Convert node_id to core count (updated for 1, 2, 4 cores)
            core_count = int(node_id) if node_id.isdigit() else 1
            
            # Check if we have cached predictions that are still valid
            cached_pred = self._get_cached_predictions(core_count)
            if cached_pred is not None:
                return cached_pred
            
            if self.model is not None:
                # Train model only once if not already processed
                if not self.dataset_processed:
                    result = self.train_model(core_count)
                    if result is None:
                        logger.warning("Model training failed")
                        return None
                
                # Use TimesFM for new predictions
                predictions_data = self._get_timesfm_predictions(core_count)
                if predictions_data is not None:
                    # Cache the predictions with timestamps
                    self._cache_predictions(core_count, predictions_data)
                    return predictions_data
                else:
                    logger.warning(f"TimesFM model failed to generate predictions for node {node_id}")
                    return None
            else:
                logger.warning(f"No model available for predictions for node {node_id}")
                return None
                
        except Exception as e:
            logger.error(f"Error getting predictions for node {node_id}: {str(e)}")
            return None
    
    def _get_cached_predictions(self, core_count: int) -> Optional[Dict]:
        """
        Check if we have valid cached predictions for the given core count
        
        Args:
            core_count: Number of cores
            
        Returns:
            Dict with 'timestamps' and 'predictions' if valid cache exists, None otherwise
        """
        try:
            if core_count not in self.cached_predictions:
                return None
            
            cached_data = self.cached_predictions[core_count]
            cached_timestamps = cached_data['timestamps']
            
            # Check if we have predictions for current or future timestamps
            current_time = datetime.now()
            
            # Find predictions that are still valid (future timestamps)
            valid_indices = []
            valid_timestamps = []
            valid_predictions = []
            
            for i, timestamp_str in enumerate(cached_timestamps):
                if timestamp_str and timestamp_str.strip():  # Skip empty timestamps
                    try:
                        timestamp = datetime.fromisoformat(timestamp_str) if isinstance(timestamp_str, str) else timestamp_str
                        if timestamp > current_time:
                            valid_indices.append(i)
                            valid_timestamps.append(timestamp_str)
                            valid_predictions.append(cached_data['predictions'][i])
                    except ValueError:
                        # Skip invalid timestamp strings
                        continue
            
            if valid_predictions:
                return {
                    'timestamps': valid_timestamps,
                    'predictions': valid_predictions
                }
            else:
                # Cache is expired - remove it
                del self.cached_predictions[core_count]
                return None
            
        except Exception as e:
            logger.error(f"Error checking cached predictions: {str(e)}")
            return None
    
    def _cache_predictions(self, core_count: int, predictions_data: Dict):
        """
        Cache predictions with timestamps
        
        Args:
            core_count: Number of cores
            predictions_data: Dict containing 'timestamps' and 'predictions'
        """
        try:
            self.cached_predictions[core_count] = {
                'timestamps': predictions_data['timestamps'].copy(),
                'predictions': predictions_data['predictions'].copy()
            }
        except Exception as e:
            logger.error(f"Error caching predictions: {str(e)}")
    
    def _get_timesfm_predictions(self, core_count: int) -> Optional[Dict]:
        """Get predictions using TimesFM model"""
        try:
            # Get current prediction slice (model should already be trained)
            if self.current_predictions is None:
                self.current_predictions = self._extract_prediction_sequence()
            
            # Get predictions for the specific core configuration (updated for 1, 2, 4 cores)
            if core_count in [1, 2, 4]:
                core_index = [1, 2, 4].index(core_count)
                predictions = self.current_predictions['predictions'][core_index, :].tolist()
                timestamps = self.current_predictions['timestamps'][core_index].tolist()
                
                # Note: Not updating predictions for next iteration to preserve all 6 predictions
                # self._update_prediction_sequence()  # Commented out to keep all predictions
                
                return {
                    'timestamps': timestamps,
                    'predictions': predictions
                }
            else:
                logger.warning(f"Unsupported core count: {core_count}")
                return None
                
        except Exception as e:
            logger.error(f"Error getting TimesFM predictions: {str(e)}")
            return None
    
    # def _get_synthetic_predictions(self, core_count: int) -> List[float]:
    #     """
    #     Get predictions based on synthetic data patterns
    #     COMMENTED OUT - Using historical + real data instead
    #     """
    #     # Commented out as per requirements
    #     pass
    
    # def _get_fallback_predictions(self, core_count: int) -> List[float]:
    #     """
    #     Get fallback predictions based on core configuration
    #     REMOVED - No fallback predictions, return None if model fails
    #     """
    #     # Removed as per requirements
    #     pass
    
    def _extract_prediction_sequence(self) -> Dict:
        """
        Extract next 6 predictions for each core configuration with timestamps
        
        Returns:
            Dict containing 'predictions' array and 'timestamps' array
        """
        try:
            if self.df_predictions is None:
                raise ValueError("No predictions available")
            
            unique_ids = [1, 2, 4]  # Updated for current node configurations
            num_values = 6
            predictions_result = np.zeros((len(unique_ids), num_values))
            timestamps_result = []
            
            # Extract values and timestamps for each unique_id
            for i, uid in enumerate(unique_ids):
                uid_data = self.df_predictions[self.df_predictions['unique_id'] == uid].head(num_values)
                
                # Get prediction values
                values = uid_data['timesfm'].values
                predictions_result[i, :len(values)] = values
                
                # Get timestamps for this core configuration
                if i == 0:  # Only need timestamps once since they should be the same for all cores
                    timestamps = uid_data['ds'].apply(
                        lambda x: x.isoformat() if hasattr(x, 'isoformat') else str(x)
                    ).tolist()
                    
                    # If we need more timestamps, generate future ones instead of empty strings
                    if len(timestamps) < num_values:
                        # Find the last valid timestamp and generate future ones
                        if timestamps:
                            try:
                                last_timestamp = pd.to_datetime(timestamps[-1])
                                for j in range(len(timestamps), num_values):
                                    # Add 5 minutes for each additional timestamp
                                    future_timestamp = last_timestamp + pd.Timedelta(minutes=(j - len(timestamps) + 1) * 5)
                                    timestamps.append(future_timestamp.isoformat())
                            except Exception as e:
                                # Fallback: use empty strings if timestamp parsing fails
                                while len(timestamps) < num_values:
                                    timestamps.append("")
                        else:
                            # No valid timestamps, pad with empty strings
                            while len(timestamps) < num_values:
                                timestamps.append("")
                    
                    timestamps_result = [timestamps for _ in range(len(unique_ids))]
                else:
                    # Use same timestamps for all cores
                    timestamps_result.append(timestamps_result[0])
            
            return {
                'predictions': predictions_result,
                'timestamps': np.array(timestamps_result)
            }
            
        except Exception as e:
            logger.error(f"Error extracting prediction sequence: {str(e)}")
            # Return empty arrays
            return {
                'predictions': np.zeros((3, 6)),
                'timestamps': np.array([[""] * 6 for _ in range(3)])
            }
    
    def _update_prediction_sequence(self):
        """Update prediction sequence by removing first occurrence of each core"""
        try:
            if self.df_predictions is not None:
                first_row_indices = self.df_predictions.groupby('unique_id').head(1).index
                self.df_predictions = self.df_predictions.drop(first_row_indices).reset_index(drop=True)
                
                # Extract new predictions with timestamps
                self.current_predictions = self._extract_prediction_sequence()
                
        except Exception as e:
            logger.error(f"Error updating prediction sequence: {str(e)}")
    
    def predict_resource_usage(self, node_id: str) -> Optional[Dict]:
        """
        Predict future CPU usage for a specific node using TimesFM
        
        Args:
            node_id: Identifier for the node
            
        Returns:
            Dict with 'timestamps' and 'predictions' keys, or None if no predictions available
        """
        return self.get_node_predictions(node_id)
    

if __name__ == "__main__":
    # Quick test with historical data only (optimized for speed)
    import logging
    logging.basicConfig(level=logging.INFO)
    
    predictor = TimesFMPredictor(dataset_path='/Users/ma7moud/Desktop/GAI/K8sGAI/datasets')
    core_count = 1  # Test with 1 core configuration
    # Train model once
    if predictor.model is not None:
        training_result = predictor.train_model(core_count=core_count)
    prediction_data = predictor.get_node_predictions(str(core_count))

    # Test prediction for different core configurations
    # core_preds = {}
    # for core_count in [1, 2, 4]:
    #     prediction_data = predictor.get_node_predictions(str(core_count))
    #     if prediction_data:
    #         core_preds[core_count] = prediction_data['predictions']

    # timeseries plot of the training data and predictions
    import matplotlib.pyplot as plt
    import pandas as pd
    
    plt.figure(figsize=(15, 8))
    
    # Plot historical data (last 50 points for better visibility)
    if predictor.historical_data is not None and not predictor.historical_data.empty:
        core_data = predictor.historical_data[predictor.historical_data['unique_id'] == core_count].tail(150)
        plt.plot(core_data['ds'], core_data['cpu_usage'], label=f'Historical {core_count} cores', alpha=0.7, color='blue')
    
    # Plot predictions with proper time alignment
    if predictor.df_predictions is not None and not predictor.df_predictions.empty:
        pred_data = predictor.df_predictions[predictor.df_predictions['unique_id'] == core_count]
        
        # Ensure predictions start from the last historical timestamp
        if not core_data.empty:
            last_historical_time = core_data['ds'].max()
            # Create future timestamps for predictions (starting 5 minutes after last historical)
            future_timestamps = []
            for i in range(len(pred_data)):
                future_time = last_historical_time + pd.Timedelta(minutes=(i+1)*5)
                future_timestamps.append(future_time)
            
            plt.plot(future_timestamps, pred_data['timesfm'], label=f'Predicted {core_count} cores', 
                    linestyle='--', color='orange', linewidth=2, marker='o', markersize=4)
        else:
            # Fallback: use prediction timestamps as-is
            plt.plot(pred_data['ds'], pred_data['timesfm'], label=f'Predicted {core_count} cores', 
                    linestyle='--', color='orange', linewidth=2)
            
    # print the historical start and historical end time + prediction start and endtime and their counts
    if predictor.historical_data is not None and not predictor.historical_data.empty:
        print(f"Historical data from {predictor.historical_data['ds'].min()} to {predictor.historical_data['ds'].max()} ({len(predictor.historical_data[predictor.historical_data['unique_id'] == core_count])} records)")
    if predictor.df_predictions is not None and not predictor.df_predictions.empty:
        print(f"Predictions from {predictor.df_predictions['ds'].min()} to {predictor.df_predictions['ds'].max()} ({len(predictor.df_predictions[predictor.df_predictions['unique_id'] == core_count])} records)")
        # print the distinct unique_ids in the predictions
        print(f"Prediction unique_ids: {predictor.df_predictions['unique_id'].unique()}")
    plt.xlabel('Time')
    plt.ylabel('CPU Usage (%)')
    plt.title('CPU Usage Predictions vs Historical Data (Time-Consistent View)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
