"""
Data Integrator for the Droplet Freezing Detection System.
Handles temperature data loading and correlation with freezing events.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from scipy.interpolate import interp1d
import time
from datetime import datetime

from src.utils.logger import LoggerMixin


class DataIntegrator(LoggerMixin):
    """
    Integrates temperature data with freezing events.
    
    Handles CSV parsing, timestamp synchronization, and temperature interpolation
    to correlate exact freezing temperatures with detected events.
    """
    
    def __init__(self, config: object, logger: Optional[object] = None):
        """
        Initialize the data integrator.
        
        Args:
            config (ConfigManager): Configuration manager instance
            logger (Logger, optional): Logger instance
        """
        super().__init__(logger)
        self.config = config
        self.integration_config = config.get_data_integration_config()
        
        # Configuration parameters
        self.temperature_precision = self.integration_config.get('temperature_precision', 0.1)
        self.interpolation_method = self.integration_config.get('interpolation_method', 'linear')
        self.timestamp_tolerance = self.integration_config.get('timestamp_tolerance', 0.1)
        self.data_validation = self.integration_config.get('data_validation', True)
        
        # Data storage
        self.temperature_data = None
        self.interpolation_function = None
    
    def load_temperature_data(self, temp_log_path: Path) -> pd.DataFrame:
        """
        Load temperature data from CSV file.
        
        Args:
            temp_log_path (Path): Path to temperature log CSV file
        
        Returns:
            pd.DataFrame: Loaded temperature data
        
        Raises:
            FileNotFoundError: If temperature log file doesn't exist
            ValueError: If data format is invalid
        """
        self.log_step("Temperature Data Loading", f"Loading data from {temp_log_path}")
        
        if not temp_log_path.exists():
            raise FileNotFoundError(f"Temperature log file not found: {temp_log_path}")
        
        try:
            # Try to read CSV with different common formats
            temperature_data = self._read_csv_with_fallback(temp_log_path)
            
            # Validate and clean data
            temperature_data = self._validate_temperature_data(temperature_data)
            
            # Store for later use
            self.temperature_data = temperature_data
            
            self.log_info(f"Loaded {len(temperature_data)} temperature records")
            
            return temperature_data
            
        except Exception as e:
            self.log_error(f"Failed to load temperature data: {e}")
            raise
    
    def _read_csv_with_fallback(self, file_path: Path) -> pd.DataFrame:
        """
        Read CSV file with multiple format fallbacks.
        
        Args:
            file_path (Path): Path to CSV file
        
        Returns:
            pd.DataFrame: Loaded data
        """
        # Common CSV reading strategies
        strategies = [
            {'sep': ',', 'encoding': 'utf-8'},
            {'sep': ';', 'encoding': 'utf-8'},
            {'sep': '\t', 'encoding': 'utf-8'},
            {'sep': ',', 'encoding': 'latin1'},
            {'sep': ';', 'encoding': 'latin1'},
        ]
        
        for strategy in strategies:
            try:
                df = pd.read_csv(file_path, **strategy)
                if len(df) > 0 and len(df.columns) > 1:
                    self.log_debug(f"Successfully read CSV with strategy: {strategy}")
                    return df
            except Exception as e:
                self.log_debug(f"CSV read strategy failed {strategy}: {e}")
                continue
        
        # If all strategies fail, try with minimal parameters
        try:
            df = pd.read_csv(file_path)
            return df
        except Exception as e:
            raise ValueError(f"Unable to read CSV file with any strategy: {e}")
    
    def _validate_temperature_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate and clean temperature data.
        
        Args:
            df (pd.DataFrame): Raw temperature data
        
        Returns:
            pd.DataFrame: Validated and cleaned data
        """
        if not self.data_validation:
            return df
        
        # Check for required columns
        required_columns = self._identify_required_columns(df)
        
        # Standardize column names
        df = self._standardize_column_names(df, required_columns)
        
        # Clean and validate data
        df = self._clean_temperature_data(df)
        
        return df
    
    def _identify_required_columns(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Identify required columns in the temperature data.
        
        Args:
            df (pd.DataFrame): Temperature data
        
        Returns:
            Dict[str, str]: Mapping of required column types to actual column names
        """
        columns = df.columns.tolist()
        required_columns = {}
        
        # Look for time/timestamp columns
        time_keywords = ['time', 'timestamp', 'frame', 'second', 'minute', 'hour']
        for col in columns:
            if any(keyword in col.lower() for keyword in time_keywords):
                required_columns['time'] = col
                break
        
        # Look for temperature columns
        temp_keywords = ['temp', 'temperature', 'celsius', 'fahrenheit', 'kelvin']
        for col in columns:
            if any(keyword in col.lower() for keyword in temp_keywords):
                required_columns['temperature'] = col
                break
        
        # If no specific columns found, use first two columns
        if 'time' not in required_columns and len(columns) >= 2:
            required_columns['time'] = columns[0]
        
        if 'temperature' not in required_columns and len(columns) >= 2:
            required_columns['temperature'] = columns[1]
        
        if len(required_columns) < 2:
            raise ValueError(
                f"Could not identify time and temperature columns. "
                f"Available columns: {columns}"
            )
        
        return required_columns
    
    def _standardize_column_names(self, df: pd.DataFrame, required_columns: Dict[str, str]) -> pd.DataFrame:
        """
        Standardize column names for easier processing.
        
        Args:
            df (pd.DataFrame): Temperature data
            required_columns (Dict[str, str]): Column mapping
        
        Returns:
            pd.DataFrame: Data with standardized column names
        """
        # Create a copy to avoid modifying original
        df_std = df.copy()
        
        # Rename columns to standard names
        rename_mapping = {
            required_columns['time']: 'time',
            required_columns['temperature']: 'temperature'
        }
        
        df_std = df_std.rename(columns=rename_mapping)
        
        # Keep only the required columns
        df_std = df_std[['time', 'temperature']]
        
        return df_std
    
    def _clean_temperature_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and validate temperature data.
        
        Args:
            df (pd.DataFrame): Temperature data with standardized columns
        
        Returns:
            pd.DataFrame: Cleaned data
        """
        # Remove rows with missing values
        df_clean = df.dropna()
        
        # Convert time column to numeric if it isn't already
        if not pd.api.types.is_numeric_dtype(df_clean['time']):
            # Try to convert to datetime first, then to seconds
            try:
                df_clean['time'] = pd.to_datetime(df_clean['time'])
                # Convert to seconds from start
                start_time = df_clean['time'].iloc[0]
                df_clean['time'] = (df_clean['time'] - start_time).dt.total_seconds()
            except:
                # If datetime conversion fails, try numeric conversion
                df_clean['time'] = pd.to_numeric(df_clean['time'], errors='coerce')
                df_clean = df_clean.dropna()
        
        # Convert temperature to numeric
        df_clean['temperature'] = pd.to_numeric(df_clean['temperature'], errors='coerce')
        df_clean = df_clean.dropna()
        
        # Validate temperature range (reasonable for water freezing experiments)
        valid_temp_range = (-50, 50)  # Celsius
        df_clean = df_clean[
            (df_clean['temperature'] >= valid_temp_range[0]) & 
            (df_clean['temperature'] <= valid_temp_range[1])
        ]
        
        # Sort by time
        df_clean = df_clean.sort_values('time').reset_index(drop=True)
        
        # Remove duplicates
        df_clean = df_clean.drop_duplicates(subset=['time'])
        
        if len(df_clean) == 0:
            raise ValueError("No valid temperature data remaining after cleaning")
        
        self.log_info(f"Cleaned temperature data: {len(df_clean)} valid records")
        
        return df_clean
    
    def correlate_temperature_with_events(
        self, 
        freezing_events: List[Any], 
        temperature_data: pd.DataFrame, 
        frame_metadata: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Correlate freezing events with temperature data.
        
        Args:
            freezing_events (List[FreezingEvent]): Detected freezing events
            temperature_data (pd.DataFrame): Temperature data
            frame_metadata (Dict[str, Any]): Video frame metadata
        
        Returns:
            List[Dict[str, Any]]: Integrated data with temperatures
        """
        self.log_step("Temperature Correlation", f"Correlating {len(freezing_events)} events with temperature data")
        
        # Create interpolation function
        self._create_interpolation_function(temperature_data)
        
        # Get video timing information
        fps = frame_metadata.get('fps', 30)
        
        integrated_data = []
        
        for event in freezing_events:
            # Convert frame number to timestamp
            timestamp = event.frame_number / fps
            
            # Get temperature at this timestamp
            temperature = self._get_temperature_at_time(timestamp)
            
            # Create integrated data record
            data_record = {
                'droplet_id': event.droplet_id,
                'x_coordinate': 0,  # Will be filled by tracking data
                'y_coordinate': 0,  # Will be filled by tracking data
                'freezing_frame': event.frame_number,
                'freezing_time': timestamp,
                'freezing_temperature': temperature,
                'confidence_score': event.confidence,
                'notes': event.notes
            }
            
            integrated_data.append(data_record)
        
        self.log_info(f"Successfully correlated {len(integrated_data)} events with temperatures")
        
        return integrated_data
    
    def _create_interpolation_function(self, temperature_data: pd.DataFrame):
        """
        Create interpolation function for temperature data.
        
        Args:
            temperature_data (pd.DataFrame): Temperature data
        """
        if len(temperature_data) < 2:
            raise ValueError("Need at least 2 temperature data points for interpolation")
        
        times = temperature_data['time'].values
        temperatures = temperature_data['temperature'].values
        
        try:
            if self.interpolation_method == 'linear':
                self.interpolation_function = interp1d(
                    times, temperatures, 
                    kind='linear', 
                    bounds_error=False, 
                    fill_value='extrapolate'
                )
            elif self.interpolation_method == 'cubic':
                self.interpolation_function = interp1d(
                    times, temperatures, 
                    kind='cubic', 
                    bounds_error=False, 
                    fill_value='extrapolate'
                )
            else:
                # Default to linear
                self.interpolation_function = interp1d(
                    times, temperatures, 
                    kind='linear', 
                    bounds_error=False, 
                    fill_value='extrapolate'
                )
                
        except Exception as e:
            self.log_warning(f"Failed to create {self.interpolation_method} interpolation, using linear: {e}")
            self.interpolation_function = interp1d(
                times, temperatures, 
                kind='linear', 
                bounds_error=False, 
                fill_value='extrapolate'
            )
    
    def _get_temperature_at_time(self, timestamp: float) -> Optional[float]:
        """
        Get temperature at a specific timestamp using interpolation.
        
        Args:
            timestamp (float): Timestamp in seconds
        
        Returns:
            Optional[float]: Interpolated temperature or None if error
        """
        if self.interpolation_function is None:
            return None
        
        try:
            temperature = float(self.interpolation_function(timestamp))
            
            # Round to specified precision
            if self.temperature_precision > 0:
                temperature = round(temperature, int(-np.log10(self.temperature_precision)))
            
            return temperature
            
        except Exception as e:
            self.log_warning(f"Failed to interpolate temperature at time {timestamp}: {e}")
            return None
    
    def validate_data_integrity(self, temperature_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate the integrity of temperature data.
        
        Args:
            temperature_data (pd.DataFrame): Temperature data to validate
        
        Returns:
            Dict[str, Any]: Validation results
        """
        validation_results = {
            'total_records': len(temperature_data),
            'valid_records': 0,
            'missing_values': 0,
            'duplicate_timestamps': 0,
            'temperature_range': (None, None),
            'time_range': (None, None),
            'sampling_rate': None,
            'issues': []
        }
        
        if len(temperature_data) == 0:
            validation_results['issues'].append("No temperature data available")
            return validation_results
        
        # Check for missing values
        missing_values = temperature_data.isnull().sum().sum()
        validation_results['missing_values'] = missing_values
        
        # Check for duplicates
        duplicates = temperature_data.duplicated(subset=['time']).sum()
        validation_results['duplicate_timestamps'] = duplicates
        
        # Calculate ranges
        validation_results['temperature_range'] = (
            temperature_data['temperature'].min(),
            temperature_data['temperature'].max()
        )
        
        validation_results['time_range'] = (
            temperature_data['time'].min(),
            temperature_data['time'].max()
        )
        
        # Estimate sampling rate
        if len(temperature_data) > 1:
            time_diffs = temperature_data['time'].diff().dropna()
            validation_results['sampling_rate'] = time_diffs.median()
        
        # Count valid records
        valid_records = len(temperature_data) - missing_values
        validation_results['valid_records'] = valid_records
        
        # Identify issues
        if missing_values > 0:
            validation_results['issues'].append(f"{missing_values} missing values")
        
        if duplicates > 0:
            validation_results['issues'].append(f"{duplicates} duplicate timestamps")
        
        temp_range = validation_results['temperature_range']
        if temp_range[0] is not None and (temp_range[0] < -50 or temp_range[1] > 50):
            validation_results['issues'].append("Temperature values outside reasonable range")
        
        return validation_results
    
    def export_integrated_data(self, integrated_data: List[Dict[str, Any]], output_path: Path):
        """
        Export integrated data to CSV file.
        
        Args:
            integrated_data (List[Dict[str, Any]]): Integrated data
            output_path (Path): Output file path
        """
        if not integrated_data:
            self.log_warning("No integrated data to export")
            return
        
        # Convert to DataFrame
        df = pd.DataFrame(integrated_data)
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Export to CSV
        df.to_csv(output_path, index=False)
        
        self.log_info(f"Exported integrated data to {output_path}")
    
    def calculate_integration_metrics(self, integrated_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate metrics for data integration quality.
        
        Args:
            integrated_data (List[Dict[str, Any]]): Integrated data
        
        Returns:
            Dict[str, Any]: Integration metrics
        """
        if not integrated_data:
            return {'total_records': 0, 'successful_correlations': 0}
        
        # Count successful temperature correlations
        successful_correlations = len([
            d for d in integrated_data 
            if d.get('freezing_temperature') is not None
        ])
        
        # Temperature statistics
        temperatures = [
            d['freezing_temperature'] for d in integrated_data 
            if d.get('freezing_temperature') is not None
        ]
        
        temp_stats = {}
        if temperatures:
            temp_stats = {
                'mean_temperature': np.mean(temperatures),
                'std_temperature': np.std(temperatures),
                'min_temperature': np.min(temperatures),
                'max_temperature': np.max(temperatures),
                'temperature_range': np.max(temperatures) - np.min(temperatures)
            }
        
        metrics = {
            'total_records': len(integrated_data),
            'successful_correlations': successful_correlations,
            'correlation_rate': successful_correlations / len(integrated_data),
            **temp_stats
        }
        
        return metrics 