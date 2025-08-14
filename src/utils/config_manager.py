"""
Configuration Manager for the Droplet Freezing Detection System.
Handles loading and accessing configuration parameters from YAML files.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional


class ConfigManager:
    """
    Manages configuration settings for the Droplet Freezing Detection System.
    
    Loads configuration from YAML files and provides easy access to settings.
    """
    
    def __init__(self, config_path: str = "config/settings.yaml"):
        """
        Initialize the configuration manager.
        
        Args:
            config_path (str): Path to the configuration YAML file
        """
        self.config_path = Path(config_path)
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """
        Load configuration from YAML file.
        
        Returns:
            Dict[str, Any]: Configuration dictionary
        
        Raises:
            FileNotFoundError: If configuration file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        try:
            with open(self.config_path, 'r') as file:
                config = yaml.safe_load(file)
            return config
        except yaml.YAMLError as e:
            raise yaml.YAMLError(f"Error parsing YAML configuration: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value by key.
        
        Args:
            key (str): Configuration key (supports dot notation, e.g., 'video_processing.frame_rate')
            default (Any): Default value if key is not found
        
        Returns:
            Any: Configuration value or default
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_video_processing_config(self) -> Dict[str, Any]:
        """Get video processing configuration."""
        return self.get('video_processing', {})
    
    def get_droplet_detection_config(self) -> Dict[str, Any]:
        """Get droplet detection configuration."""
        return self.get('droplet_detection', {})
    
    def get_freezing_analysis_config(self) -> Dict[str, Any]:
        """Get freezing analysis configuration."""
        return self.get('freezing_analysis', {})
    
    def get_data_integration_config(self) -> Dict[str, Any]:
        """Get data integration configuration."""
        return self.get('data_integration', {})
    
    def get_output_config(self) -> Dict[str, Any]:
        """Get output configuration."""
        return self.get('output', {})
    
    def get_performance_config(self) -> Dict[str, Any]:
        """Get performance configuration."""
        return self.get('performance', {})
    
    def get_quality_config(self) -> Dict[str, Any]:
        """Get quality assurance configuration."""
        return self.get('quality', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration."""
        return self.get('logging', {})
    
    def reload(self):
        """Reload configuration from file."""
        self.config = self._load_config()
    
    def update(self, updates: Dict[str, Any]):
        """
        Update configuration with new values.
        
        Args:
            updates (Dict[str, Any]): Dictionary of updates to apply
        """
        def update_nested_dict(d, u):
            for k, v in u.items():
                if isinstance(v, dict) and k in d and isinstance(d[k], dict):
                    update_nested_dict(d[k], v)
                else:
                    d[k] = v
        
        update_nested_dict(self.config, updates)
    
    def save(self, path: Optional[str] = None):
        """
        Save current configuration to file.
        
        Args:
            path (str, optional): Path to save configuration. If None, saves to original path.
        """
        save_path = Path(path) if path else self.config_path
        
        with open(save_path, 'w') as file:
            yaml.dump(self.config, file, default_flow_style=False, indent=2)
    
    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-like access to configuration."""
        return self.get(key)
    
    def __contains__(self, key: str) -> bool:
        """Check if configuration contains a key."""
        return self.get(key) is not None 