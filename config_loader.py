# SPDX-FileCopyrightText: 2026 Kristopher Nolte
# SPDX-License-Identifier: AGPL-3.0-only

"""
Configuration loader module for ITHILDIN wing analysis pipeline.

This module provides a unified configuration system that can dynamically load
configurations for different insect families (mosquito, drosophila, tsetse).

Available Families:
    - mosquito: Mosquito wing analysis with CNN classification
    - drosophila: Drosophila wing analysis (no CNN classification)
    - tsetse: Tsetse fly wing analysis (no CNN classification)
"""

import os
import torch

def _detect_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Determine root path: use environment variable if set, otherwise use current directory
_DEFAULT_ROOT = os.path.dirname(os.path.abspath(__file__))
_ROOT_PATH = os.environ.get("ITHILDIN_ROOT", _DEFAULT_ROOT)

# ========== Mosquito Configuration ==========
MOSQUITO_CONFIG = { 
    "family": "culicidae", # Family name
    "has_classification": True, # Whether the family has a trained classification model (True for mosquito, False for drosophila and tsetse)
    "root_path": _ROOT_PATH, # Root path for the project, can be set via ITHILDIN_ROOT environment variable
    "device": _detect_device(), # Device to run inference on (e.g., "cpu" or "cuda")
    "segmentation_image_size": (640, 320), # Input size for segmentation model
    "landmark_image_size": (480, 240), # Input size for landmark model
    "classifier_image_size": (480, 240), # Input size for classification model
    "contrast": None, 
    "model_paths": {
        "segmentation": "training/models_mosquito/segmentation_weights_fold-0_mosquito.pth", # Path to segmentation model weights
        "landmark": "training/models_mosquito/landmark_weights_fold-0_data_mosquito.pth", # Path to landmark model weights
        "classification": "training/models_mosquito/mosquito_classifier_1_evaluation.pth" # Path to classification model weights
    },
    "N_landmarks": 17, # Number of fixed landmarks
    "N_semilandmarks": 52, # Total number of semilandmarks (sum of semilandmarks across all connections)
    "index_most_left_landmark": 0, # Index of the most left landmark (used for orientation)
    "index_most_right_landmark": 5, # Index of the most right landmark (used for orientation)
    "wing_tip_side": "right", # Canonical tip side after align() (resolves the 180-deg rotation ambiguity)
    "index_most_upper_landmark": 1, # Index of the most upper landmark (used for orientation)
    "index_most_lower_landmark": 8, # Index of the most lower landmark (used for orientation)
    "allowed_connections": [ # List of allowed connections between landmarks for semilandmark placement
        (0, 1), (0, 14),       
        (1, 2),                 
        (2, 3), (2, 15),        
        (3, 4), (3, 15),       
        (4, 5), (4, 13),       
        (5, 6), (5, 16),    
        (6, 7), (6, 16),  
        (7, 8), (7, 10), 
        (8, 9),             
        (9, 10),         
        (12, 16),         
        (14, 15),           
    ],
    "not_allowed_connections": [ # List of not allowed connections between landmarks (used to define the failure for semilandmark placement)
        (0, 2), (0, 9), (0, 10), (0, 11), (0, 12), (0, 13),
        (1, 3), (1, 14), (1, 13),
        (2, 4), (2, 12), (2, 13), (2, 14),
        (3, 5), (3, 13), (3, 14),
        (4, 6), (4, 12), (4, 14), (4, 15), (4, 16),
        (5, 7), (5, 12), (5, 13), 
        (6, 8), (6, 10), (6, 12), (6, 13),
        (7, 9), (7, 11), (7, 12), (7, 16),
        (8, 10),
        (9, 11), (9, 12), (9, 13), (9, 14),
        (10, 12), (10, 13), (10, 16),
        (11, 13), (11, 14), (11, 15), (11, 16),
        (12, 15),
        (13, 15), (13, 16),
        (14, 16)
    ],
    "semilandmarks_per_connection": [(4), (4), (1), (1), (4), (1), (4), (1), (4), (1), (4), (1), (4), (1), (4), (4), (1), (4), (4),], # Number of semilandmarks per connection
    "classifier_species_list": [
        'Aedes aegypti', 'Aedes albopictus', 'Aedes annulipes-group',
        'Aedes caspius', 'Aedes cinereus-geminus-pair',
        'Aedes communis-punctor-pair', 'Aedes detritus-coluzzi-pair',
        'Aedes japonicus', 'Aedes koreicus', 'Aedes rusticus',
        'Aedes scapularis', 'Aedes sticticus', 'Aedes vexans',
        'Anopheles aquasalis', 'Anopheles claviger-petragnani-pair',
        'Anopheles coluzzii', 'Anopheles coustani-group',
        'Anopheles darlingi', 'Anopheles maculipennis s.l.',
        'Anopheles moucheti', 'Anopheles paludis', 'Anopheles stephensi',
        'Coquillettidia richiardii', 'Culex modestus',
        'Culex pipiens s.l.-torrentium-pair', 'Culex vishnui-group',
        'Culiseta annulata-subochrea-pair',
        'Culiseta morsitans-fumipennis-pair', 'Haemagogus janthinomys',
        'Haemagogus leucocelaenus', 'Limatus durhamii',
        'Sabethes albiprivus', 'Wyeomyia arthrostigma', 'other'
    ],

    "landmark_reference_path": "analysis/LDA_reference_dataframe_landmarks_mosquito.csv", # Path to reference dataframe for landmarks (used in LDA analysis)
    "semilandmark_reference_path": "analysis/LDA_reference_dataframe_semilandmarks_mosquito.csv", # Path to reference dataframe for semilandmarks (used in LDA analysis)
}

# ========== Drosophila Configuration ==========
DROSOPHILA_CONFIG = { 
    "family": "drosophilidae",
    "has_classification": False,
    "root_path": _ROOT_PATH,
    "device": _detect_device(),
    "segmentation_image_size": (640, 320),
    "landmark_image_size": (480, 240),
    "classifier_image_size": (480, 240),
    "contrast": "Soft",
    "model_paths": {
        "segmentation": "training/models_drosophila/segmentation_weights_fold-0_droso.pth",
        "landmark": "training/models_drosophila/landmark_weights_fold-0_data_droso.pth",
        "classification": "training/models_mosquito/mosquito_classifier_1_evaluation.pth" # Placeholder, not used 
    },
    "N_landmarks": 14,
    "N_semilandmarks": 26,
    "index_most_left_landmark": 3,
    "index_most_right_landmark": 6,
    "wing_tip_side": "right", # Canonical tip side after align() (resolves the 180-deg rotation ambiguity)
    "index_most_upper_landmark": 0,
    "index_most_lower_landmark": 10,
    "allowed_connections": [
        (0, 3), (0, 9), (0, 11),     
        (1, 2), (1, 5),              
        (2, 9),                      
        (4, 12),                     
        (5, 6),                      
        (6, 7), (6, 10),            
        (7, 12), (7, 13),          
        (8, 13),                     
        (10, 13)                     
    ],
    "not_allowed_connections": [],
    "semilandmarks_per_connection": [
        1, 4, 1, 1, 4, 4, 1, 1, 2, 3, 1, 1, 1, 1
    ],
    "classifier_species_list": [],
    "landmark_reference_path": "analysis/LDA_reference_dataframe_landmarks.csv",
    "semilandmark_reference_path": "analysis/LDA_reference_dataframe_semilandmarks.csv",
}

# ========== Tsetse Configuration ==========
TSETSE_CONFIG = {
    "family": "glossinidae",
    "has_classification": False,
    "root_path": _ROOT_PATH,
    "device": _detect_device(),
    "segmentation_image_size": (640, 320),
    "landmark_image_size": (480, 240),
    "classifier_image_size": (480, 240),
    "contrast": "Soft",
    "model_paths": {
        "segmentation": "training/models_tsetse/segmentation_weights_fold-0_tsetse.pth",
        "landmark": "training/models_tsetse/landmark_weights_fold-0_data_tsetse.pth",
        "classification": "training/models_mosquito/mosquito_classifier_1_evaluation.pth", # Placeholder, not used 
    },
    "N_landmarks": 11,
    "N_semilandmarks": 12,
    "index_most_left_landmark": 5,
    "index_most_right_landmark": 0,
    "wing_tip_side": "right", # Canonical tip side after align() (resolves the 180-deg rotation ambiguity)
    "index_most_upper_landmark": 1,
    "index_most_lower_landmark": 7,
    "allowed_connections": [
        (1, 2),
        (2, 3),
        (3, 4),
        (5, 6),
        (6, 7),
        (6, 9),
        (7, 10),
        (9, 10),
    ],
    "not_allowed_connections": [],
    "semilandmarks_per_connection": [3, 1, 3, 3, 2, 2, 5, 3],
    "classifier_species_list": [],
    "landmark_reference_path": "analysis/LDA_reference_dataframe_landmarks.csv",
    "semilandmark_reference_path": "analysis/LDA_reference_dataframe_semilandmarks.csv",
}

# ========== Psychodidae Configuration ==========
PSYCHODIDAE_CONFIG = { 
    "family": "psychodidae",
    "has_classification": False,
    "root_path": _ROOT_PATH,
    "device": _detect_device(),
    "segmentation_image_size": (640, 320),
    "landmark_image_size": (480, 240),
    "classifier_image_size": (480, 240),
    "contrast": None,
    "model_paths": {
        "segmentation": "training/models_psycho/segmentation_weights_fold-0_psycho.pth",
        "landmark": "training/models_psycho/landmark_weights_fold-0_data_psycho.pth", 
        "classification": "training/models_mosquito/mosquito_classifier_1_evaluation.pth" # Placeholder, not used 
    },
    "N_landmarks": 12, 
    "N_semilandmarks": 59, 
    "index_most_left_landmark": 0,
    "index_most_right_landmark": 4,
    "wing_tip_side": "right", # Canonical tip side after align() (resolves the 180-deg rotation ambiguity) 
    "index_most_upper_landmark": 0, 
    "index_most_lower_landmark": 7, 
    "allowed_connections": [
        (0,2), (0,11),
        (1,2),
        (2,3),
        (3,4), (3,0),
        (4,5), (4, 11),
        (5,6), 
        (6,7), (6,10),
        (7,8), (7,10),
        (8,9),
    ],
    "not_allowed_connections": [(0,1), (0,5), (0,10), (1, 11), (4,10), (6,11), (10, 11)], 
    "semilandmarks_per_connection": [
        5, 3,
        3,
        3,
        3, 5,
        1, 8,
        3,
        3, 8,
        3, 8,
        3,
    ],
    "classifier_species_list": ['Phlebotomus tobbi', 'Phlebotomus papatasi-duboscqi-pair',
       'Sergentomyia distincta-schwetzi-pair', 'Sergentomyia africana',
       'Sergentomyia ingrami', 'Phlebotomus sergenti',
       'Phlebotomus arabicus', 'Phlebotomus argentipes'], 

    "landmark_reference_path": "analysis/LDA_reference_dataframe_landmarks_sandfly.csv", 
    "semilandmark_reference_path": "analysis/LDA_reference_dataframe_semilandmarks_sandfly.csv", 
}

# Available insect families
AVAILABLE_FAMILIES = {
    "culicidae": MOSQUITO_CONFIG,
    "drosophilidae": DROSOPHILA_CONFIG,
    "glossinidae": TSETSE_CONFIG,
    "psychodidae": PSYCHODIDAE_CONFIG, # 
}

# Default configuration
_current_config = MOSQUITO_CONFIG


def get_config(family="culicidae"):
    """
    Get configuration for specified insect family.
    
    Args:
        family (str): Insect family name ('culicidae', 'drosophilidae', 'glossinidae', or 'psychodidae')
    
    Returns:
        dict: Configuration dictionary for the specified family
    
    Raises:
        ValueError: If family name is not recognized
    """
    if family not in AVAILABLE_FAMILIES:
        raise ValueError(
            f"Unknown family '{family}'. Available families: {list(AVAILABLE_FAMILIES.keys())}"
        )
    return AVAILABLE_FAMILIES[family]


def set_config(family="culicidae"):
    """
    Set the current global configuration to specified insect family.
    
    Args:
        family (str): Insect family name ('culicidae', 'drosophilidae', 'glossinidae', or 'psychodidae')
    
    Returns:
        dict: The new current configuration
    
    Raises:
        ValueError: If family name is not recognized
    """
    global _current_config
    _current_config = get_config(family)
    return _current_config


def get_current_config():
    """
    Get the currently active configuration.
    
    Returns:
        dict: Current configuration dictionary
    """
    return _current_config
