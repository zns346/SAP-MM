from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import pandas as pd
import re
import joblib
import os
from typing import List, Dict, Tuple, Any, Optional
import logging
from datetime import datetime
import json
import io
import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import spacy
from collections import defaultdict
import hashlib

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ISO Fastener Standardization API",
    description="API for standardizing industrial fastener names using ISO 9001 compliant rules",
    version="4.0.0"
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# DATA MODELS
# =========================

class Item(BaseModel):
    mmcode: str
    old_item_name: str

class StandardizationResponse(BaseModel):
    MMCODE: str
    OLD_ITEM_NAME: str
    NEW_ITEM_NAME: str
    NOTES: str
    CONFIDENCE: float

class BatchStandardizationRequest(BaseModel):
    items: List[Item]

class BatchStandardizationResponse(BaseModel):
    results: List[StandardizationResponse]
    summary: Dict[str, Any]
    processing_time: float

class BatchProcessingStatus(BaseModel):
    job_id: str
    status: str
    progress: float
    processed_count: int
    total_count: int
    estimated_time_remaining: float

class TrainingData(BaseModel):
    original_text: str
    standardized_name: str
    item_type: str
    dimensions: str
    material: str

class AnalyzeResponse(BaseModel):
    original_data: List[Dict]
    cleaned_data: List[Dict]
    total_rows: int
    total_columns: int
    file_info: Dict[str, Any]

class CleanUploadRequest(BaseModel):
    file_id: str

class TrainingRequest(BaseModel):
    training_data: List[Dict[str, str]]

class ModelStatusResponse(BaseModel):
    is_trained: bool
    training_samples: int
    pattern_count: int
    model_accuracy: Optional[float]
    last_trained: Optional[str]

# =========================
# GLOBAL CONFIGURATION
# =========================

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "fastener_standardizer_model.pkl")
DATA_PATH = os.path.join(os.path.dirname(__file__), "data")
MAX_ROWS = 2_000_000
CHUNK_SIZE = 10000

# Create directories if they don't exist
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
os.makedirs(DATA_PATH, exist_ok=True)

# =========================
# ISO COMPLIANT KNOWLEDGE BASE
# =========================

# ISO MATERIAL ABBREVIATIONS (STRICTLY FROM PROTOCOL)
ISO_MATERIALS = {
    # Primary materials
    "ST": "ST", "STEEL": "ST",
    "SS": "SS", "STAINLESS": "SS", "STAINLESS STEEL": "SS",
    "CS": "CS", "CARBON STEEL": "CS",
    "MS": "MS", "MILD STEEL": "MS",
    "AL": "AL", "ALUMINIUM": "AL", "ALUMINUM": "AL",
    "CU": "CU", "COPPER": "CU",
    "BR": "BR", "BRASS": "BR",
    "BRZ": "BRZ", "BRONZE": "BRZ",
    "ZN": "ZN", "ZINC": "ZN",
    "TI": "TI", "TITANIUM": "TI",
    "NI": "NI", "NICKEL": "NI",
    "PB": "PB", "LEAD": "PB",
    "FE": "FE", "IRON": "FE",
    "GI": "GI", "GALVANIZED IRON": "GI",
    "GA": "GA", "GALVANIZED": "GA",
    "HDG": "HDG", "HOT DIP GALVANIZED": "HDG",
    
    # High Tensile (Material Group)
    "HT": "HT", "HIGH TENSILE": "HT", "H.T": "HT", "H T": "HT", "H/T": "HT"
}

# ISO ITEM TYPES (STRICTLY FROM PROTOCOL)
ISO_ITEM_TYPES = {
    # Threaded Fasteners - Bolts
    "BOLT": "HEX BOLT",  # Default exception for generic "BOLT"
    "HEX BOLT": "HEX BOLT", "HEX HEAD BOLT": "HEX BOLT", "HEX.BOLT": "HEX BOLT",
    "CARRIAGE BOLT": "CARRIAGE BOLT", "COACH BOLT": "CARRIAGE BOLT",
    "LAG BOLT": "LAG BOLT", 
    "EYE BOLT": "EYE BOLT", 
    "U BOLT": "U BOLT", "J BOLT": "J BOLT", 
    "FLANGE BOLT": "FLANGE BOLT",
    
    # Threaded Fasteners - Screws
    "SCREW": "MACHINE SCREW",  # Default for generic "SCREW"
    "MACHINE SCREW": "MACHINE SCREW", 
    "WOOD SCREW": "WOOD SCREW",
    "SHEET METAL SCREW": "SHEET METAL SCREW",
    "SELF DRILLING SCREW": "SELF DRILLING SCREW",
    "SELF TAPPING SCREW": "SELF TAPPING SCREW",
    "SET SCREW": "SET SCREW", "GRUB SCREW": "SET SCREW",
    "THUMB SCREW": "THUMB SCREW",
    "SOCKET SCREW": "SOCKET SCREW", "ALLEN SCREW": "SOCKET SCREW", 
    "ALLEN HEAD SCREW": "SOCKET SCREW", "ALL.HEAD SCREW": "SOCKET SCREW",
    "SOCKET HEAD CAP SCREW": "SOCKET HEAD CAP SCREW",
    "CSK SCREW": "COUNTERSUNK SCREW", "COUNTERSUNK SCREW": "COUNTERSUNK SCREW",
    
    # Threaded Fasteners - Nuts
    "NUT": "HEX NUT",  # Default for generic "NUT"
    "HEX NUT": "HEX NUT", "HEXAGON NUT": "HEX NUT",
    "LOCK NUT": "LOCK NUT", 
    "WING NUT": "WING NUT", 
    "CAP NUT": "CAP NUT", "RED CAP NUT": "RED CAP NUT",
    "FLANGE NUT": "FLANGE NUT",
    "CASTLE NUT": "CASTLE NUT",
    "NYLON NUT": "NYLON LOCK NUT", "NYLOCK NUT": "NYLON LOCK NUT",
    
    # Threaded Fasteners - Studs
    "STUD": "STUD", "STUD BOLT": "STUD",
    
    # Non-Threaded Fasteners - Pins
    "PIN": "COTTER PIN",  # Default for generic "PIN"
    "COTTER PIN": "COTTER PIN",
    "DOWEL PIN": "DOWEL PIN",
    "SPRING PIN": "SPRING PIN",
    "CLEVIS PIN": "CLEVIS PIN",
    "SPLIT PIN": "SPLIT PIN",
    
    # Non-Threaded Fasteners - Rivets
    "RIVET": "SOLID RIVET",  # Default for generic "RIVET"
    "SOLID RIVET": "SOLID RIVET",
    "POP RIVET": "POP RIVET", "BLIND RIVET": "POP RIVET",
    
    # Non-Threaded Fasteners - Circlips
    "CIRCLIP": "CIRCLIP",
    "INTERNAL CIRCLIP": "INTERNAL CIRCLIP", "INSIDE CIRCLIP": "INTERNAL CIRCLIP",
    "EXTERNAL CIRCLIP": "EXTERNAL CIRCLIP", "OUTSIDE CIRCLIP": "EXTERNAL CIRCLIP", "OUTER CIRCLIP": "EXTERNAL CIRCLIP",
    
    # Concrete & Masonry Anchors
    "ANCHOR": "WEDGE ANCHOR",  # Default for generic "ANCHOR"
    "ANCHOR BOLT": "WEDGE ANCHOR",
    "WEDGE ANCHOR": "WEDGE ANCHOR",
    "SLEEVE ANCHOR": "SLEEVE ANCHOR",
    "DROP IN ANCHOR": "DROP IN ANCHOR",
    "CONCRETE SCREW": "CONCRETE SCREW",
    "PLASTIC WALL PLUG": "PLASTIC WALL PLUG",
    
    # Specialty & Inserts
    "THREADED INSERT": "THREADED INSERT",
    "RIVET NUT": "RIVET NUT",
    "HANGER BOLT": "HANGER BOLT",
    "WELDING STUD": "WELDING STUD",
    
    # Washers
    "WASHER": "FLAT WASHER",  # Default for generic "WASHER"
    "FLAT WASHER": "FLAT WASHER", "F/WASHER": "FLAT WASHER",
    "LOCK WASHER": "LOCK WASHER", "L/WASHER": "LOCK WASHER",
    "SPRING WASHER": "LOCK WASHER", "S/WASHER": "LOCK WASHER",
    "FENDER WASHER": "FENDER WASHER",
    
    # Clips and Clamps (Non-standard but common)
    "HOSE CLIP": "HOSE CLIP", "HOSE CLAMP": "HOSE CLIP",
    "SHAFT CLAMP": "SHAFT CLAMP",
    "BELT CLIP": "BELT CLIP", "SPRING BELT CLIP": "SPRING BELT CLIP",
    "CLIP": "CLIP",
    
    # Cable Ties (Non-standard but common)
    "CABLE TIE": "CABLE TIE", "CABLE TIES": "CABLE TIE",
    
    # Generic fallback
    "FASTENER": "FASTENER"
}

# ISO THREAD TYPES
ISO_THREAD_TYPES = {
    "F/T": "F/T", "FULL THREAD": "F/T", "FULL THRD": "F/T", "FULL": "F/T",
    "H/T": "H/T", "HALF THREAD": "H/T", "HALF THRD": "H/T", "HALF": "H/T",
    "UNC": "UNC", "UNF": "UNF", "BSW": "BSW", "BSP": "BSP", 
    "BSPT": "BSPT", "BSPP": "BSPP", "NPT": "NPT", "NPTF": "NPTF",
    "METRIC": "METRIC", "METRIC FINE": "METRIC FINE", "METRIC COARSE": "METRIC COARSE"
}

# COLOURS (Optional - from protocol)
COLOURS = {
    "RED": "RED", "BLUE": "BLUE", "GREEN": "GREEN", "YELLOW": "YELLOW",
    "BLACK": "BLACK", "WHITE": "WHITE", "SILVER": "SILVER", "GOLD": "GOLD"
}

# COMPOUND SEPARATORS (for multi-item combinations)
COMPOUND_SEPARATORS = ['&', 'AND', ',', '/', '+', 'WITH', 'AND WITH']

# =========================
# CORE ISO COMPLIANT PROCESSING FUNCTIONS
# =========================

def iso_advanced_cleaning(text: str) -> str:
    """
    Advanced cleaning while preserving ISO-compliant structure
    """
    if not text or pd.isna(text):
        return ""
    
    # Convert to uppercase and basic cleaning
    cleaned = str(text).upper().strip()
    
    # Replace common abbreviations with ISO terms
    abbreviation_map = {
        r'\bF/WASHER\b': 'FLAT WASHER',
        r'\bS/WASHER\b': 'SPRING WASHER',
        r'\bL/WASHER\b': 'LOCK WASHER',
        r'\bALL\.HEAD\b': 'ALLEN HEAD',
        r'\bALL\.\b': 'ALLEN',
        r'\bBTN\.HEAD\b': 'BUTTON HEAD',
        r'\bCSK\.HEAD\b': 'COUNTERSUNK HEAD',
        r'\bHD\.\b': 'HEX HEAD',
        r'\bH/T\b': 'HIGH TENSILE',  # Material, not thread type
        r'\bF/T\b': 'FULL THREAD',
        r'\bTHRD\b': 'THREAD',
        r'\bFT\b': 'FULL THREAD',
        r'\bHT\b': 'HIGH TENSILE',
    }
    
    for pattern, replacement in abbreviation_map.items():
        cleaned = re.sub(pattern, replacement, cleaned)
    
    # Normalize dimensions
    cleaned = iso_normalize_dimensions(cleaned)
    
    # Remove special characters but keep essential ones for dimensions
    cleaned = re.sub(r'[^\w\s\/X"\-\.&]', ' ', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    return cleaned

def iso_normalize_dimensions(text: str) -> str:
    """
    Normalize dimensions to ISO format: M10 X 20 or 1 1/2" X 3/4"
    """
    # Metric patterns
    text = re.sub(r'\b(M?[0-9]+)\s*[Xx]\s*([0-9]+)\b', r'\1 X \2', text)
    text = re.sub(r'(\d+)\s*MM\b', r'\1', text)
    
    # Imperial patterns
    text = re.sub(r'(\d+\s*\d*\/?\d*)\s*INCH(ES)?\b', r'\1"', text)
    text = re.sub(r'(\d+\s*\d*\/?\d*)\s*IN\b', r'\1"', text)
    text = re.sub(r'(\d+\s*\d*\/?\d*)\s*\"', r'\1"', text)
    
    # Range patterns (for clips)
    text = re.sub(r'(\d+)\s*-\s*(\d+)\s*MM\b', r'\1-\2', text)
    text = re.sub(r'DIA\s*(\d+)\s*-\s*(\d+)\s*MM\b', r'DIA \1-\2', text)
    
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def iso_extract_colour(text: str) -> Tuple[str, str]:
    """
    Extract colour (optional field) from text
    """
    for colour in COLOURS:
        if colour in text:
            remaining = text.replace(colour, '').strip()
            return COLOURS[colour], remaining
    return "", text

def iso_extract_item_type(text: str) -> Tuple[str, str, float]:
    """
    Extract ISO-compliant item type with confidence scoring
    """
    text_upper = text.upper()
    confidence = 0.0
    
    # Special case: Generic "BOLT" becomes "HEX BOLT" (protocol exception)
    if re.match(r'^BOLT\b', text_upper) and not any(word in text_upper for word in ['HEX', 'CARRIAGE', 'LAG', 'EYE', 'U', 'J', 'FLANGE']):
        return "HEX BOLT", text_upper.replace('BOLT', '').strip(), 0.9
    
    # Special case: Generic "NUT" becomes "HEX NUT"
    if re.match(r'^NUT\b', text_upper) and not any(word in text_upper for word in ['HEX', 'LOCK', 'WING', 'CAP', 'FLANGE', 'CASTLE']):
        return "HEX NUT", text_upper.replace('NUT', '').strip(), 0.9
    
    # Special case: Generic "SCREW" becomes "MACHINE SCREW"
    if re.match(r'^SCREW\b', text_upper) and not any(word in text_upper for word in ['MACHINE', 'WOOD', 'SHEET', 'SELF', 'SET', 'THUMB', 'SOCKET']):
        return "MACHINE SCREW", text_upper.replace('SCREW', '').strip(), 0.9
    
    # Special case: Generic "WASHER" becomes "FLAT WASHER"
    if re.match(r'^WASHER\b', text_upper) and not any(word in text_upper for word in ['FLAT', 'LOCK', 'SPRING', 'FENDER']):
        return "FLAT WASHER", text_upper.replace('WASHER', '').strip(), 0.9
    
    # Special case: Generic "PIN" becomes "COTTER PIN"
    if re.match(r'^PIN\b', text_upper) and not any(word in text_upper for word in ['COTTER', 'DOWEL', 'SPRING', 'CLEVIS', 'SPLIT']):
        return "COTTER PIN", text_upper.replace('PIN', '').strip(), 0.9
    
    # Special case: Generic "RIVET" becomes "SOLID RIVET"
    if re.match(r'^RIVET\b', text_upper) and not any(word in text_upper for word in ['SOLID', 'POP', 'BLIND']):
        return "SOLID RIVET", text_upper.replace('RIVET', '').strip(), 0.9
    
    # Special case: Generic "ANCHOR" becomes "WEDGE ANCHOR"
    if re.match(r'^ANCHOR\b', text_upper) and not any(word in text_upper for word in ['WEDGE', 'SLEEVE', 'DROP', 'CONCRETE']):
        return "WEDGE ANCHOR", text_upper.replace('ANCHOR', '').strip(), 0.9
    
    # Enhanced circlip detection with patterns from your examples
    circlip_patterns = [
        (r'.*CIRCLIP.*INSIDE.*', 'INTERNAL CIRCLIP', 0.95),
        (r'.*CIRCLIP.*INTERNAL.*', 'INTERNAL CIRCLIP', 0.95),
        (r'.*CIRCLIP.*OUTSIDE.*', 'EXTERNAL CIRCLIP', 0.95),
        (r'.*CIRCLIP.*EXTERNAL.*', 'EXTERNAL CIRCLIP', 0.95),
        (r'.*INTERNAL.*CIRCLIP.*', 'INTERNAL CIRCLIP', 0.95),
        (r'.*EXTERNAL.*CIRCLIP.*', 'EXTERNAL CIRCLIP', 0.95),
        (r'.*CIRCLIP.*', 'CIRCLIP', 0.9),
        (r'.*CRCLIP.*', 'CIRCLIP', 0.9),
    ]
    
    for pattern, item_type, conf in circlip_patterns:
        if re.search(pattern, text_upper, re.IGNORECASE):
            # Remove the matched terms
            remaining = re.sub(r'CIRCLIP|CRCLIP|INTERNAL|EXTERNAL|INSIDE|OUTSIDE', '', text_upper, flags=re.IGNORECASE)
            remaining = re.sub(r'\s+', ' ', remaining).strip()
            return item_type, remaining, conf
    
    # Standard item type detection
    for item_key, iso_item in ISO_ITEM_TYPES.items():
        if item_key in text_upper:
            # Calculate confidence based on match quality
            if item_key == text_upper.strip():
                confidence = 1.0  # Exact match
            elif re.match(rf'^{item_key}\b', text_upper):
                confidence = 0.9  # Starts with item type
            elif re.search(rf'\b{item_key}\b', text_upper):
                confidence = 0.8  # Contains item type as whole word
            else:
                confidence = 0.7  # Partial match
            
            remaining = text_upper.replace(item_key, '').strip()
            return iso_item, remaining, confidence
    
    # Fallback to generic fastener
    return "FASTENER", text_upper, 0.3

def iso_extract_dimensions(text: str, item_type: str) -> Tuple[str, str, str]:
    """
    Extract dimensions in ISO format with interpretation
    """
    text_upper = text.upper()
    dimension = ""
    interpretation = ""
    remaining = text_upper
    
    # Enhanced dimension patterns for complete ISO compliance
    dimension_patterns = [
        # Metric bolts/screws/studs: M10 X 40
        (r'M(\d+)\s*[Xx]\s*(\d+)\b', r'M\1 X \2', r'DIAMETER X LENGTH: M\1 X \2'),
        
        # Metric single size: M10
        (r'\bM(\d+)\b', r'M\1', r'DIAMETER: M\1'),
        
        # Imperial dimensions: 1/2" X 1-1/2"
        (r'(\d+\s*\d*\/?\d*)\s*["]?\s*[Xx]\s*(\d+\s*\d*\/?\d*)\s*["]?', r'\1" X \2"', r'DIAMETER X LENGTH: \1" X \2"'),
        
        # Imperial single size: 1/2"
        (r'(\d+\s*\d*\/?\d*)\s*["]', r'\1"', r'DIAMETER: \1"'),
        
        # Range dimensions for clips: 100-120, DIA 95-110
        (r'DIA\s*(\d+)\s*-\s*(\d+)', r'DIA \1-\2', r'DIAMETER RANGE: \1-\2'),
        (r'\b(\d+)\s*-\s*(\d+)\b', r'\1-\2', r'SIZE RANGE: \1-\2'),
        
        # Cable tie dimensions: 250 X 3.6
        (r'(\d+)\s*[Xx]\s*(\d+\.?\d*)', r'\1 X \2', r'LENGTH X WIDTH: \1 X \2'),
        
        # Simple numeric dimensions
        (r'\b(\d+)\s*MM\b', r'\1', r'SIZE: \1'),
    ]
    
    # Apply patterns based on item type
    for pattern, replacement, interp in dimension_patterns:
        match = re.search(pattern, text_upper)
        if match:
            try:
                if len(match.groups()) == 2:
                    dimension = replacement.replace(r'\1', match.group(1)).replace(r'\2', match.group(2))
                    interpretation = interp.replace(r'\1', match.group(1)).replace(r'\2', match.group(2))
                else:
                    dimension = replacement.replace(r'\1', match.group(1))
                    interpretation = interp.replace(r'\1', match.group(1))
                
                remaining = re.sub(pattern, '', remaining, count=1).strip()
                break
            except (IndexError, re.error) as e:
                logger.warning(f"Dimension extraction error: {e}")
                continue
    
    return dimension, interpretation, remaining

def iso_extract_thread_type(text: str) -> Tuple[str, str]:
    """
    Extract thread type (Technical Description)
    """
    text_upper = text.upper()
    
    # Thread type patterns (avoid confusion with HT material)
    thread_patterns = [
        (r'\bFULL\s*THREAD\b', 'F/T'),
        (r'\bFULL\s*THRD\b', 'F/T'),
        (r'\bF/T\b', 'F/T'),
        (r'\bHALF\s*THREAD\b', 'H/T'),
        (r'\bHALF\s*THRD\b', 'H/T'),
        (r'\bH/T\b', 'H/T'),
    ]
    
    for pattern, thread_type in thread_patterns:
        if re.search(pattern, text_upper):
            remaining = re.sub(pattern, '', text_upper, flags=re.IGNORECASE).strip()
            return thread_type, remaining
    
    return "", text_upper

def iso_extract_material(text: str) -> Tuple[str, str, float]:
    """
    Extract ISO-compliant material with confidence
    """
    text_upper = text.upper()
    confidence = 0.0
    
    # High Tensile detection (material group)
    ht_patterns = [
        (r'\bHIGH\s*TENSILE\b', 'HT', 0.9),
        (r'\bH\.T\b', 'HT', 0.8),
        (r'\bH\s*T\b', 'HT', 0.8),
    ]
    
    for pattern, material, conf in ht_patterns:
        if re.search(pattern, text_upper):
            remaining = re.sub(pattern, '', text_upper, flags=re.IGNORECASE).strip()
            return material, remaining, conf
    
    # Standard material detection
    for material_key, iso_material in ISO_MATERIALS.items():
        if material_key in text_upper:
            if material_key == text_upper.strip():
                confidence = 1.0
            elif re.search(rf'\b{material_key}\b', text_upper):
                confidence = 0.9
            else:
                confidence = 0.8
                
            remaining = text_upper.replace(material_key, '').strip()
            return iso_material, remaining, confidence
    
    return "", text_upper, 0.0

def iso_extract_part_number(text: str) -> Tuple[str, str]:
    """
    Extract part numbers and brands
    """
    text_upper = text.upper()
    part_number = ""
    remaining = text_upper
    
    # Part number patterns
    part_patterns = [
        r'\b[A-Z]{2,}\d{3,}[A-Z]*\b',  # AH130230 type
        r'\b\d{5,}[A-Z]?\b',           # 920 type
        r'\b[A-Z0-9]{6,20}\b',         # Mixed alphanumeric
        r'\bP/N\s*[A-Z0-9]+\b',        # P/N- AS 22 D
        r'\bPART\s*NO\s*[A-Z0-9]+\b',  # PART NO. 920
    ]
    
    for pattern in part_patterns:
        matches = re.findall(pattern, remaining)
        if matches:
            part_number = max(matches, key=len)
            # Clean up part number
            part_number = re.sub(r'^P/N\s*', '', part_number)
            part_number = re.sub(r'^PART\s*NO\s*', '', part_number)
            remaining = remaining.replace(part_number, '').strip()
            break
    
    return part_number, remaining

def iso_calculate_confidence(fields: Dict[str, Any], original_text: str) -> float:
    """
    Calculate confidence score based on ISO extraction quality
    """
    base_confidence = 0.5
    
    # Item type confidence
    item_confidence = fields.get('item_confidence', 0.0)
    if fields.get('item') and fields['item'] != "FASTENER":
        base_confidence += 0.2 * item_confidence
    
    # Dimension confidence
    if fields.get('dimension'):
        base_confidence += 0.15
    
    # Material confidence  
    material_confidence = fields.get('material_confidence', 0.0)
    if fields.get('material'):
        base_confidence += 0.1 * material_confidence
    
    # Thread type confidence
    if fields.get('thread'):
        base_confidence += 0.05
    
    # Remaining text penalty
    remaining_ratio = len(fields.get('remaining_text', '')) / len(original_text) if original_text else 0
    if remaining_ratio > 0.5:
        base_confidence -= 0.1
    
    return min(1.0, max(0.1, base_confidence))

def iso_extract_components(text: str) -> Dict[str, Any]:
    """
    Main ISO-compliant component extraction function
    """
    cleaned_text = iso_advanced_cleaning(text)
    remaining_text = cleaned_text
    
    # Extract components in ISO sequence order
    colour, remaining_text = iso_extract_colour(remaining_text)
    item_type, remaining_text, item_confidence = iso_extract_item_type(remaining_text)
    dimension, dim_interpretation, remaining_text = iso_extract_dimensions(remaining_text, item_type)
    thread_type, remaining_text = iso_extract_thread_type(remaining_text)
    material, remaining_text, material_confidence = iso_extract_material(remaining_text)
    part_number, remaining_text = iso_extract_part_number(remaining_text)
    
    # Clean up remaining text
    remaining_text = re.sub(r'\s+', ' ', remaining_text).strip()
    
    # Calculate overall confidence
    confidence = iso_calculate_confidence({
        'item': item_type,
        'item_confidence': item_confidence,
        'dimension': dimension,
        'material': material,
        'material_confidence': material_confidence,
        'thread': thread_type,
        'remaining_text': remaining_text
    }, text)
    
    return {
        "colour": colour,
        "item": item_type,
        "dimension": dimension,
        "thread": thread_type,
        "material": material,
        "part_number": part_number,
        "remaining_text": remaining_text,
        "item_confidence": item_confidence,
        "material_confidence": material_confidence,
        "dimension_interpretation": dim_interpretation,
        "processing_method": "iso_rules",
        "confidence": confidence
    }

def iso_build_item_name(fields: Dict[str, Any]) -> Tuple[str, List[str]]:
    """
    Build ISO-compliant item name following strict sequence
    COLOUR > ITEM > DIMENSIONS/SIZE > TECHNICAL DESCRIPTION > MATERIAL > PART NO.
    """
    notes = []
    parts = []
    
    # 1. COLOUR (Optional)
    if fields.get('colour'):
        parts.append(fields['colour'])
    
    # 2. ITEM (Required)
    item = fields.get('item', 'FASTENER')
    parts.append(item)
    
    if not fields.get('item') or fields['item'] == "FASTENER":
        notes.append("Item type not specifically detected; using generic 'FASTENER'")
    
    # 3. DIMENSIONS/SIZE (Required if available)
    dimension = fields.get('dimension', '')
    if dimension:
        parts.append(dimension)
        if fields.get('dimension_interpretation'):
            notes.append(fields['dimension_interpretation'])
    else:
        # Check if dimensions were mentioned but not extracted
        dimension_indicators = ['X', 'MM', 'INCH', '"', 'M\\d', '\\d+\\s*-\\s*\\d+']
        has_dimension_indicators = any(re.search(indicator, fields.get('original_text', '').upper()) for indicator in dimension_indicators)
        
        if has_dimension_indicators:
            notes.append("Dimension mentioned but not properly extracted; check ISO compliance.")
        else:
            notes.append("Dimension missing; check ISO compliance.")
    
    # 4. TECHNICAL DESCRIPTION (Thread Type)
    if fields.get('thread'):
        parts.append(fields['thread'])
    
    # 5. MATERIAL (Required if available)
    material = fields.get('material', '')
    if material:
        parts.append(material)
    else:
        # Check if material was mentioned but not extracted
        material_indicators = ['STEEL', 'STAINLESS', 'ALUM', 'BRASS', 'ZINC', 'GALVANIZED', 'CADMIUM', 'COATED']
        has_material_indicators = any(indicator in fields.get('original_text', '').upper() for indicator in material_indicators)
        
        if has_material_indicators:
            notes.append("Material mentioned but not ISO-standardized; check ISO compliance.")
        else:
            notes.append("Material missing; check ISO compliance.")
    
    # 6. PART NO. (Optional)
    if fields.get('part_number'):
        parts.append(fields['part_number'])
        notes.append(f"Part number preserved: {fields['part_number']}")
    
    # Build final name
    new_item_name = " ".join(parts).strip()
    new_item_name = re.sub(r'\s+', ' ', new_item_name)
    
    # Handle minimal standardization cases
    old_text_upper = fields.get('original_text', '').upper()
    is_minimal_standardization = (
        not new_item_name or 
        new_item_name == old_text_upper or
        (item == "FASTENER" and new_item_name == "FASTENER") or
        len(new_item_name.split()) <= 2
    )
    
    if is_minimal_standardization:
        new_item_name = old_text_upper
        notes.append("Minimal standardization applied; manual review recommended.")
    
    # Handle remaining text
    remaining_text = fields.get('remaining_text', '')
    if remaining_text and len(remaining_text) > 2:
        # Don't include common words or part number patterns
        skip_patterns = [r'IS:\d+', r'DIN\s*\d+', r'P/N', r'PARTNO', r'NO\.', r'CLASS', r'GRADE', r'SIZE']
        should_skip = any(re.search(pattern, remaining_text, re.IGNORECASE) for pattern in skip_patterns)
        
        if not should_skip:
            notes.append(f"Additional descriptors not standardized: '{remaining_text}'")
    
    if not notes:
        notes.append("Standardized successfully according to ISO rules.")
    
    return new_item_name, notes

def iso_process_single_item(old_item_name: str) -> Tuple[str, str, float]:
    """
    Process a single item through ISO-compliant pipeline
    """
    try:
        # Extract components
        components = iso_extract_components(old_item_name)
        components['original_text'] = old_item_name
        
        # Build ISO-compliant name
        new_item_name, notes = iso_build_item_name(components)
        
        # Calculate final confidence
        confidence = components.get('confidence', 0.6)
        
        return new_item_name, "; ".join(notes), confidence
        
    except Exception as e:
        logger.error(f"Error processing item '{old_item_name}': {e}")
        return old_item_name.upper(), f"Error during processing: {str(e)}", 0.1

def iso_process_compound_item(old_item_name: str) -> Tuple[str, str, float]:
    """
    Handle compound items with multiple components
    """
    try:
        # Simple compound detection - if contains common separators
        compound_indicators = ['&', 'AND', ',', '/', '+', 'WITH']
        has_compound = any(indicator in old_item_name.upper() for indicator in compound_indicators)
        
        if not has_compound:
            return iso_process_single_item(old_item_name)
        
        # For now, process as single item - enhanced compound handling can be added later
        return iso_process_single_item(old_item_name)
        
    except Exception as e:
        logger.error(f"Error processing compound item '{old_item_name}': {e}")
        return old_item_name.upper(), f"Error during compound processing: {str(e)}", 0.1

# =========================
# BATCH PROCESSING FUNCTIONS
# =========================

def process_single_item_wrapper(item: Item) -> StandardizationResponse:
    """Wrapper function for parallel processing of single items"""
    try:
        new_item_name, notes, confidence = iso_process_compound_item(item.old_item_name)
        
        return StandardizationResponse(
            MMCODE=item.mmcode,
            OLD_ITEM_NAME=item.old_item_name,
            NEW_ITEM_NAME=new_item_name,
            NOTES=notes,
            CONFIDENCE=confidence
        )
    except Exception as e:
        logger.error(f"Error processing item {item.mmcode}: {e}")
        return StandardizationResponse(
            MMCODE=item.mmcode,
            OLD_ITEM_NAME=item.old_item_name,
            NEW_ITEM_NAME=item.old_item_name.upper(),
            NOTES=f"Error during processing: {str(e)}",
            CONFIDENCE=0.0
        )

# =========================
# MACHINE LEARNING COMPONENTS (Simplified)
# =========================

class FastenerMLModel:
    def __init__(self):
        self.is_trained = False
        self.training_data = []
        self.pattern_db = defaultdict(list)
    
    def learn_pattern(self, original_text: str, standardized_fields: Dict[str, str]):
        """Learn from successful standardizations"""
        pattern_key = self._generate_pattern_key(original_text)
        self.pattern_db[pattern_key].append({
            'original': original_text,
            'standardized': standardized_fields,
            'timestamp': datetime.now().isoformat()
        })
    
    def _generate_pattern_key(self, text: str) -> str:
        """Generate pattern key for learning"""
        words = text.upper().split()
        key_parts = []
        
        for item_type in ISO_ITEM_TYPES:
            if item_type in text.upper():
                key_parts.append(f"TYPE_{item_type}")
                break
        
        if re.search(r'M\d+', text):
            key_parts.append("METRIC_DIM")
        elif re.search(r'\d+/\d+', text):
            key_parts.append("IMPERIAL_DIM")
        
        return "_".join(key_parts) if key_parts else "GENERIC"

# Initialize ML model
ml_processor = FastenerMLModel()

# =========================
# CORE API ENDPOINTS
# =========================

@app.get("/")
async def root():
    return {"message": "ISO Fastener Standardization API", "version": "4.0.0"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "version": "4.0.0",
        "system": "ISO Fastener Standardization API",
        "iso_compliant": True,
        "features": [
            "ISO 9001 compliant naming",
            "Strict naming sequence enforcement",
            "Batch processing support",
            "Compound item handling",
            "Quality control flags"
        ]
    }

@app.post("/standardize", response_model=StandardizationResponse)
async def standardize_single(item: Item):
    """
    Standardize a single fastener item according to ISO protocol
    """
    try:
        new_item_name, notes, confidence = iso_process_compound_item(item.old_item_name)
        
        return StandardizationResponse(
            MMCODE=item.mmcode,
            OLD_ITEM_NAME=item.old_item_name,
            NEW_ITEM_NAME=new_item_name,
            NOTES=notes,
            CONFIDENCE=confidence
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Standardization failed: {str(e)}")

@app.post("/standardize_batch", response_model=BatchStandardizationResponse)
async def standardize_batch(request: BatchStandardizationRequest):
    """
    Standardize multiple items in batch (up to 10,000 items)
    """
    start_time = datetime.now()
    
    if not request.items:
        raise HTTPException(status_code=400, detail="No items provided for batch processing")
    
    if len(request.items) > 10000:
        raise HTTPException(status_code=400, detail="Batch size too large. Maximum 10,000 items per request.")
    
    logger.info(f"Processing batch with {len(request.items)} items")
    
    results = []
    total_count = len(request.items)
    
    # Process items in chunks for better memory management
    chunk_size = 100
    for i in range(0, total_count, chunk_size):
        chunk = request.items[i:i + chunk_size]
        
        # Process chunk in parallel
        with ThreadPoolExecutor(max_workers=min(8, len(chunk))) as executor:
            chunk_results = list(executor.map(process_single_item_wrapper, chunk))
            results.extend(chunk_results)
        
        logger.info(f"Processed {min(i + chunk_size, total_count)}/{total_count} items")
    
    # Calculate summary statistics
    processing_time = (datetime.now() - start_time).total_seconds()
    confidence_scores = [result.CONFIDENCE for result in results if result.CONFIDENCE > 0]
    
    summary = {
        "total_items": total_count,
        "successful_items": len(results),
        "average_confidence": sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0,
        "high_confidence_items": len([c for c in confidence_scores if c >= 0.8]),
        "medium_confidence_items": len([c for c in confidence_scores if 0.6 <= c < 0.8]),
        "low_confidence_items": len([c for c in confidence_scores if c < 0.6]),
        "items_per_second": total_count / processing_time if processing_time > 0 else 0,
        "iso_compliance": "STRICT"
    }
    
    logger.info(f"Batch processing completed in {processing_time:.2f} seconds")
    
    return BatchStandardizationResponse(
        results=results,
        summary=summary,
        processing_time=processing_time
    )

@app.post("/standardize_batch_file")
async def standardize_batch_file(file: UploadFile = File(...)):
    """
    Standardize items from a CSV file
    Expected CSV format: MMCODE,OLD_ITEM_NAME
    """
    start_time = datetime.now()
    
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    
    try:
        # Read CSV file
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Validate required columns
        required_columns = ['MMCODE', 'OLD_ITEM_NAME']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise HTTPException(
                status_code=400, 
                detail=f"Missing required columns: {missing_columns}. Required: MMCODE, OLD_ITEM_NAME"
            )
        
        # Convert to items
        items = []
        for _, row in df.iterrows():
            items.append(Item(
                mmcode=str(row['MMCODE']),
                old_item_name=str(row['OLD_ITEM_NAME'])
            ))
        
        # Process the batch
        total_count = len(items)
        results = []
        
        # Process in chunks
        chunk_size = 100
        for i in range(0, total_count, chunk_size):
            chunk = items[i:i + chunk_size]
            
            with ThreadPoolExecutor(max_workers=min(8, len(chunk))) as executor:
                chunk_results = list(executor.map(process_single_item_wrapper, chunk))
                results.extend(chunk_results)
        
        # Create result DataFrame
        result_data = []
        for result in results:
            result_data.append({
                'MMCODE': result.MMCODE,
                'OLD_ITEM_NAME': result.OLD_ITEM_NAME,
                'NEW_ITEM_NAME': result.NEW_ITEM_NAME,
                'NOTES': result.NOTES,
                'CONFIDENCE': result.CONFIDENCE
            })
        
        result_df = pd.DataFrame(result_data)
        
        # Save results to file
        output_filename = f"iso_standardized_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        output_path = os.path.join(DATA_PATH, output_filename)
        result_df.to_csv(output_path, index=False)
        
        # Calculate statistics
        processing_time = (datetime.now() - start_time).total_seconds()
        confidence_scores = [result.CONFIDENCE for result in results if result.CONFIDENCE > 0]
        
        summary = {
            "total_items": total_count,
            "output_file": output_filename,
            "processing_time": processing_time,
            "average_confidence": sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0,
            "items_per_second": total_count / processing_time if processing_time > 0 else 0,
            "iso_compliance": "STRICT"
        }
        
        return {
            "message": f"ISO batch processing completed for {total_count} items",
            "summary": summary,
            "download_url": f"/download/{output_filename}"
        }
        
    except Exception as e:
        logger.error(f"Batch file processing error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch file processing failed: {str(e)}")

@app.get("/download/{filename}")
async def download_file(filename: str):
    """Download processed files"""
    try:
        file_path = os.path.join(DATA_PATH, filename)
        
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="File not found")
        
        return FileResponse(
            file_path, 
            media_type='text/csv',
            filename=filename
        )
            
    except Exception as e:
        logger.error(f"File download error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to download file: {str(e)}")

# =========================
# FRONTEND SERVING
# =========================

HTML_CONTENT = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ISO Fastener Standardization</title>
    <style>
        :root {
            --primary-color: #2563eb;
            --primary-dark: #1d4ed8;
            --secondary-color: #64748b;
            --success-color: #10b981;
            --warning-color: #f59e0b;
            --error-color: #ef4444;
            --background-color: #f8fafc;
            --surface-color: #ffffff;
            --text-primary: #1e293b;
            --text-secondary: #64748b;
            --border-color: #e2e8f0;
            --shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
            --radius: 8px;
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--background-color);
            color: var(--text-primary);
            line-height: 1.6;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 0 20px;
        }

        header {
            background: linear-gradient(135deg, var(--primary-color), var(--primary-dark));
            color: white;
            padding: 2rem 0;
            box-shadow: var(--shadow);
        }

        .header-content {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
        }

        .logo h1 {
            font-size: 1.75rem;
            font-weight: 700;
            margin-bottom: 4px;
        }

        .logo p {
            opacity: 0.9;
            font-size: 0.9rem;
        }

        .status-badge {
            background: rgba(255, 255, 255, 0.2);
            padding: 8px 16px;
            border-radius: 20px;
            font-size: 0.875rem;
            font-weight: 500;
        }

        main {
            padding: 2rem 0;
        }

        .card {
            background: var(--surface-color);
            border-radius: var(--radius);
            box-shadow: var(--shadow);
            padding: 1.5rem;
            margin-bottom: 1.5rem;
            border: 1px solid var(--border-color);
        }

        .card-header {
            margin-bottom: 1.5rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid var(--border-color);
        }

        .card-title {
            font-size: 1.25rem;
            font-weight: 600;
            color: var(--text-primary);
        }

        .card-subtitle {
            font-size: 0.875rem;
            color: var(--text-secondary);
            margin-top: 4px;
        }

        .form-group {
            margin-bottom: 1.25rem;
        }

        .form-row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1rem;
        }

        label {
            display: block;
            margin-bottom: 8px;
            font-weight: 500;
        }

        input, textarea, button {
            width: 100%;
            padding: 12px 16px;
            border: 1px solid var(--border-color);
            border-radius: var(--radius);
            font-size: 1rem;
        }

        input:focus, textarea:focus {
            outline: none;
            border-color: var(--primary-color);
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.1);
        }

        .btn {
            background: var(--primary-color);
            color: white;
            border: none;
            font-weight: 500;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
        }

        .btn:hover {
            background: var(--primary-dark);
        }

        .btn-secondary {
            background: var(--secondary-color);
        }

        .btn-secondary:hover {
            background: #475569;
        }

        .result-card {
            border-left: 4px solid var(--primary-color);
            background: var(--surface-color);
            margin-top: 1rem;
        }

        .confidence-badge {
            display: inline-flex;
            align-items: center;
            padding: 6px 12px;
            border-radius: 20px;
            font-size: 0.875rem;
            font-weight: 500;
            margin-bottom: 1rem;
        }

        .confidence-high { background: #d1fae5; color: #065f46; }
        .confidence-medium { background: #fef3c7; color: #92400e; }
        .confidence-low { background: #fee2e2; color: #991b1b; }

        .result-item {
            margin-bottom: 1rem;
            padding: 1rem;
            background: #f8fafc;
            border-radius: var(--radius);
        }

        .result-label {
            font-size: 0.875rem;
            color: var(--text-secondary);
            margin-bottom: 4px;
        }

        .result-value {
            font-weight: 500;
        }

        .notes {
            background: #f1f5f9;
            padding: 1rem;
            border-radius: var(--radius);
            font-size: 0.875rem;
            color: var(--text-secondary);
        }

        .file-upload {
            border: 2px dashed var(--border-color);
            border-radius: var(--radius);
            padding: 2rem;
            text-align: center;
            cursor: pointer;
        }

        .file-upload:hover {
            border-color: var(--primary-color);
        }

        .file-upload input {
            display: none;
        }

        .upload-icon {
            font-size: 2rem;
            color: var(--secondary-color);
            margin-bottom: 1rem;
        }

        .tabs {
            display: flex;
            border-bottom: 1px solid var(--border-color);
            margin-bottom: 1.5rem;
        }

        .tab {
            padding: 12px 24px;
            background: none;
            border: none;
            color: var(--text-secondary);
            font-weight: 500;
            cursor: pointer;
            border-bottom: 2px solid transparent;
        }

        .tab.active {
            color: var(--primary-color);
            border-bottom-color: var(--primary-color);
        }

        .tab-content {
            display: none;
        }

        .tab-content.active {
            display: block;
        }

        .loading {
            display: none;
            text-align: center;
            padding: 2rem;
        }

        .loading-spinner {
            border: 3px solid #f3f3f3;
            border-top: 3px solid var(--primary-color);
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 1rem;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin: 1rem 0;
        }

        .stat-item {
            background: #f8fafc;
            padding: 1rem;
            border-radius: var(--radius);
            text-align: center;
        }

        .stat-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: var(--primary-color);
            margin-bottom: 0.5rem;
        }

        .stat-label {
            font-size: 0.875rem;
            color: var(--text-secondary);
        }

        .download-section {
            background: #f0f9ff;
            border-left: 4px solid var(--primary-color);
            padding: 1.5rem;
            border-radius: var(--radius);
            margin-top: 1rem;
        }

        @media (max-width: 768px) {
            .form-row {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <header>
        <div class="container">
            <div class="header-content">
                <div class="logo">
                    <h1>ISO Fastener Standardization</h1>
                    <p>ISO 9001 Compliant Fastener Name Standardization</p>
                </div>
                <div class="status-badge" id="systemStatus">System Loading...</div>
            </div>
        </div>
    </header>

    <main class="container">
        <!-- Single Item Standardization -->
        <div class="card">
            <div class="card-header">
                <h2 class="card-title">Single Item Standardization</h2>
                <p class="card-subtitle">Standardize individual fastener names according to ISO protocol</p>
            </div>

            <form id="singleForm">
                <div class="form-row">
                    <div class="form-group">
                        <label for="mmcode">MM Code</label>
                        <input type="text" id="mmcode" placeholder="Enter MM code..." required>
                    </div>
                    <div class="form-group">
                        <label for="itemName">Item Name</label>
                        <input type="text" id="itemName" placeholder="Enter fastener name..." required>
                    </div>
                </div>
                <button type="submit" class="btn">🔧 Standardize Item</button>
            </form>

            <div id="singleResult" class="result-card" style="display: none"></div>
        </div>

        <!-- Batch Standardization -->
        <div class="card">
            <div class="card-header">
                <h2 class="card-title">Batch Standardization</h2>
                <p class="card-subtitle">Process multiple items in batch (up to 10,000 items)</p>
            </div>

            <div class="tabs">
                <button class="tab active" onclick="switchTab('jsonBatch')">JSON Batch</button>
                <button class="tab" onclick="switchTab('fileBatch')">File Upload</button>
            </div>

            <!-- JSON Batch Tab -->
            <div id="jsonBatch" class="tab-content active">
                <form id="batchJsonForm">
                    <div class="form-group">
                        <label for="batchJson">Batch Items (JSON Array)</label>
                        <textarea 
                            id="batchJson" 
                            rows="10"
                            placeholder='[{"mmcode": "4100012345", "old_item_name": "HEX BOLT M10 X 40"}, ...]'
                        ></textarea>
                    </div>
                    <button type="submit" class="btn">🔧 Process Batch</button>
                </form>

                <div id="batchResult" class="result-card" style="display: none"></div>
            </div>

            <!-- File Batch Tab -->
            <div id="fileBatch" class="tab-content">
                <form id="batchFileForm">
                    <div class="file-upload" onclick="document.getElementById('batchFile').click()">
                        <div class="upload-icon">📁</div>
                        <h3>Upload CSV File</h3>
                        <p>CSV format with MMCODE and OLD_ITEM_NAME columns</p>
                        <input type="file" id="batchFile" accept=".csv" required>
                        <div id="batchFileName" style="margin-top: 1rem; font-weight: 500"></div>
                    </div>
                    <button type="submit" class="btn" style="margin-top: 1rem;">🔧 Process File Batch</button>
                </form>

                <div id="batchFileResult" class="result-card" style="display: none"></div>
            </div>
        </div>

        <!-- System Information -->
        <div class="card">
            <div class="card-header">
                <h2 class="card-title">System Information</h2>
            </div>
            <div id="systemInfo"></div>
        </div>
    </main>

    <div class="loading" id="loading">
        <div class="loading-spinner"></div>
        <p>Processing your request...</p>
    </div>

    <script>
        const API_BASE = '';
        const systemStatus = document.getElementById('systemStatus');
        const systemInfo = document.getElementById('systemInfo');
        const loading = document.getElementById('loading');

        // Initialize
        document.addEventListener('DOMContentLoaded', function() {
            checkSystemHealth();
            setupEventListeners();
        });

        function setupEventListeners() {
            document.getElementById('singleForm').addEventListener('submit', handleSingleStandardize);
            document.getElementById('batchJsonForm').addEventListener('submit', handleJsonBatch);
            document.getElementById('batchFileForm').addEventListener('submit', handleFileBatch);
            document.getElementById('batchFile').addEventListener('change', handleFileSelect);
        }

        function switchTab(tabName) {
            document.querySelectorAll('.tab-content').forEach(tab => tab.classList.remove('active'));
            document.querySelectorAll('.tab').forEach(tab => tab.classList.remove('active'));
            document.getElementById(tabName).classList.add('active');
            event.target.classList.add('active');
        }

        function handleFileSelect(event) {
            const file = event.target.files[0];
            if (file) {
                document.getElementById('batchFileName').textContent = `Selected: ${file.name}`;
            }
        }

        async function handleSingleStandardize(event) {
            event.preventDefault();
            showLoading();

            const mmcode = document.getElementById('mmcode').value;
            const itemName = document.getElementById('itemName').value;

            try {
                const response = await fetch(`${API_BASE}/standardize`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ mmcode, old_item_name: itemName })
                });

                if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
                const result = await response.json();
                displaySingleResult(result);
            } catch (error) {
                showError('Failed to standardize item: ' + error.message);
            } finally {
                hideLoading();
            }
        }

        async function handleJsonBatch(event) {
            event.preventDefault();
            showLoading();

            const jsonInput = document.getElementById('batchJson').value;

            let items;
            try {
                items = JSON.parse(jsonInput);
                if (!Array.isArray(items)) throw new Error('JSON should be an array');
                if (items.length > 10000) throw new Error('Maximum 10,000 items allowed');
            } catch (error) {
                showError('Invalid JSON format: ' + error.message);
                hideLoading();
                return;
            }

            try {
                const response = await fetch(`${API_BASE}/standardize_batch`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ items })
                });

                if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
                const result = await response.json();
                displayBatchResult(result);
            } catch (error) {
                showError('Failed to process batch: ' + error.message);
            } finally {
                hideLoading();
            }
        }

        async function handleFileBatch(event) {
            event.preventDefault();
            showLoading();

            const fileInput = document.getElementById('batchFile');
            const file = fileInput.files[0];

            if (!file) {
                showError('Please select a CSV file');
                hideLoading();
                return;
            }

            const formData = new FormData();
            formData.append('file', file);

            try {
                const response = await fetch(`${API_BASE}/standardize_batch_file`, {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
                const result = await response.json();
                displayBatchFileResult(result);
            } catch (error) {
                showError('Failed to process file batch: ' + error.message);
            } finally {
                hideLoading();
            }
        }

        function displaySingleResult(result) {
            const resultDiv = document.getElementById('singleResult');
            const confidenceClass = getConfidenceClass(result.CONFIDENCE);

            resultDiv.innerHTML = `
                <div class="confidence-badge ${confidenceClass}">
                    Confidence: ${(result.CONFIDENCE * 100).toFixed(1)}%
                </div>
                <div class="form-row">
                    <div class="result-item">
                        <div class="result-label">MM Code</div>
                        <div class="result-value">${result.MMCODE}</div>
                    </div>
                    <div class="result-item">
                        <div class="result-label">Original Name</div>
                        <div class="result-value">${result.OLD_ITEM_NAME}</div>
                    </div>
                </div>
                <div class="result-item">
                    <div class="result-label">Standardized Name</div>
                    <div class="result-value" style="font-weight: 600; color: var(--primary-color);">
                        ${result.NEW_ITEM_NAME}
                    </div>
                </div>
                <div class="result-item">
                    <div class="result-label">Processing Notes</div>
                    <div class="notes">${result.NOTES}</div>
                </div>
            `;
            resultDiv.style.display = 'block';
        }

        function displayBatchResult(result) {
            const resultDiv = document.getElementById('batchResult');
            const summary = result.summary;

            resultDiv.innerHTML = `
                <div class="confidence-badge confidence-high">
                    Batch Processing Complete
                </div>
                <div class="stats-grid">
                    <div class="stat-item">
                        <div class="stat-value">${summary.total_items}</div>
                        <div class="stat-label">Total Items</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">${(summary.average_confidence * 100).toFixed(1)}%</div>
                        <div class="stat-label">Avg Confidence</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">${summary.high_confidence_items}</div>
                        <div class="stat-label">High Confidence</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">${summary.processing_time.toFixed(2)}s</div>
                        <div class="stat-label">Processing Time</div>
                    </div>
                </div>
                <div class="action-buttons">
                    <button type="button" class="btn" onclick="downloadBatchResults(${JSON.stringify(result.results).replace(/"/g, '&quot;')})">
                        📥 Download Results (JSON)
                    </button>
                </div>
            `;
            resultDiv.style.display = 'block';
        }

        function displayBatchFileResult(result) {
            const resultDiv = document.getElementById('batchFileResult');
            const summary = result.summary;

            resultDiv.innerHTML = `
                <div class="confidence-badge confidence-high">
                    File Batch Processing Complete
                </div>
                <div class="stats-grid">
                    <div class="stat-item">
                        <div class="stat-value">${summary.total_items}</div>
                        <div class="stat-label">Total Items</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">${(summary.average_confidence * 100).toFixed(1)}%</div>
                        <div class="stat-label">Avg Confidence</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">${summary.processing_time.toFixed(2)}s</div>
                        <div class="stat-label">Processing Time</div>
                    </div>
                </div>
                <div class="download-section">
                    <div class="result-label" style="font-weight: 600; color: var(--primary-color);">
                        Download Results
                    </div>
                    <button type="button" class="btn" onclick="window.open('${summary.download_url}', '_blank')">
                        📥 Download CSV Results
                    </button>
                </div>
            `;
            resultDiv.style.display = 'block';
        }

        function downloadBatchResults(results) {
            const dataStr = JSON.stringify(results, null, 2);
            const dataBlob = new Blob([dataStr], { type: 'application/json' });
            const link = document.createElement('a');
            link.href = URL.createObjectURL(dataBlob);
            link.download = `batch_results_${new Date().toISOString().slice(0, 19)}.json`;
            link.click();
        }

        async function checkSystemHealth() {
            try {
                const response = await fetch(`${API_BASE}/health`);
                const health = await response.json();

                systemStatus.innerHTML = `✅ ${health.status} - v${health.version}`;
                systemInfo.innerHTML = `
                    <div class="stats-grid">
                        <div class="stat-item">
                            <div class="stat-value">ISO</div>
                            <div class="stat-label">Compliant</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value">${health.features.length}</div>
                            <div class="stat-label">Features</div>
                        </div>
                    </div>
                `;
            } catch (error) {
                systemStatus.innerHTML = '❌ System Offline';
            }
        }

        function getConfidenceClass(confidence) {
            if (confidence >= 0.8) return 'confidence-high';
            if (confidence >= 0.6) return 'confidence-medium';
            return 'confidence-low';
        }

        function showLoading() {
            loading.style.display = 'block';
        }

        function hideLoading() {
            loading.style.display = 'none';
        }

        function showError(message) {
            alert('Error: ' + message);
        }
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    return HTMLResponse(content=HTML_CONTENT)

# =========================
# STARTUP/SHUTDOWN EVENTS
# =========================

@app.on_event("startup")
async def startup_event():
    logger.info("ISO Fastener Standardization API started successfully")
    logger.info("Strict ISO 9001 compliance enabled")

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("ISO Fastener Standardization API shutting down")

# =========================
# MAIN ENTRY POINT
# =========================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)