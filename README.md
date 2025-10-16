# Women Safety Monitoring System

Real-time face detection and emotion analysis system for women's safety monitoring.

## Quick Start

### 1. Setup Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the System
```bash
# Direct Python execution
python model.py

# Or on Windows, double-click run.bat
```

### 3. Controls
- Press `q` to quit
- Press `s` to take screenshot

## Features
- Real-time face detection and gender recognition
- Emotion analysis (happy, angry, fear, sad, neutral)
- Safety alerts based on various scenarios
- ThingSpeak integration for data monitoring
- Color-coded visual indicators

## Requirements
- Python 3.8+
- Webcam/Camera access
- Internet connection (for ThingSpeak)
