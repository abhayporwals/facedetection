import cv2
import numpy as np
from deepface import DeepFace
import requests
import time
from datetime import datetime

# ThingSpeak Configuration
THINGSPEAK_API_KEY = "U1YYIONE9R2DAFGO"
THINGSPEAK_URL = "https://api.thingspeak.com/update"

# Load Haar Cascade for face detection (built-in with OpenCV)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Initialize camera (auto-detect best backend for platform)
cap = cv2.VideoCapture(0)  # Auto-detect best backend for Windows/macOS/Linux
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Global variables
last_upload_time = 0
UPLOAD_INTERVAL = 15  # Upload every 15 seconds
frame_skip = 0

# Stability variables
detection_history = []  # Store recent detections for smoothing
emotion_history = []  # Store recent emotion detections for smoothing
MAX_HISTORY = 5  # Number of recent detections to consider
CONFIDENCE_THRESHOLD = 0.6  # Minimum confidence for detection
EMOTION_CONFIDENCE_THRESHOLD = 0.4  # Minimum confidence for emotion detection

def detect_faces(frame):
    """Detect faces using Haar Cascade"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    return faces

def detect_gender_and_emotion(frame, box):
    """Detect gender and emotion using DeepFace with confidence scores"""
    try:
        x, y, w, h = box
        face = frame[y:y+h, x:x+w]
        
        if face.size == 0:
            return "Unknown", "Happy", {}, 0.0, 0.0
        
        # Analyze face using DeepFace
        result = DeepFace.analyze(face, actions=['emotion', 'gender'], enforce_detection=False)
        
        if isinstance(result, list):
            result = result[0]
        
        gender = result['dominant_gender'].capitalize()
        dominant_emotion = result['dominant_emotion']
        emotions = result['emotion']
        
        # Calculate confidence scores
        # DeepFace returns gender as 'Man' or 'Woman' with numpy float32 values
        if isinstance(result['gender'], dict) and gender in result['gender']:
            # Convert numpy float32 to regular float and normalize to 0-1 range
            gender_confidence = float(result['gender'][gender]) / 100.0
        else:
            # Fallback to default confidence
            gender_confidence = 0.7
        
        emotion_confidence = emotions[dominant_emotion] / 100.0
        
        return gender, dominant_emotion, emotions, gender_confidence, emotion_confidence
    except Exception as e:
        print(f"Analysis error: {e}")
        return "Unknown", "Happy", {}, 0.0, 0.0

def analyze_situation(men_count, women_count, emotions_data, is_night):
    """Analyze the situation and generate alerts"""
    alerts = []
    danger_level = "SAFE"
    
    # Calculate emotion percentages
    total_emotions = len(emotions_data)
    if total_emotions > 0:
        fear_count = sum(1 for e in emotions_data if e['emotion'] == 'fear')
        angry_count = sum(1 for e in emotions_data if e['emotion'] == 'angry')
        happy_count = sum(1 for e in emotions_data if e['emotion'] == 'happy')
        sad_count = sum(1 for e in emotions_data if e['emotion'] == 'sad')
        
        fear_percent = (fear_count / total_emotions) * 100
        angry_percent = (angry_count / total_emotions) * 100
        happy_percent = (happy_count / total_emotions) * 100
        sad_percent = (sad_count / total_emotions) * 100
    else:
        fear_percent = angry_percent = happy_percent = sad_percent = 0
    
    # Rule 1: Woman alone
    if women_count >= 1 and men_count == 0:
        alerts.append("✓ महिला अकेली है - सतर्क रहें")
        alerts.append("✓ Woman alone - Safe but be alert")
        danger_level = "ALERT"
    
    # Rule 2: More men than women
    if men_count > women_count and women_count > 0:
        alerts.append("⚠ पुरुषों की संख्या अधिक - संभावित खतरा")
        alerts.append("⚠ More men than women - Possible danger")
        danger_level = "DANGER"
    
    # Rule 3: Fear or Anger detected
    if fear_percent > 50 or angry_percent > 50:
        alerts.append("🚨 डर या गुस्सा पाया गया - तुरंत कार्रवाई करें")
        alerts.append("🚨 Fear/Anger >50% - IMMEDIATE ACTION REQUIRED")
        danger_level = "CRITICAL"
    
    # Rule 4: Happy environment
    if happy_percent > 50:
       
        alerts.append("😊 Happy >50% - Environment safe")
        danger_level = "SAFE"
    
    # Rule 5: Night + Group of men
    if is_night and men_count >= 5 and women_count == 0:
      
        alerts.append("🌙 Group of men at night - DANGER ALERT")
        danger_level = "CRITICAL"
    
    # Rule 6: Multiple women happy
    if women_count >= 2 and happy_percent > 70:
    
        alerts.append("✅ Positive - Multiple women happy")
    
    # Rule 7: Women with fear/sad
    women_emotions = [e for e in emotions_data if e['gender'] == 'Woman']
    if women_emotions:
        women_fear = sum(1 for e in women_emotions if e['emotion'] == 'fear')
        women_sad = sum(1 for e in women_emotions if e['emotion'] == 'sad')
        if (women_fear / len(women_emotions)) > 0.5:
         
            alerts.append("⚠ Women showing fear - Help needed")
            danger_level = "CRITICAL"
    
    # Rule 8: Men with anger
    men_emotions = [e for e in emotions_data if e['gender'] == 'Man']
    if men_emotions:
        men_angry = sum(1 for e in men_emotions if e['emotion'] == 'angry')
        if (men_angry / len(men_emotions)) > 0.5:
           
            alerts.append("⚠ Men showing anger - Potential threat")
            danger_level = "DANGER"
    
    return alerts, danger_level, fear_percent, angry_percent, happy_percent, sad_percent

def send_to_thingspeak(men_count, women_count, happy_percent, angry_percent, fear_percent, neutral_percent):
    """Send data to ThingSpeak"""
    try:
        params = {
            'api_key': THINGSPEAK_API_KEY,
            'field1': men_count,
            'field2': women_count,
            'field3': int(happy_percent),
            'field4': int(angry_percent),
            'field5': int(fear_percent),
            'field6': int(neutral_percent)
        }
        response = requests.get(THINGSPEAK_URL, params=params, timeout=5)
        if response.status_code == 200:
            print("✓ Data uploaded to ThingSpeak")
        else:
            print(f"✗ Upload failed: {response.status_code}")
    except Exception as e:
        print(f"✗ Upload error: {e}")

def is_nighttime():
    """Determine if it's nighttime (6 PM to 6 AM)"""
    current_hour = datetime.now().hour
    return current_hour >= 18 or current_hour < 6

def get_emotion_color(emotion, confidence):
    """Get color for emotion display based on emotion type and confidence"""
    # Base colors for different emotions
    emotion_colors = {
        'happy': (0, 255, 0),      # Green
        'sad': (255, 0, 255),      # Magenta
        'angry': (0, 0, 255),      # Red
        'fear': (255, 255, 0),     # Cyan
        'surprise': (0, 165, 255), # Orange
        'disgust': (0, 255, 255),  # Yellow
        'neutral': (255, 255, 255) # White
    }
    
    base_color = emotion_colors.get(emotion.lower(), (255, 255, 255))
    
    # Adjust brightness based on confidence
    if confidence < 0.3:
        # Low confidence - dim the color
        return tuple(int(c * 0.5) for c in base_color)
    elif confidence < 0.6:
        # Medium confidence - slightly dim
        return tuple(int(c * 0.8) for c in base_color)
    else:
        # High confidence - full brightness
        return base_color

def draw_emotion_bar(frame, x, y, width, emotion, confidence):
    """Draw a visual emotion confidence bar below the face"""
    if confidence <= 0:
        return
    
    # Bar dimensions
    bar_height = 8
    bar_width = int(width * confidence)
    
    # Draw background bar (gray)
    cv2.rectangle(frame, (x, y), (x + width, y + bar_height), (64, 64, 64), -1)
    
    # Draw confidence bar with emotion color
    emotion_color = get_emotion_color(emotion, confidence)
    cv2.rectangle(frame, (x, y), (x + bar_width, y + bar_height), emotion_color, -1)
    
    # Draw border
    cv2.rectangle(frame, (x, y), (x + width, y + bar_height), (255, 255, 255), 1)

def smooth_detection(current_detection):
    """Apply temporal smoothing to reduce flickering"""
    global detection_history
    
    # Add current detection to history
    detection_history.append(current_detection)
    
    # Keep only recent detections
    if len(detection_history) > MAX_HISTORY:
        detection_history.pop(0)
    
    # If we don't have enough history, return current detection
    if len(detection_history) < 3:
        return current_detection
    
    # Count occurrences of each gender in recent history
    gender_counts = {}
    emotion_counts = {}
    
    for detection in detection_history:
        gender = detection.get('gender', 'Unknown')
        emotion = detection.get('emotion', 'neutral')
        confidence = detection.get('confidence', 0.0)
        
        # Only count high-confidence detections
        if confidence >= CONFIDENCE_THRESHOLD:
            gender_counts[gender] = gender_counts.get(gender, 0) + 1
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
    
    # Return the most frequent gender and emotion
    if gender_counts:
        smoothed_gender = max(gender_counts, key=gender_counts.get)
    else:
        smoothed_gender = current_detection.get('gender', 'Unknown')
    
    if emotion_counts:
        smoothed_emotion = max(emotion_counts, key=emotion_counts.get)
    else:
        smoothed_emotion = current_detection.get('emotion', 'neutral')
    
    return {
        'gender': smoothed_gender,
        'emotion': smoothed_emotion,
        'confidence': current_detection.get('confidence', 0.0)
    }

def smooth_emotion_detection(current_emotion_data):
    """Apply temporal smoothing specifically for emotion detection"""
    global emotion_history
    
    # Add current emotion data to history
    emotion_history.append(current_emotion_data)
    
    # Keep only recent emotion detections
    if len(emotion_history) > MAX_HISTORY:
        emotion_history.pop(0)
    
    # If we don't have enough history, return current emotion
    if len(emotion_history) < 3:
        return current_emotion_data
    
    # Calculate weighted average of emotions based on confidence
    emotion_scores = {}
    total_weight = 0
    
    for emotion_data in emotion_history:
        emotion = emotion_data.get('emotion', 'neutral')
        confidence = emotion_data.get('emotion_confidence', 0.0)
        
        # Only consider high-confidence emotion detections
        if confidence >= EMOTION_CONFIDENCE_THRESHOLD:
            if emotion not in emotion_scores:
                emotion_scores[emotion] = 0
            emotion_scores[emotion] += confidence
            total_weight += confidence
    
    # Return the emotion with highest weighted score
    if emotion_scores and total_weight > 0:
        smoothed_emotion = max(emotion_scores, key=emotion_scores.get)
        smoothed_confidence = emotion_scores[smoothed_emotion] / total_weight
    else:
        smoothed_emotion = current_emotion_data.get('emotion', 'neutral')
        smoothed_confidence = current_emotion_data.get('emotion_confidence', 0.0)
    
    return {
        'emotion': smoothed_emotion,
        'emotion_confidence': smoothed_confidence,
        'emotion_scores': current_emotion_data.get('emotion_scores', {})
    }

def main():
    global last_upload_time, frame_skip
    
    print("=" * 70)
    print("        WOMEN SAFETY MONITORING SYSTEM")
    print("   Face Detection + Gender + Emotion Analysis")
    print("=" * 70)
    
    # Check if camera is working
    if not cap.isOpened():
        print("\n❌ ERROR: Camera failed to initialize!")
        print("\n🔧 Troubleshooting steps:")
        print("1. Grant camera permission when prompted by macOS")
        print("2. Go to System Preferences > Security & Privacy > Camera")
        print("   and enable access for Terminal or your Python application")
        print("3. Make sure no other app is using the camera")
        print("4. Try running: python camera_test.py")
        return
    
    print("\n✅ Camera initialized successfully!")
    print("Press 'q' to quit | Press 's' to take screenshot\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        frame_skip += 1
        
        # Detect faces
        faces = detect_faces(frame)
        
        # Initialize counters
        men_count = 0
        women_count = 0
        emotions_data = []
        
        # Process each face with stability improvements
        for i, (x, y, w, h) in enumerate(faces):
            
            # Analyze gender and emotion (process every 2nd frame for better stability)
            if frame_skip % 2 == 0:  # Process every 2nd frame for better stability
                gender, emotion, emotion_scores, gender_conf, emotion_conf = detect_gender_and_emotion(frame, (x, y, w, h))
                
                # Create current detection
                current_detection = {
                    'gender': gender,
                    'emotion': emotion,
                    'confidence': gender_conf
                }
                
                # Create current emotion data
                current_emotion_data = {
                    'emotion': emotion,
                    'emotion_confidence': emotion_conf,
                    'emotion_scores': emotion_scores
                }
                
                # Apply temporal smoothing for both gender and emotion
                smoothed = smooth_detection(current_detection)
                smoothed_emotion = smooth_emotion_detection(current_emotion_data)
                
                gender = smoothed['gender']
                emotion = smoothed_emotion['emotion']
                emotion_conf = smoothed_emotion['emotion_confidence']
            else:
                # Use previous detection if available
                if detection_history:
                    last_detection = detection_history[-1]
                    gender = last_detection.get('gender', 'Unknown')
                else:
                    gender = "Unknown"
                
                if emotion_history:
                    last_emotion = emotion_history[-1]
                    emotion = last_emotion.get('emotion', 'neutral')
                    emotion_conf = last_emotion.get('emotion_confidence', 0.0)
                else:
                    emotion = "neutral"
                    emotion_conf = 0.0
            
            # Only count high-confidence detections
            if gender == "Man" and (not detection_history or detection_history[-1].get('confidence', 0) >= CONFIDENCE_THRESHOLD):
                men_count += 1
                color = (255, 0, 0)  # Blue for men
            elif gender == "Woman" and (not detection_history or detection_history[-1].get('confidence', 0) >= CONFIDENCE_THRESHOLD):
                women_count += 1
                color = (0, 0, 255)  # Red for women
            else:
                color = (128, 128, 128)  # Gray for unknown/low confidence
            
            if gender != "Unknown":
                emotions_data.append({
                    'gender': gender,
                    'emotion': emotion
                })
            
            # Get emotion color based on emotion type
            emotion_color = get_emotion_color(emotion, emotion_conf)
            
            # Draw bounding box with confidence indicator
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Draw gender label with confidence
            gender_conf_text = f"({int((detection_history[-1].get('confidence', 0) * 100))}%)" if detection_history else ""
            gender_label = f"{gender} {gender_conf_text}"
            cv2.putText(frame, gender_label, (x, y-25), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, color, 2)
            
            # Draw emotion label with confidence and color
            emotion_conf_text = f"({int(emotion_conf * 100)}%)" if emotion_conf > 0 else ""
            emotion_label = f"{emotion.capitalize()} {emotion_conf_text}"
            cv2.putText(frame, emotion_label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, emotion_color, 2)
            
            # Draw emotion indicator bar
            draw_emotion_bar(frame, x, y+h+5, w, emotion, emotion_conf)
        
        # Analyze situation
        is_night = is_nighttime()
        alerts, danger_level, fear_pct, angry_pct, happy_pct, sad_pct = analyze_situation(
            men_count, women_count, emotions_data, is_night
        )
        
        # Calculate neutral percentage
        neutral_pct = 100 - (fear_pct + angry_pct + happy_pct + sad_pct)
        if neutral_pct < 0:
            neutral_pct = 0
        
        # Display info panel
        panel_height = 150
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        info_y = 30
        cv2.putText(frame, f"Men: {men_count} | Women: {women_count} | Faces: {len(faces)}", 
                   (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        info_y += 35
        danger_color = (0, 255, 0) if danger_level == "SAFE" else \
                      (0, 165, 255) if danger_level == "ALERT" else \
                      (0, 100, 255) if danger_level == "DANGER" else \
                      (0, 0, 255)
        cv2.putText(frame, f"STATUS: {danger_level}", 
                   (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, danger_color, 2)
        
        info_y += 35
        time_status = "NIGHT" if is_night else "DAY"
        time_color = (100, 100, 255) if is_night else (100, 255, 255)
        cv2.putText(frame, f"Time: {time_status} | {datetime.now().strftime('%H:%M:%S')}", 
                   (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, time_color, 2)
        
        # Display emotions percentage
        info_y += 35
        cv2.putText(frame, f"Happy:{happy_pct:.0f}% Angry:{angry_pct:.0f}% Fear:{fear_pct:.0f}% Sad:{sad_pct:.0f}%", 
                   (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        
        # Display real-time emotion analysis for each face
        if emotions_data:
            info_y += 30
            cv2.putText(frame, "Real-time Emotion Analysis:", 
                       (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            for i, emotion_data in enumerate(emotions_data[:3]):  # Show max 3 faces
                info_y += 20
                gender = emotion_data.get('gender', 'Unknown')
                emotion = emotion_data.get('emotion', 'neutral')
                emotion_color = get_emotion_color(emotion, 0.8)  # Assume good confidence for display
                
                face_text = f"Face {i+1}: {gender} - {emotion.capitalize()}"
                cv2.putText(frame, face_text, (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.4, emotion_color, 1)
        
        # Display stability indicator
        info_y += 25
        stability_text = f"Stability: {len(detection_history)}/{MAX_HISTORY} | Gender Conf: {CONFIDENCE_THRESHOLD*100:.0f}% | Emotion Conf: {EMOTION_CONFIDENCE_THRESHOLD*100:.0f}%"
        cv2.putText(frame, stability_text, (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Display emotion legend
        info_y += 20
        legend_text = "Emotions: Happy=Green | Sad=Magenta | Angry=Red | Fear=Cyan | Surprise=Orange | Neutral=White"
        cv2.putText(frame, legend_text, (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        
        # Show frame
        cv2.imshow('Women Safety Monitor - Press Q to Quit', frame)
        
        # Print alerts to console
        current_time = time.time()
        if (current_time - last_upload_time) >= UPLOAD_INTERVAL:
            print("\n" + "="*70)
            print(f"⏰ Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [{time_status}]")
            print(f"👥 People: Men={men_count}, Women={women_count}, Total={len(faces)}")
            print(f"📊 Emotions: Happy={happy_pct:.1f}%, Angry={angry_pct:.1f}%, Fear={fear_pct:.1f}%, Sad={sad_pct:.1f}%")
            print(f"🚦 Status: {danger_level}")
            
            if alerts:
                print("\n🔔 ALERTS:")
                for alert in alerts:
                    print(f"   {alert}")
            
            print("="*70)
            
            # Upload to ThingSpeak
            if len(faces) > 0:
                send_to_thingspeak(men_count, women_count, happy_pct, angry_pct, 
                                 fear_pct, neutral_pct)
            
            last_upload_time = current_time
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save screenshot
            filename = f"safety_monitor_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            print(f"\n📸 Screenshot saved: {filename}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n✓ System stopped successfully")

if __name__ == "__main__":
    main()