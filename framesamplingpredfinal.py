import cv2
import numpy as np
import time
import mediapipe as mp
from collections import deque
import pandas as pd
import csv
import os
import torch
import torch.nn as nn


# Transformer Class

# Positional Encoding Class
# Load new model definition
class PositionalEncoding(nn.Module):
    def __init__(self, d_model):
        super(PositionalEncoding, self).__init__()
        self.d_model = d_model  # Store the model dimension

    def forward(self, x):
        seq_len = x.shape[1]  # Dynamically determine the sequence length
        position = torch.arange(seq_len, device=x.device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2, device=x.device) * (-np.log(10000.0) / self.d_model))
        
        pe = torch.zeros(seq_len, self.d_model, device=x.device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        return pe.unsqueeze(0)  # Shape: (1, seq_len, d_model)


class SignLanguageTransformer(nn.Module):
    def __init__(self, num_features, num_classes, d_model=512, nhead=8, num_layers=4, dropout=0.1):
        super(SignLanguageTransformer, self).__init__()
        
        #self.embedding = nn.Linear(num_features + 1, d_model)  # +1 for EOS token
        self.embedding = nn.Linear(num_features, d_model)  # Use actual feature count
        self.positional_encoding = PositionalEncoding(d_model)  # Pass d_model explicitly

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, 
                                                   dropout=dropout, batch_first=True, 
                                                   norm_first=True)

        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.embedding(x) + self.positional_encoding(x)
        x = self.layer_norm(x)
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)  # Average pooling
        return self.fc(x)



# Function to refill NaN values
def refill_nan_values(data):
    data.fillna(0, inplace=True)  # Fill all NaN values with 0
    return data

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)

# Parameters
fps = 30  # Frame rate for output video
frame_width = 640
frame_height = 480
motion_stop_duration = 1.5  # Time (seconds) with low motion to stop recording
pose_threshold = 0.01  # Threshold for pose movement detection
buffer_size = int(motion_stop_duration * fps)  # Number of frames to store in buffer
num_samples = 16  # Number of frames to sample

# Define keypoints to extract
pose_landmarks = [11, 12, 13, 14, 15, 16]  # Upper body: shoulders, elbows, wrists
hand_landmarks = range(21)  # 21 hand joint points

# Define CSV headers
headers = ["Video_ID", "Frame"] + \
          [f"Pose_{idx}_{axis}" for idx in pose_landmarks for axis in ["X", "Y", "Z"]] + \
          [f"LeftHand_{idx}_{axis}" for idx in hand_landmarks for axis in ["X", "Y", "Z"]] + \
          [f"RightHand_{idx}_{axis}" for idx in hand_landmarks for axis in ["X", "Y", "Z"]]

# Initialize webcam
cap = cv2.VideoCapture(0)
cap.set(3, frame_width)
cap.set(4, frame_height)

recording = False
out = None
last_motion_time = None
prev_landmarks = None
frame_buffer = deque(maxlen=buffer_size)  # Buffer to store last frames

print("Press 'r' to start recording (after 3s delay), 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Convert frame to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)
    
    motion_detected = False
    if results.pose_landmarks:
        current_landmarks = np.array([[lm.x, lm.y] for lm in results.pose_landmarks.landmark])
        
        if prev_landmarks is not None:
            movement = np.linalg.norm(current_landmarks - prev_landmarks, axis=1).mean()
            if movement > pose_threshold:
                motion_detected = True
                last_motion_time = time.time()
        
        prev_landmarks = current_landmarks
    
    current_time = time.time()
    frame_buffer.append(frame)  # Store frames in buffer
    
    cv2.imshow("Live Feed", frame)
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('r') and not recording:
        print("Starting recording in 3 seconds...")
        time.sleep(3)
        print("Recording started...")
        recording = True
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = f"recorded_{timestamp}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        last_motion_time = time.time()
        frame_buffer.clear()  # Clear buffer when starting recording
    
    if recording:
        # Write only if buffer is full (avoids writing the last 1.5 seconds if motion stops)
        if len(frame_buffer) == buffer_size:
            out.write(frame_buffer.popleft())
        
        # Stop recording if no significant motion for motion_stop_duration seconds
        if last_motion_time and (current_time - last_motion_time) > motion_stop_duration:
            print("No significant motion detected, stopping recording.")
            recording = False
            out.release()
            out = None
            frame_buffer.clear()
    
    if not recording and 'output_path' in locals():
        print("Recording finished. Starting keypoint extraction...")
        break

cap.release()
if out:
    out.release()
cv2.destroyAllWindows()

# Process the recorded video and extract keypoints
video_path = output_path
cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
selected_frames = list(range(0, total_frames, 2))  # Every 2nd frame

rows_buffer = []
frame_number = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    if frame_number in selected_frames:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pose_results = pose.process(frame_rgb)
        hands_results = hands.process(frame_rgb)

        row = [video_path, frame_number]

        # Pose Landmarks
        if pose_results.pose_landmarks:
            for idx in pose_landmarks:
                landmark = pose_results.pose_landmarks.landmark[idx]
                row.extend([landmark.x, landmark.y, landmark.z])
        else:
            row.extend([0] * (3 * len(pose_landmarks)))  # Eksik verileri 0 ile doldur

        # Hand Landmarks
        left_hand = [0] * (21 * 3)
        right_hand = [0] * (21 * 3)

        if hands_results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(hands_results.multi_hand_landmarks):
                hand_label = hands_results.multi_handedness[idx].classification[0].label
                hand_data = []
                for landmark in hand_landmarks.landmark:
                    hand_data.extend([landmark.x, landmark.y, landmark.z])

                if hand_label == "Left":
                    left_hand = hand_data
                elif hand_label == "Right":
                    right_hand = hand_data

        row.extend(left_hand)
        row.extend(right_hand)

        rows_buffer.append(row)

    
    frame_number += 1

cap.release()

# Convert extracted keypoints to a DataFrame
df = pd.DataFrame(rows_buffer, columns=headers)

print(f"Rows Buffer Shape: {len(rows_buffer)} rows, {len(rows_buffer[0])} columns")
print(f"DataFrame Shape Before Fix: {df.shape}")
print("Columns in DataFrame:", df.columns.tolist())
print("First Row Data:", rows_buffer[0])  # İlk satırdaki verileri inceleyelim


print(f"Headers Length: {len(headers)}")
print(headers)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Process the extracted data
df_filled = refill_nan_values(df)  # NaN değerleri doldur

# Video_ID ve Frame sütunlarını kaldır, sadece modelin ihtiyaç duyduğu özellikleri al
# Drop non-feature columns
X_np = df_filled.drop(columns=["Video_ID", "Frame"]).to_numpy()  # Shape: (seq_len, 144)

# Handle NaN/Inf values
X_np = np.nan_to_num(X_np, nan=0.0, posinf=0.0, neginf=0.0)

# Add EOS token as a 145th feature
eos_column = np.zeros((X_np.shape[0], 1))  # All zero initially
eos_column[-1, 0] = 1.0  # Set EOS only on last frame
X_padded = np.concatenate([X_np, eos_column], axis=1)  # Shape: (seq_len, 145)

# Convert to tensor and add batch dimension
X_tensor = torch.tensor(X_padded, dtype=torch.float32).unsqueeze(0).to(device)  # Shape: (1, seq_len, 145)
X_tensor[torch.isnan(X_tensor)] = 0
X_tensor[torch.isinf(X_tensor)] = 0

# Tensorun boyutunu kontrol et
print(f"Data tensor shape: {X_tensor.shape}")  # Beklenen format: (1, 16, num_features)

# Load trained Transformer model
# Get feature size from input tensor directly
num_features = X_padded.shape[1]
model_path = r"C:\Users\KutayPC\Documents\Kişisel\Projeler\Okul\Bitirme\Demo\best_model_testset.pth"

# Load model directly with correct parameters
model = SignLanguageTransformer(
    num_features=num_features,
    num_classes=36288,   # Must be set correctly, optionally inferred from saved metadata
    d_model=512,
    nhead=4,
    num_layers=4,        # Match this to your training configuration
    dropout=0.2
)

# Load state dict
state_dict = torch.load(model_path, map_location=torch.device("cpu"))
model.load_state_dict(state_dict)

model.to(device)
model.eval()

# CSV dosyasını doğru başlıklarla oku
csv_path = "SignList_ClassId_TR_EN.csv"
class_mapping = pd.read_csv(csv_path)

# Perform inference and extract top 5 probabilities
with torch.no_grad():
    prediction = model(X_tensor)  # Shape: (1, num_classes)
    probabilities = torch.softmax(prediction, dim=1)  # Convert logits to probabilities
    predicted_class = torch.argmax(prediction, dim=1).item()
    top5_prob, top5_indices = torch.topk(probabilities, k=5, dim=1)  # Get top 5 classes

# Squeeze to remove batch dimension
top5_prob = top5_prob.squeeze().cpu().numpy()
top5_indices = top5_indices.squeeze().cpu().numpy()

# Show top 5 results
print("\n🔝 Top 5 Predicted Classes:")
for i in range(5):
    class_id = top5_indices[i]
    prob = top5_prob[i]
    word = class_mapping[class_mapping["ClassId"] == class_id]["TR"].values
    word = word[0] if len(word) > 0 else "Unknown"
    print(f"{i+1}. Class ID: {class_id}, Word: {word}, Probability: {prob:.4f}")

# ClassId sütununu int'e çevir (Hata varsa, NaN olarak işaretler)
class_mapping["ClassId"] = pd.to_numeric(class_mapping["ClassId"], errors="coerce")

# Geçersiz olanları sil (örneğin, başlık satırı vs.)
class_mapping = class_mapping.dropna(subset=["ClassId"])
class_mapping["ClassId"] = class_mapping["ClassId"].astype(int)

# Tahmin edilen sınıfa karşılık gelen kelimeyi bul
predicted_word = class_mapping[class_mapping["ClassId"] == predicted_class]["TR"].values

if len(predicted_word) > 0:
    print(f"Predicted Class: {predicted_class} - Turkish Word: {predicted_word[0]}")
else:
    print(f"Predicted Class: {predicted_class} - No match found in CSV")




