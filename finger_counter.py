import cv2
import mediapipe as mp

def main():
    # Initialize MediaPipe Hands and drawing modules
    # mp_hands provides the hand tracking models and constants
    # mp_drawing provides utilities to draw landmarks on the video frame
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    
    # Configure the hand tracking model
    # min_detection_confidence is set to 0.7 to reduce false positives
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )
    
    # Open the default webcam (index 0)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open the webcam.")
        return

    print("Finger Counter is running... Press 'q' to exit.")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Error: Failed to read frame from webcam.")
            break
            
        # Flip the frame horizontally to create a natural mirror effect (selfie-view)
        frame = cv2.flip(frame, 1)
        
        # Convert BGR frame (OpenCV default) to RGB (MediaPipe requirement)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame to detect hand landmarks
        results = hands.process(rgb_frame)
        
        total_fingers = 0
        
        # Check if any hands are detected in the frame
        if results.multi_hand_landmarks and results.multi_handedness:
            # Iterate through each detected hand and its corresponding handedness (left/right)
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                # Draw the skeletal connections and joints on the screen
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )
                
                # Extract landmark coordinates (list of 21 points with x, y, z normalized coordinates)
                landmarks = hand_landmarks.landmark
                
                # Identify the hand label: "Left" or "Right"
                # Since we flipped the image, MediaPipe's reported handedness matches the physical hand
                hand_label = handedness.classification[0].label
                
                fingers = []
                
                # 1. Thumb Logic
                # The thumb moves horizontally. If the tip (4) is extended outward, it is considered open.
                # For the Right hand: open if tip x is less than the IP joint (3) x (towards the left).
                # For the Left hand: open if tip x is greater than the IP joint (3) x (towards the right).
                if hand_label == "Right":
                    if landmarks[4].x < landmarks[3].x:
                        fingers.append(1)  # Open
                    else:
                        fingers.append(0)  # Closed
                else:
                    if landmarks[4].x > landmarks[3].x:
                        fingers.append(1)  # Open
                    else:
                        fingers.append(0)  # Closed
                
                # 2. Fingers Logic (Index, Middle, Ring, Pinky)
                # These fingers move vertically. If the tip landmark's y-coordinate is smaller (higher in pixels)
                # than the PIP joint landmark's y-coordinate, the finger is open.
                # Index finger: Tip (8), PIP (6)
                if landmarks[8].y < landmarks[6].y:
                    fingers.append(1)
                else:
                    fingers.append(0)
                    
                # Middle finger: Tip (12), PIP (10)
                if landmarks[12].y < landmarks[10].y:
                    fingers.append(1)
                else:
                    fingers.append(0)
                    
                # Ring finger: Tip (16), PIP (14)
                if landmarks[16].y < landmarks[14].y:
                    fingers.append(1)
                else:
                    fingers.append(0)
                    
                # Pinky finger: Tip (20), PIP (18)
                if landmarks[20].y < landmarks[18].y:
                    fingers.append(1)
                else:
                    fingers.append(0)
                
                # Sum the status of fingers for this hand
                total_fingers += sum(fingers)
                
        # Draw the total finger count on the screen
        cv2.putText(
            frame, 
            f"Fingers: {total_fingers}", 
            (40, 70), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1.5, 
            (0, 255, 0),  # Green color (BGR)
            3, 
            cv2.LINE_AA
        )
        
        # Display the output window
        cv2.imshow("Hand Tracking & Finger Counter", frame)
        
        # Check if the user pressed the 'q' key to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()
