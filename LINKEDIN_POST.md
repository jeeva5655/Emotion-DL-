# 🚀 Project Showcase: Real-time Emotion Recognition with Deep Learning!

I'm excited to share my latest project, **DeepLearning Demo**! I've built a real-time emotion recognition system that can detect human emotions directly from a webcam feed. 🎥😃

## 💡 What it does
The application captures live video, detects faces using **OpenCV**, and then uses a **Convolutional Neural Network (CNN)** built with **TensorFlow/Keras** to classify the emotion into one of 7 categories: Happy, Sad, Angry, Surprise, Fear, Disgust, and Neutral.

The app even draws a bounding box around the face with the predicted emotion label!

## 🛠️ Tech Stack
*   **Python**: The core language. 🐍
*   **TensorFlow & Keras**: For building and training the deep learning model. 🧠
*   **OpenCV**: For real-time computer vision tasks (face detection, video capture). 👁️
*   **NumPy & Pandas**: For data manipulation. 📊

## 🔍 How it works
1.  **Dataset**: Trained on the FER-2013 dataset (48x48 grayscale images).
2.  **Model**: A custom CNN architecture with Conv2D, MaxPooling, and Dropout layers to prevent overfitting.
3.  **Real-time Inference**: The `live_emotions.py` script captures frames, preprocesses them, and runs the model to predict emotions on the fly.

## 💻 Code Snippet
Here's a glimpse of the model architecture:

```python
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(48,48,1)),
    MaxPooling2D(),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(),
    Conv2D(128, (3,3), activation="relu"),
    MaxPooling2D(),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(7, activation="softmax")
])
```

## 🎯 Key Takeaways
Building this project helped me understand the complete pipeline of a Computer Vision application—from data preprocessing and model training to real-time deployment using OpenCV.

Check out the code on my GitHub! 👇
https://github.com/jeeva5655/Emotion-DL-

#DeepLearning #ComputerVision #TensorFlow #Keras #OpenCV #Python #AI #MachineLearning #ArtificialIntelligence #Coding #Project
