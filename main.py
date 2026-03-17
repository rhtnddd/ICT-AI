import cv2
import face_recognition
import os
import numpy as np

#얼굴 데이터 로드 및 인코딩
def load_face_encodings(train_dir):
  encodings = []
  names = []
  for person_dir in os.listdir(train_dir):
    if not os.path.isdir(os.path.join(train_dir, person_dir)):
      continue
    for image_file in os.listdir(os.path.join(train_dir, person_dir)):
      image = face_recognition.load_image_file(os.path.join(train_dir, person_dir, image_file))
      face_locations = face_recognition.face_locations(image)
      if len(face_locations) != 1:
        print(f"Image {image_file} in {person_dir} does not have exactly one face, skipping")
        continue
    face_encoding = face_recognition.face_encodings(image, known_face_locations=face_locations)[0]
    encodings.append(face_encoding)
    names.append(person_dir)
  return encodings, names

#얼굴 인식 및 매칭
def recognize_face(frame, face_encodings, face_names):
  face_locations = face_recognition.face_locations(frame)
  face_encodings_in_frame = face_recognition.face_encodings(frame, face_locations)
  for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings_in_frame):
    matches = face_recognition.compare_faces(face_encodings, face_encoding)
    name = "Unknown"
    if True in matches:
      first_match_index = matches.index(True)
      name = face_names[first_match_index]
    cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
    cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 1)
  return frame

#메인 함수
def main():
  train_dir = "train"
  face_encodings, face_names = load_face_encodings(train_dir)
  video_capture = cv2.VideoCapture(0)

  while True:
    ret, frame = video_capture.read()
    frame = recognize_face(frame, face_encodings, face_names)
    cv2.imshow('Video', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
      break

  video_capture.release()
  cv2.destroyAllWindows()

if __name__ == "__main__":
  main()