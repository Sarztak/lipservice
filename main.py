import cv2 
import dlib
from pathlib import Path
import numpy as np

def crop_mouth(image_path, detector, predictor, crop_h=40, crop_w=60):
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    faces = detector(image_rgb) # first detect the faces
    if not faces:
        return np.zeros(shape=(crop_h, crop_w, 3)) # if the face is not found the return empty array; 60, 40, 3 is arbitrary dimensions

    landmark = predictor(image, faces[0]) # the image should have just one face if detected

    X, Y = [], []
    for i in range(48, 68): # 48 to 68 are the landmark index for the mouth region
        X.append(landmark.part(i).x)
        Y.append(landmark.part(i).y)

    # now to get the region around the mouth consider the endpoints in X and Y
    X.sort(), Y.sort()
    x_min, x_max = min(X), max(X)
    y_min, y_max = min(Y), max(Y)
    cx = (x_min + x_max) // 2
    cy = (y_min + y_max) // 2
    img_h, img_w = image.shape[:2]
    # ensure that the crop stays within the image bounds
    x1 = max(0, cx - crop_w// 2) 
    x2 = min(img_w, cx + crop_w// 2)
    y1 = max(0, cy - crop_h// 2)
    y2 = min(img_h, cy + crop_h// 2)
    mouth_crop = image[y1:y2, x1:x2]

    # if the crop is smaller than 60 x 40 then reject that frame
    if mouth_crop.shape[:2] != (40, 60):
        return np.zeros(shape=(crop_h, crop_w, 3))
        
    mouth_crop = image[y1:y2, x1:x2] # in open CV the order of x and y is swapped, hahaha
    return mouth_crop

def create_cropped_images_from_dir():
    base_dir = Path('s1.mpg_vcd')
    output_dir = base_dir / "output"
    cropped_output_dir = base_dir / "cropped_output_dir"
    cropped_output_dir.mkdir(exist_ok=True, parents=True)
    detector = dlib.get_frontal_face_detector() # the face detector
    predictor = dlib.shape_predictor(
        'face_landmark_detector_model/shape_predictor_68_face_landmarks.dat'
    ) # the landmark predictor

    for img_dir in output_dir.iterdir():
        if img_dir.is_dir():
            # create a directory in the cropped_output_dir 
            cropped_img_dir = cropped_output_dir / f"{img_dir.name}"
            cropped_img_dir.mkdir(parents=True, exist_ok=True)

            # now read each and every image in the img_dir and get a crop
            # then save to the cropped_img_dir with the same name
            for image_path in img_dir.glob("*.jpg"):
                mouth_crop = crop_mouth(image_path, detector, predictor)
                if mouth_crop.any(): # check if the array is non empty
                    cv2.imwrite(cropped_img_dir / f"{image_path.name}", mouth_crop)


if __name__ == "__main__":
    create_cropped_images_from_dir()
    breakpoint()
