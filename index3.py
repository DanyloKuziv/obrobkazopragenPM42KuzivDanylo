import cv2
import numpy as np
import matplotlib.pyplot as plt

def detect_and_match(img1, img2):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(3000)

    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)

    matches = sorted(matches, key=lambda x: x.distance)

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    return kp1, kp2, matches, pts1, pts2

def stitch_pair(img1, img2):
    kp1, kp2, matches, pts1, pts2 = detect_and_match(img1, img2)

    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    corners_img2 = np.float32([
        [0, 0],
        [0, h2],
        [w2, h2],
        [w2, 0]
    ]).reshape(-1, 1, 2)

    corners_img2_transformed = cv2.perspectiveTransform(corners_img2, H)

    corners_img1 = np.float32([
        [0, 0],
        [0, h1],
        [w1, h1],
        [w1, 0]
    ]).reshape(-1, 1, 2)

    all_corners = np.concatenate((corners_img1, corners_img2_transformed), axis=0)

    [xmin, ymin] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [xmax, ymax] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    translation = [-xmin, -ymin]

    H_translation = np.array([
        [1, 0, translation[0]],
        [0, 1, translation[1]],
        [0, 0, 1]
    ])

    result = cv2.warpPerspective(img2, H_translation @ H, (xmax - xmin, ymax - ymin))
    result[translation[1]:h1 + translation[1], translation[0]:w1 + translation[0]] = img1

    return result, matches, kp1, kp2, mask

def crop_black_borders(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(thresh)
    x, y, w, h = cv2.boundingRect(coords)

    return img[y:y+h, x:x+w]

img1 = cv2.imread("pano1.jpg")
img2 = cv2.imread("pano2.jpg")
img3 = cv2.imread("pano3.jpg")

result12, matches12, kp1, kp2, mask12 = stitch_pair(img1, img2)
panorama, matches23, kp3, kp4, mask23 = stitch_pair(result12, img3)

panorama = crop_black_borders(panorama)

cv2.imwrite("final_panorama.jpg", panorama)

plt.figure(figsize=(14, 8))
plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.title("Панорамне зображення")
plt.show()