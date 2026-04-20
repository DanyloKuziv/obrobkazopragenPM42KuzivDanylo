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

def visualize_matches(img1, img2, kp1, kp2, matches, mask, max_matches=50):
    good_matches = [m for m, inlier in zip(matches, mask.ravel()) if inlier]
    good_matches = good_matches[:max_matches]

    result = cv2.drawMatches(
        img1, kp1,
        img2, kp2,
        good_matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(0, 0, 255),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    plt.figure(figsize=(18, 6))
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title(f"Точки з'єднання ({len(good_matches)} найкращих)")
    plt.show()

img1 = cv2.imread("pano1.jpg")
img2 = cv2.imread("pano2.jpg")
img3 = cv2.imread("pano3.jpg")

# Склейка 1+2 і візуалізація точок
result12, matches12, kp1, kp2, mask12 = stitch_pair(img1, img2)
visualize_matches(img1, img2, kp1, kp2, matches12, mask12)

panorama, matches23, kp3, kp4, mask23 = stitch_pair(result12, img3)
visualize_matches(result12, img3, kp3, kp4, matches23, mask23)

# Обрізка і збереження
panorama = crop_black_borders(panorama)
cv2.imwrite("final_panorama.jpg", panorama)

# Фінальний результат
plt.figure(figsize=(14, 8))
plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.title("Панорамне зображення")
plt.show()